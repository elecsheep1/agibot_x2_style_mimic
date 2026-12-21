# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Project-local PPO.update adapted from the installed RSL-RL for X2."""
import torch
import torch.nn as nn
from rsl_rl.algorithms import PPO

from ..moe.metrics import MoEMetrics, routing_metrics


def mean_acceleration_loss(actor, storage, count):
    """沿同一环境的时间轴计算均值二阶差分。仅适用于当前前馈高斯策略。"""
    obs = storage.observations
    steps, envs = obs.batch_size
    if steps < 3 or count < 1 or actor.is_recurrent:
        raise ValueError("需要前馈 Actor、至少三步观测和正的采样数量")

    # 按环境抽连续轨迹。PPO 主损失仍使用原来的打乱批次。
    ids = torch.randperm(envs, device=storage.dones.device)[:count]
    inputs = obs.select(*actor.obs_groups)[:, ids].flatten(0, 1)
    mu = actor(inputs, stochastic_output=False).reshape(steps, ids.numel(), -1)

    # done[t] 表示执行第 t 帧动作后发生重置。
    done = storage.dones[:, ids, 0].bool()
    valid = ~(done[:-2] | done[1:-1])
    mode = obs["goal"][:, ids, :3].argmax(dim=-1)
    valid &= (mode[:-2] == mode[1:-1]) & (mode[1:-1] == mode[2:])

    diff = mu[2:] - 2.0 * mu[1:-1] + mu[:-2]
    cost = diff.square().mean(dim=-1)
    return (cost * valid).sum() / valid.sum().clamp_min(1), valid.float().mean()


def local_mean_loss(actor, storage, count, radius):
    """L2C2 的 Actor 均值简化版。指令保持不变，只扰动身体历史观测。"""
    obs = storage.observations
    steps, envs = obs.batch_size
    if steps < 2 or count < 1 or actor.is_recurrent or not 0 < radius <= 1:
        raise ValueError("局部平滑需要至少两步、正采样数、前馈策略及 (0,1] 半径")
    ids = torch.randperm(envs, device=storage.dones.device)[:count]
    traj = obs.select(*actor.obs_groups)[:, ids]
    mode = obs["goal"][:, ids, :3].argmax(-1)
    valid = ~storage.dones[:-1, ids, 0].bool() & (mode[1:] == mode[:-1])

    clean = traj[:-1].flatten(0, 1)
    nearby = clean.clone()
    dx = (traj["policy"][1:] - traj["policy"][:-1]).flatten(0, 1)
    dx = dx.masked_fill(~valid.reshape(-1, 1), 0.)
    nearby["policy"] = clean["policy"] + dx * torch.empty_like(dx).uniform_(-radius, radius)
    # 两次前向都对融合后的均值求导，不对采样动作和探索标准差施加惩罚。
    mu = actor(clean, stochastic_output=False)
    mu_near = actor(nearby, stochastic_output=False)
    cost = (mu_near - mu).square().mean(-1)
    return (cost * valid.flatten()).sum() / valid.sum().clamp_min(1), valid.float().mean()


class SmoothPPO(PPO):
    def update(self) -> dict[str, float]:
        """Run optimization epochs over stored batches and return mean losses."""
        coeff = float(self.amp_cfg.get("actor_smooth_coef", 0.0))
        moe = hasattr(self.actor, "gate_loss")
        gate_coef = float(self.amp_cfg.get("gate_loss_coef", 0.0)) if moe else 0.0
        if not 0.0 <= gate_coef < float("inf"):
            raise ValueError("gate_loss_coef 无效")
        if not moe and coeff == 0.0:
            return super().update()
        if not 0.0 <= coeff < float("inf"):
            raise ValueError("actor_smooth_coef 无效")
        count = int(self.amp_cfg.get("actor_smooth_envs", 128))
        kind = self.amp_cfg.get("actor_smooth_kind", "acceleration")
        if kind not in ("acceleration", "local_mean"):
            raise ValueError(f"未知的平滑损失 {kind}")
        radius = float(self.amp_cfg.get("actor_smooth_radius", 0.5))
        smooth_sum = torch.zeros((), device=self.device)
        valid_sum = torch.zeros_like(smooth_sum)
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0
        # RND loss
        mean_rnd_loss = 0 if self.rnd else None
        # Symmetry loss
        mean_symmetry_loss = 0 if self.symmetry else None

        if moe:
            metrics = MoEMetrics(self.actor)
            routing = routing_metrics(self.actor, self.storage, self.stand_threshold, self.symmetry)
            detach_encoder = self.amp_cfg["gate_aux_detach_encoder"]

        # Get mini batch generator
        if self.actor.is_recurrent or self.critic.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        # Iterate over batches
        for batch in generator:
            original_batch_size = batch.observations.batch_size[0]

            # Check if we should normalize advantages per mini batch
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)  # type: ignore

            # 镜像观测只保留 Actor 输入，必须先使用原始批次的三态标签。
            if moe:
                gate_loss = self.actor.gate_loss(batch.observations, detach_encoder)

            # Perform symmetric augmentation
            if self.symmetry and self.symmetry["use_data_augmentation"]:
                # Augmentation using symmetry
                data_augmentation_func = self.symmetry["data_augmentation_func"]
                # Returned shape: [batch_size * num_aug, ...]
                batch.observations, batch.actions = data_augmentation_func(
                    env=self.symmetry["_env"],
                    obs=batch.observations,
                    actions=batch.actions,
                )
                # Compute number of augmentations per sample
                num_aug = int(batch.observations.batch_size[0] / original_batch_size)
                # Repeat the rest of the batch
                batch.old_actions_log_prob = batch.old_actions_log_prob.repeat(num_aug, 1)
                batch.values = batch.values.repeat(num_aug, 1)
                batch.advantages = batch.advantages.repeat(num_aug, 1)
                batch.returns = batch.returns.repeat(num_aug, 1)

            # Recompute actions log prob and entropy for current batch of transitions
            # Note: We need to do this because we updated the policy with the new parameters
            self.actor(
                batch.observations,
                masks=batch.masks,
                hidden_state=batch.hidden_states[0],
                stochastic_output=True,
            )
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)  # type: ignore
            values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
            # Note: We only keep the distribution parameters and entropy of the first augmentation (the original one)
            distribution_params = tuple(p[:original_batch_size] for p in self.actor.output_distribution_params)
            entropy = self.actor.output_entropy[:original_batch_size]

            # Compute KL divergence and adapt the learning rate
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)  # type: ignore
                    kl_mean = torch.mean(kl)

                    # Reduce the KL divergence across all GPUs
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size

                    # Update the learning rate only on the main process
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    # Update the learning rate for all GPUs
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()

                    # Update the learning rate for all parameter groups
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            # Surrogate loss
            ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))  # type: ignore
            surrogate = -torch.squeeze(batch.advantages) * ratio  # type: ignore
            surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(  # type: ignore
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value function loss
            if self.use_clipped_value_loss:
                value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - batch.returns).pow(2)
                value_losses_clipped = (value_clipped - batch.returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (batch.returns - values).pow(2).mean()

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()

            if moe:
                loss = loss + gate_coef * gate_loss

            # Symmetry loss
            if self.symmetry:
                # Obtain the symmetric actions
                # Note: If we did augmentation before then we don't need to augment again
                if not self.symmetry["use_data_augmentation"]:
                    data_augmentation_func = self.symmetry["data_augmentation_func"]
                    batch.observations, _ = data_augmentation_func(
                        obs=batch.observations, actions=None, env=self.symmetry["_env"]
                    )

                # Actions predicted by the actor for symmetrically-augmented observations
                mean_actions = self.actor(batch.observations.detach().clone())

                # Compute the symmetrically augmented actions
                # Note: We are assuming the first augmentation is the original one. We do not use the batch.actions from
                # earlier since that action was sampled from the distribution. However, the symmetry loss is computed
                # using the mean of the distribution.
                action_mean_orig = mean_actions[:original_batch_size]
                _, actions_mean_symm = data_augmentation_func(
                    obs=None, actions=action_mean_orig, env=self.symmetry["_env"]
                )

                # Compute the loss
                mse_loss = torch.nn.MSELoss()
                symmetry_loss = mse_loss(
                    mean_actions[original_batch_size:], actions_mean_symm.detach()[original_batch_size:]
                )
                # Add the loss to the total loss
                if self.symmetry["use_mirror_loss"]:
                    loss += self.symmetry["mirror_loss_coeff"] * symmetry_loss
                else:
                    symmetry_loss = symmetry_loss.detach()

            # RND loss
            if self.rnd:
                # Extract the rnd_state
                with torch.no_grad():
                    rnd_state = self.rnd.get_rnd_state(batch.observations[:original_batch_size])  # type: ignore
                    rnd_state = self.rnd.state_normalizer(rnd_state)
                # Predict the embedding and the target
                predicted_embedding = self.rnd.predictor(rnd_state)
                target_embedding = self.rnd.target(rnd_state).detach()
                # Compute the loss as the mean squared error
                mseloss = torch.nn.MSELoss()
                rnd_loss = mseloss(predicted_embedding, target_embedding)

            if kind == "local_mean":
                smooth, valid = local_mean_loss(self.actor, self.storage, count, radius)
            else:
                smooth, valid = mean_acceleration_loss(self.actor, self.storage, count)
            loss = loss + coeff * smooth
            smooth_sum += smooth.detach()
            valid_sum += valid.detach()

            # Compute the gradients for PPO
            self.optimizer.zero_grad()
            loss.backward()
            # Compute the gradients for RND
            if self.rnd:
                self.rnd_optimizer.zero_grad()
                rnd_loss.backward()

            # Collect gradients from all GPUs
            if self.is_multi_gpu:
                self.reduce_parameters()

            # Apply the gradients for PPO
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            if moe:
                metrics.record(gate_loss)
            self.optimizer.step()
            # Apply the gradients for RND
            if self.rnd_optimizer:
                self.rnd_optimizer.step()

            # Store the losses
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()
            # RND loss
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            # Symmetry loss
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

        # Divide the losses by the number of updates
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates

        # Clear the storage
        self.storage.clear()

        # Construct the loss dictionary
        loss_dict = {
            "value": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
        }
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss

        loss_dict["actor_smooth_raw"] = (smooth_sum / num_updates).item()
        loss_dict["actor_smooth_weighted"] = coeff * loss_dict["actor_smooth_raw"]
        loss_dict["actor_smooth_valid"] = (valid_sum / num_updates).item()
        if moe:
            routing.update(metrics.finish(num_updates, gate_coef))
            loss_dict.update({"moe/" + key: value for key, value in routing.items()})
        return loss_dict
