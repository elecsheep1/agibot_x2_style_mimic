import torch

from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction


class ActionFrequencyMonitor:
    """Ten 50 Hz samples per window. Odd/even mean difference is 25 Hz peak-to-peak."""
    def __init__(self, target):
        self.ring = target.new_zeros((10, len(target), 2, target.shape[1]))
        self.count = torch.zeros(len(target), dtype=torch.long, device=target.device)
        self.cursor = 0

    def reset(self, ids):
        self.count[ids] = 0

    def push(self, raw, sent):
        ring, i = self.ring, self.cursor
        a = sent - ring[i-1, :, 1]
        b = ring[i-1, :, 1] - ring[i-2, :, 1]
        reversal = ((a*b < 0) & (a.abs() > .03) & (b.abs() > .03)).float().mean(1)
        ring[i, :, 0].copy_(raw)
        ring[i, :, 1].copy_(sent)
        self.cursor = (i+1) % 10
        self.count.add_(1).clamp_max_(10)
        pp = ((ring[::2] - ring[1::2]).mean(0)).abs().mean(-1)
        return torch.stack(((self.count == 10).float(), pp[:, 0], pp[:, 1], reversal), 1)


class LimitedJointPositionAction(JointPositionAction):
    """限制最终位置目标的范围和每个控制步的变化量。"""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)

        if not 0.0 < cfg.target_velocity_fraction <= 1.5:
            raise ValueError("target_velocity_fraction 必须在 (0, 1.5] 内")

        self._control_dt = env.step_dt
        self.action_metrics = None
        self.torque_history = None

        if cfg.track_substep_torque:
            self.torque_history = self._asset.data.joint_pos.torch.new_zeros(
                (int(env.cfg.decimation), env.num_envs, len(self._joint_names)))
            self.torque_groups = {
                group: [i for i, name in enumerate(self._joint_names) if group in name]
                for group in ("wrist", "waist")
            }

        self._previous_target = (
            self._asset.data.joint_pos.torch[:, self._joint_ids].clone()
        )

        self._processed_actions.copy_(self._previous_target)
        self.frequency = ActionFrequencyMonitor(self._previous_target) if cfg.track_substep_torque else None

        # 每个环境一个代价值，单位 rad²。
        # 记录本步新下发命令的越界量，不等待通信延迟执行。
        self._target_limit_cost = self._previous_target.new_zeros(
            self.num_envs
        )

        delay_min = cfg.communication_delay_min_steps
        delay_max = cfg.communication_delay_max_steps

        if (
            isinstance(delay_min, bool)
            or isinstance(delay_max, bool)
            or not isinstance(delay_min, int)
            or not isinstance(delay_max, int)
            or not 0 <= delay_min <= delay_max
        ):
            raise ValueError("通信延迟必须是整数，并满足 0 <= min_steps <= max_steps")

        self._physics_delay = cfg.communication_delay_in_physics_steps
        if self._physics_delay and delay_max > env.cfg.decimation:
            raise ValueError("物理步通信延迟最多支持一个控制周期")
        self._substep_index = 0
        self._delay_min = delay_min
        self._delay_max = delay_max
        # 物理步模式只需缓存上个控制周期的发送目标。
        self._delay_queue_size = 1 if self._physics_delay else delay_max + 1
        self._delay_write_index = 0

        # [历史槽位, 环境, 关节]
        # 初始填入当前姿态，避免延迟期间突然命令机器人回默认姿态。
        # 构造历史目标命令队列。
        self._delay_targets = (
            self._previous_target.unsqueeze(0)
            .repeat(self._delay_queue_size, 1, 1)
        )

        self._average_inputs = getattr(cfg, "average_policy_inputs", False)
        self._roll_fraction = getattr(cfg, "wrist_roll_torque_fraction", None)

        # 意图在腕部保护前保存，下一次限速仍以保护后发送的目标为准。
        self._intent = self._previous_target.clone()
        self._previous_intent = self._intent.clone()
        self._previous_velocity = torch.zeros_like(self._intent)

        self._has_previous = torch.zeros_like(
            self._intent[:, :1], dtype=torch.bool
        )

        if self._roll_fraction is not None:
            if not self._physics_delay or not 0.0 < self._roll_fraction <= 1.0:
                raise ValueError("腕部投影要求物理步延迟，且比例在 (0, 1] 内")
            names = ("left_wrist_roll_joint", "right_wrist_roll_joint")
            self._roll_cols = [self._joint_names.index(name) for name in names]
            self._roll_ids = [self._asset.joint_names.index(name) for name in names]

        self._delay_env_ids = torch.arange(
            self.num_envs,
            device=self.device,
            dtype=torch.long,
        )

        self._communication_delay_steps = torch.randint(
            low=delay_min,
            high=delay_max + 1,
            size=(self.num_envs,),
            device=self.device,
        )

    @property
    def target_limit_cost(self) -> torch.Tensor:
        """本步新下发位置目标超出硬限位的平方和。"""
        return self._target_limit_cost

    @property
    def sent_action(self) -> torch.Tensor:
        """
        限位、限速之后，通信延迟之前的位置目标残差。
        - _previous_target 保存腕部保护后的真实发送目标。
        - _offset 是默认关节位置。
        """
        return (self._previous_target - self._offset) / self._scale

    def _velocity_rel(self):
        data, ids = self._asset.data, self._joint_ids
        return data.joint_vel.torch[:, ids] - data.default_joint_vel.torch[:, ids]

    @property
    def policy_velocity(self):
        # 观测读取无副作用。reset 后首拍直接使用当前速度。
        current = self._velocity_rel()
        if not self._average_inputs:
            return current
        return torch.where(self._has_previous, (current + self._previous_velocity) * 0.5, current)

    @property
    def policy_action(self):
        # C 方案只反馈限位限速后的意图，原 sent_action 继续代表真实发送目标。
        current = (self._intent - self._offset) / self._scale
        if not self._average_inputs:
            return current
        previous = (self._previous_intent - self._offset) / self._scale
        return (current + previous) * 0.5

    def _project_wrist_roll(self, previous, max_delta, lower, upper):
        """按当前关节状态反解允许的目标位置，只修正两侧腕 Roll。"""
        data, ids, cols = self._asset.data, self._roll_ids, self._roll_cols
        kp = data.joint_stiffness.torch[:, ids]
        kd = data.joint_damping.torch[:, ids]
        q = data.joint_pos.torch[:, ids]
        dq = data.joint_vel.torch[:, ids]
        dq_target = data.joint_vel_target.torch[:, ids]
        cap = self._roll_fraction * data.joint_effort_limits.torch[:, ids]
        bias = kd * (dq - dq_target)
        denom = kp.clamp_min(1.e-6)
        low = q + (bias - cap) / denom
        high = q + (bias + cap) / denom

        hard_low = torch.maximum(lower[:, cols], previous[:, cols] - max_delta[:, cols])
        hard_high = torch.minimum(upper[:, cols], previous[:, cols] + max_delta[:, cols])
        intent = self._intent[:, cols]
        # 优先取交集。无交集时，选离力矩区间最近的位置和限速允许值。
        left = torch.maximum(low, hard_low)
        right = torch.minimum(high, hard_high)
        closest = torch.where(low > hard_high, hard_high, hard_low)
        projected = torch.where(left <= right, intent.clamp(min=left, max=right), closest)
        self._previous_target[:, cols] = torch.where(kp > 0, projected, intent)

    def apply_actions(self):
        if self._physics_delay:
            # 第 k 个子步，k < d 用上次目标，其余使用本次目标。
            torch.where(
                self._communication_delay_steps[:, None] > self._substep_index,
                self._delay_targets[0], self._previous_target,
                out=self._processed_actions,
            )
            self._substep_index += 1
        super().apply_actions()
        if self.torque_history is None:
            return
        # Sample at the entrance to each physics step, after command delay.
        d, j = self._asset.data, self._joint_ids
        request = (d.joint_stiffness.torch[:, j] * (self.processed_actions - d.joint_pos.torch[:, j])
                   + d.joint_damping.torch[:, j] * (d.joint_vel_target.torch[:, j] - d.joint_vel.torch[:, j]))
        ratio = request.abs() / d.joint_effort_limits.torch[:, j].clamp_min(1e-6)
        self.torque_history[self.torque_samples].copy_(ratio)
        self.torque_samples += 1

    def process_actions(self, actions):
        self.torque_samples = 0
        # 保留原始动作，并执行 scale 和默认姿态偏移。
        super().process_actions(actions)

        # 此时已经完成 scale 和 offset，
        # 尚未进入本类的通信延迟、硬限位裁剪和目标限速。
        #
        # 用原始动作和父类实际使用的 scale/offset 构造请求目标，
        # 避免父类未来配置 clip 后丢失越界部分。
        requested_target = (
            self._raw_actions * self._scale + self._offset
        )

        target_limits = self._asset.data.joint_pos_limits.torch[
            :, self._joint_ids
        ]

        legal_target = requested_target.clamp(
            min=target_limits[..., 0],
            max=target_limits[..., 1],
        )

        excess = requested_target - legal_target
        self._target_limit_cost.copy_(excess.square().sum(dim=-1))
        if self.action_metrics is not None:
            self.action_metrics.record(self._raw_actions, excess)

        # ==================== 关节位置限位 ====================
        lower = target_limits[..., 0]
        upper = target_limits[..., 1]

        desired = self._processed_actions.clamp(
            min=lower,
            max=upper,
        )

        previous = self._previous_target.clamp(
            min=lower,
            max=upper,
        )

        # ==================== 关节目标限速 ====================
        # 基于上一控制步发送的位置目标进行限速。
        max_delta = (
            self._asset.data.joint_vel_limits.torch[:, self._joint_ids]
            * self.cfg.target_velocity_fraction
            * self._control_dt
        )

        delta = (desired - previous).clamp(
            min=-max_delta,
            max=max_delta,
        )

        if self._physics_delay:
            self._delay_targets[0].copy_(self._previous_target)
            self._substep_index = 0

        # 每控制步推进一次。此时物理仿真尚未执行本步动作。
        if self._average_inputs:
            self._previous_velocity.copy_(self._velocity_rel())
            self._previous_intent.copy_(self._intent)
            self._has_previous.fill_(True)

        self._intent.copy_((previous + delta).clamp(min=lower, max=upper))
        self._previous_target.copy_(self._intent)
        if self._roll_fraction is not None:
            self._project_wrist_roll(previous, max_delta, lower, upper)

        if self.frequency is not None:
            self.frequency_sample = self.frequency.push(self._raw_actions, self._previous_target)

        if self._physics_delay:
            # apply_actions 在每个物理子步设置 PD 目标，跳过旧的控制步队列。
            self._processed_actions.copy_(self._previous_target)
            return

        # ==================== 通信延迟 ====================
        write_index = self._delay_write_index

        # 将已经限位、限速的位置目标写入通信队列。
        self._delay_targets[write_index].copy_(
            self._previous_target
        )

        # delay=0 使用当前发送目标。
        # delay=1 使用上一控制步发送目标。
        read_indices = (
            write_index - self._communication_delay_steps
        ) % self._delay_queue_size

        delayed_targets = self._delay_targets[
            read_indices,
            self._delay_env_ids,
        ]

        # PD 控制器使用通信延迟后的目标位置。
        self._processed_actions.copy_(delayed_targets)

        self._delay_write_index = (
            write_index + 1
        ) % self._delay_queue_size

    def reset(self, env_ids=None):
        super().reset(env_ids)

        ids = slice(None) if env_ids is None else env_ids

        if self.frequency is not None:
            self.frequency.reset(ids)
        position = self._asset.data.joint_pos.torch[:, self._joint_ids]
        limits = self._asset.data.joint_pos_limits.torch[:, self._joint_ids]

        # 此时 RSI 已写入参考姿态，从新姿态开始限速。
        target = position[ids].clamp(
            min=limits[ids, :, 0],
            max=limits[ids, :, 1],
        )

        self._intent[ids] = target
        self._previous_intent[ids] = target
        self._previous_velocity[ids] = 0.0
        self._has_previous[ids] = False
        self._previous_target[ids] = target
        self._processed_actions[ids] = target
        self._target_limit_cost[ids] = 0.0

        # 只清空本次重置的环境。
        # 延迟队列全部填入新出生姿态，防止执行上回合残留命令。
        self._delay_targets[:, ids, :] = target.unsqueeze(0)

        # 每个环境每回合独立采样，回合中保持不变。
        self._communication_delay_steps[ids] = torch.randint(
            low=self._delay_min,
            high=self._delay_max + 1,
            size=(target.shape[0],),
            device=self.device,
        )


def last_sent_action(
    env,
    action_name: str = "joint_pos",
) -> torch.Tensor:
    """返回上一控制步发送的位置目标残差。"""
    action_term = env.action_manager.get_term(action_name)

    return action_term.sent_action

