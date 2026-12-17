"""Single discriminator, discrete goal conditioning. Gradient penalty excludes goal bits."""
import torch
from torch import nn
from .discriminator import AMPWindowDiscriminator

class GoalAMPDiscriminator(AMPWindowDiscriminator):
    def __init__(self, *args, num_modes=3, multi_head=False, **kwargs):
        self.num_modes = num_modes
        super().__init__(*args, **kwargs)
        self.network[0] = nn.Linear(self.num_steps * self.state_dim + self.num_modes, 1024).to(self.state_mean.device)
        # 旧任务仍使用单头。先替换输出层，再构造优化器。
        self.multi_head = multi_head
        if multi_head:
            width = self.network[-1].in_features
            self.network[-1] = nn.Linear(width, num_modes).to(self.state_mean.device)

        self.configure_optimizer(kwargs.get('learning_rate', 1e-4),
                                kwargs.get('trunk_weight_decay', 1e-3),
                                kwargs.get('head_weight_decay', 1e-1))

    def _labels(self, mode, n):
        if mode.shape != (n,) or mode.dtype != torch.long or bool(((mode < 0) | (mode >= self.num_modes)).any()):
            raise ValueError('mode must be int64 [batch] within configured pools')
        return torch.nn.functional.one_hot(mode, self.num_modes).to(self.state_mean.dtype)

    def _score(self, physical, labels):
        """训练、在线奖励及梯度惩罚必须使用同一输出头。"""
        scores = self.network(torch.cat((physical, labels), dim=-1))
        if self.multi_head:
            index = labels.argmax(dim=1, keepdim=True)
            scores = scores.gather(1, index)
        return scores.squeeze(-1)

    def forward(self, windows, mode):
        x = self.normalize(windows)
        return self._score(x, self._labels(mode, len(x)))

    def update(self, reference_windows, policy_windows, modes):
        if reference_windows.shape != policy_windows.shape:
            raise ValueError('Positive/negative batches must match')
        labels = self._labels(modes, len(reference_windows)).detach()
        ref = self.normalize(reference_windows.detach()).detach().clone().requires_grad_(True)
        pol = self.normalize(policy_windows.detach()).detach()
        rs = self._score(ref, labels)
        ps = self._score(pol, labels)
        classification = (rs - 1).square().mean() + (ps + 1).square().mean()
        grad = torch.autograd.grad(rs.sum(), ref, create_graph=True)[0]
        gp = grad.square().sum(-1).mean()
        loss = classification + .5 * self.gradient_penalty * gp
        if not torch.isfinite(loss):raise ValueError('Nonfinite conditional discriminator loss')
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), 1.)
        self.optimizer.step()
        self.update_normalization(reference_windows, policy_windows)
        self.last_mode_scores = torch.stack((labels.sum(0), labels.T @ rs.detach(), labels.T @ ps.detach()))
        return dict(loss=loss.item(), classification_loss=classification.item(), gradient_penalty=gp.item(),
                    reference_score=rs.detach().mean().item(), policy_score=ps.detach().mean().item())
