import torch
import torch.nn as nn
import torch.nn.functional as F
from models.encoders import MultiModalTokenEncoder
from models.dit import ActionDiT


class FlowMatchingDiTPolicy(nn.Module):
    """基于 Conditional Flow Matching (Rectified Flow) 与 DiT 的多任务操作策略"""
    def __init__(
        self,
        obs_horizon: int = 2,
        pred_horizon: int = 16,
        action_dim: int = 7,
        proprio_dim: int = 12,
        hidden_dim: int = 384,
        depth: int = 4,
        num_heads: int = 6,
        time_sampling: str = "pi0_beta",
        pretrained_vision: bool = True,
    ):
        super().__init__()
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.action_dim = action_dim
        self.time_sampling = time_sampling

        self.obs_encoder = MultiModalTokenEncoder(
            obs_horizon=obs_horizon,
            proprio_dim=proprio_dim,
            hidden_dim=hidden_dim,
            pretrained=pretrained_vision,
        )
        self.dit = ActionDiT(
            action_dim=action_dim,
            pred_horizon=pred_horizon,
            hidden_dim=hidden_dim,
            depth=depth,
            num_heads=num_heads,
        )

    def _sample_timesteps(self, B: int, device: torch.device) -> torch.Tensor:
        if self.time_sampling == "pi0_beta":
            # 对标 π0 (Physical Intelligence): 侧重高噪声与中间段的速度场拟合
            # 约定 t=0 为高斯噪声, t=1 为真实动作 -> t = 1 - Beta(1.5, 1.0)
            beta_dist = torch.distributions.Beta(1.5, 1.0)
            tau = beta_dist.sample((B,)).to(device)
            return (1.0 - tau).clamp(0.0, 0.999)
        return torch.rand(B, device=device)

    def compute_loss(self, agentview, eye_in_hand, proprio, lang_emb, actions) -> torch.Tensor:
        B = actions.shape[0]
        device = actions.device

        cond_tokens, global_cond = self.obs_encoder(agentview, eye_in_hand, proprio, lang_emb)

        # OT-CFM / Rectified Flow 直线插值路径: x_t = (1 - t) * x_0 + t * x_1
        x0 = torch.randn_like(actions)
        x1 = actions
        t = self._sample_timesteps(B, device)
        t_view = t[:, None, None]

        xt = (1.0 - t_view) * x0 + t_view * x1
        target_v = x1 - x0

        pred_v = self.dit(xt, t, cond_tokens, global_cond)
        return F.mse_loss(pred_v, target_v)

    @torch.no_grad()
    def predict_action(
        self,
        agentview: torch.Tensor,
        eye_in_hand: torch.Tensor,
        proprio: torch.Tensor,
        lang_emb: torch.Tensor,
        num_inference_steps: int = 10,
        solver: str = "euler",
        **kwargs,
    ) -> torch.Tensor:
        B = agentview.shape[0]
        device = agentview.device

        # 观测编码只跑 1 次，ODE 积分循环仅执行轻量 DiT
        cond_tokens, global_cond = self.obs_encoder(agentview, eye_in_hand, proprio, lang_emb)
        x = torch.randn((B, self.pred_horizon, self.action_dim), device=device)
        dt = 1.0 / float(num_inference_steps)

        for i in range(num_inference_steps):
            t_cur = torch.full((B,), i * dt, device=device, dtype=torch.float32)
            v1 = self.dit(x, t_cur, cond_tokens, global_cond)
            if solver == "midpoint":
                x_mid = x + 0.5 * dt * v1
                t_mid = torch.full((B,), (i + 0.5) * dt, device=device, dtype=torch.float32)
                v2 = self.dit(x_mid, t_mid, cond_tokens, global_cond)
                x = x + dt * v2
            else:
                x = x + dt * v1

        return x.clamp(-1.0, 1.0)
