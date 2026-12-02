import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDPMScheduler, DDIMScheduler
from models.encoders import MultiModalObsEncoder
from models.unet1d import ConditionalUnet1D


class VisuomotorDiffusionPolicy(nn.Module):
    """端到端视觉-语言扩散操作策略（Baseline: UNet1D + DDPM/DDIM）"""
    def __init__(
        self,
        obs_horizon: int = 2,
        pred_horizon: int = 16,
        action_dim: int = 7,
        proprio_dim: int = 12,
        cond_dim: int = 512,
        num_train_timesteps: int = 100,
        pretrained_vision: bool = True,
    ):
        super().__init__()
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.action_dim = action_dim
        self.num_train_timesteps = num_train_timesteps

        self.obs_encoder = MultiModalObsEncoder(
            obs_horizon=obs_horizon,
            proprio_dim=proprio_dim,
            cond_dim=cond_dim,
            pretrained=pretrained_vision,
        )
        self.noise_pred_net = ConditionalUnet1D(
            action_dim=action_dim,
            global_cond_dim=cond_dim,
        )

        self.ddpm_scheduler = DDPMScheduler(
            num_train_timesteps=num_train_timesteps,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=True,
            prediction_type="epsilon",
        )
        self.ddim_scheduler = DDIMScheduler(
            num_train_timesteps=num_train_timesteps,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=True,
            prediction_type="epsilon",
        )

    def compute_loss(self, agentview, eye_in_hand, proprio, lang_emb, actions) -> torch.Tensor:
        B = actions.shape[0]
        device = actions.device

        global_cond = self.obs_encoder(agentview, eye_in_hand, proprio, lang_emb)
        noise = torch.randn_like(actions)
        timesteps = torch.randint(0, self.num_train_timesteps, (B,), device=device).long()

        noisy_actions = self.ddpm_scheduler.add_noise(actions, noise, timesteps)
        noise_pred = self.noise_pred_net(noisy_actions, timesteps, global_cond)
        return F.mse_loss(noise_pred, noise)

    @torch.no_grad()
    def predict_action(
        self,
        agentview: torch.Tensor,
        eye_in_hand: torch.Tensor,
        proprio: torch.Tensor,
        lang_emb: torch.Tensor,
        num_inference_steps: int = 100,
        use_ddim: bool = False,
    ) -> torch.Tensor:
        B = agentview.shape[0]
        device = agentview.device
        global_cond = self.obs_encoder(agentview, eye_in_hand, proprio, lang_emb)

        scheduler = self.ddim_scheduler if use_ddim else self.ddpm_scheduler
        scheduler.set_timesteps(num_inference_steps, device=device)

        sample = torch.randn((B, self.pred_horizon, self.action_dim), device=device)
        for t in scheduler.timesteps:
            t_batch = torch.full((B,), t.item(), device=device, dtype=torch.long)
            noise_pred = self.noise_pred_net(sample, t_batch, global_cond)
            sample = scheduler.step(noise_pred, t, sample).prev_sample

        return sample.clamp(-1.0, 1.0)
