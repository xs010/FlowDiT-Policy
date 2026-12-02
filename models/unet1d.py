import math
import torch
import torch.nn as nn


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=x.device, dtype=x.dtype) * -emb)
        emb = x[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class Conv1dBlock(nn.Module):
    def __init__(self, inp_channels: int, out_channels: int, kernel_size: int = 5, n_groups: int = 8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(inp_channels, out_channels, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(n_groups, out_channels),
            nn.Mish(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConditionalResidualBlock1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, cond_dim: int, kernel_size: int = 5):
        super().__init__()
        self.blocks = nn.ModuleList([
            Conv1dBlock(in_channels, out_channels, kernel_size),
            Conv1dBlock(out_channels, out_channels, kernel_size),
        ])
        self.cond_encoder = nn.Sequential(
            nn.Mish(),
            nn.Linear(cond_dim, out_channels * 2),
        )
        self.residual_conv = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        out = self.blocks[0](x)
        scale, bias = self.cond_encoder(cond).chunk(2, dim=-1)
        out = out * (1.0 + scale[:, :, None]) + bias[:, :, None]
        out = self.blocks[1](out)
        return out + self.residual_conv(x)


class ConditionalUnet1D(nn.Module):
    """经典 Diffusion Policy 1D 条件 UNet（支持 T_p = 8, 16, 32...）"""
    def __init__(
        self,
        action_dim: int = 7,
        global_cond_dim: int = 512,
        diffusion_step_embed_dim: int = 128,
        down_dims: tuple = (128, 256, 512),
        kernel_size: int = 5,
    ):
        super().__init__()
        self.time_encoder = nn.Sequential(
            SinusoidalPosEmb(diffusion_step_embed_dim),
            nn.Linear(diffusion_step_embed_dim, diffusion_step_embed_dim * 4),
            nn.Mish(),
            nn.Linear(diffusion_step_embed_dim * 4, diffusion_step_embed_dim),
        )
        cond_dim = diffusion_step_embed_dim + global_cond_dim

        d0, d1, d2 = down_dims
        # Down path: L -> L/2 -> L/4
        self.down0_res1 = ConditionalResidualBlock1D(action_dim, d0, cond_dim, kernel_size)
        self.down0_res2 = ConditionalResidualBlock1D(d0, d0, cond_dim, kernel_size)
        self.down0_sample = nn.Conv1d(d0, d0, kernel_size=3, stride=2, padding=1)

        self.down1_res1 = ConditionalResidualBlock1D(d0, d1, cond_dim, kernel_size)
        self.down1_res2 = ConditionalResidualBlock1D(d1, d1, cond_dim, kernel_size)
        self.down1_sample = nn.Conv1d(d1, d1, kernel_size=3, stride=2, padding=1)

        # Bottleneck: L/4
        self.mid_res1 = ConditionalResidualBlock1D(d1, d2, cond_dim, kernel_size)
        self.mid_res2 = ConditionalResidualBlock1D(d2, d2, cond_dim, kernel_size)

        # Up path: L/4 -> L/2 -> L
        self.up1_sample = nn.ConvTranspose1d(d2, d2, kernel_size=4, stride=2, padding=1)
        self.up1_res1 = ConditionalResidualBlock1D(d2 + d1, d1, cond_dim, kernel_size)
        self.up1_res2 = ConditionalResidualBlock1D(d1, d1, cond_dim, kernel_size)

        self.up0_sample = nn.ConvTranspose1d(d1, d1, kernel_size=4, stride=2, padding=1)
        self.up0_res1 = ConditionalResidualBlock1D(d1 + d0, d0, cond_dim, kernel_size)
        self.up0_res2 = ConditionalResidualBlock1D(d0, d0, cond_dim, kernel_size)

        self.final_conv = nn.Sequential(
            Conv1dBlock(d0, d0, kernel_size),
            nn.Conv1d(d0, action_dim, kernel_size=1),
        )

    def forward(self, sample: torch.Tensor, timestep: torch.Tensor, global_cond: torch.Tensor) -> torch.Tensor:
        # sample: (B, T_p, action_dim), timestep: (B,), global_cond: (B, global_cond_dim)
        x = sample.transpose(1, 2)  # (B, action_dim, T_p)
        t_emb = self.time_encoder(timestep.float())
        cond = torch.cat([t_emb, global_cond], dim=-1)

        # Down
        h0 = self.down0_res2(self.down0_res1(x, cond), cond)
        x = self.down0_sample(h0)
        h1 = self.down1_res2(self.down1_res1(x, cond), cond)
        x = self.down1_sample(h1)

        # Mid
        x = self.mid_res2(self.mid_res1(x, cond), cond)

        # Up
        x = self.up1_sample(x)
        x = self.up1_res2(self.up1_res1(torch.cat([x, h1], dim=1), cond), cond)
        x = self.up0_sample(x)
        x = self.up0_res2(self.up0_res1(torch.cat([x, h0], dim=1), cond), cond)

        out = self.final_conv(x)
        return out.transpose(1, 2)  # (B, T_p, action_dim)
