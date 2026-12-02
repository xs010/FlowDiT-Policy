import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class ContinuousTimestepEmbedder(nn.Module):
    """连续时间步 t in [0, 1] 的正弦位置编码（乘以 1000 保证频率分辨率）"""
    def __init__(self, hidden_dim: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_scaled = t.float() * 1000.0
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t_scaled[:, None] * freqs[None, :]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class MultiHeadAttention(nn.Module):
    """标准纯矩阵乘法多头注意力（支持 Self/Cross-Attn，导出 ONNX/TensorRT 零报错）"""
    def __init__(self, dim: int, num_heads: int = 6):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor = None) -> torch.Tensor:
        B, N, D = x.shape
        kv_in = x if context is None else context
        M = kv_in.shape[1]

        q = self.q_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).reshape(B, M, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).reshape(B, M, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, N, D)
        return self.out_proj(out)


class DiTBlock(nn.Module):
    """带 AdaLN-Zero 调制与多模态 Cross-Attention 的 DiT 核心模块"""
    def __init__(self, hidden_dim: int = 384, num_heads: int = 6, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.self_attn = MultiHeadAttention(hidden_dim, num_heads)

        self.norm_cross_q = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.norm_cross_kv = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.cross_attn = MultiHeadAttention(hidden_dim, num_heads)

        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        mlp_dim = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_dim, hidden_dim),
        )

        # AdaLN-Zero: 输出 6 组调制参数 (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 6 * hidden_dim),
        )
        # 零初始化门控，保证初始恒等映射与极致训练稳定性
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor, cond_tokens: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + gate_msa.unsqueeze(1) * self.self_attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + self.cross_attn(self.norm_cross_q(x), self.norm_cross_kv(cond_tokens))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class ActionDiT(nn.Module):
    """面向机器人动作块生成的 Diffusion / Flow Matching Transformer"""
    def __init__(
        self,
        action_dim: int = 7,
        pred_horizon: int = 16,
        hidden_dim: int = 384,
        depth: int = 4,
        num_heads: int = 6,
    ):
        super().__init__()
        self.action_in = nn.Linear(action_dim, hidden_dim)
        self.action_pos_emb = nn.Parameter(torch.randn(1, pred_horizon, hidden_dim) * 0.02)
        self.t_embedder = ContinuousTimestepEmbedder(hidden_dim)

        self.blocks = nn.ModuleList([
            DiTBlock(hidden_dim=hidden_dim, num_heads=num_heads)
            for _ in range(depth)
        ])

        self.final_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * hidden_dim),
        )
        self.final_linear = nn.Linear(hidden_dim, action_dim)

        # DiT 论文标准零初始化输出层
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)
        nn.init.zeros_(self.final_linear.weight)
        nn.init.zeros_(self.final_linear.bias)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond_tokens: torch.Tensor,
        global_cond: torch.Tensor,
    ) -> torch.Tensor:
        # x: (B, T_p, action_dim), t: (B,) in [0, 1]
        h = self.action_in(x) + self.action_pos_emb
        c = self.t_embedder(t) + global_cond

        for block in self.blocks:
            h = block(h, c, cond_tokens)

        shift, scale = self.final_adaLN(c).chunk(2, dim=-1)
        h = modulate(self.final_norm(h), shift, scale)
        return self.final_linear(h)
