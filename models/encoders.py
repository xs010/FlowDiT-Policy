import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights
from transformers import CLIPTokenizer, CLIPTextModel


def replace_bn_with_gn(module: nn.Module, num_groups: int = 8) -> nn.Module:
    """将所有 BatchNorm2d 替换为 GroupNorm（Diffusion Policy 核心稳定技巧）"""
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            setattr(module, name, nn.GroupNorm(num_groups, child.num_features))
        else:
            replace_bn_with_gn(child, num_groups)
    return module


class SpatialSoftmax(nn.Module):
    """提取每个特征通道的 2D 期望空间坐标 (x, y)，比 GlobalAvgPool 更适合精准抓取定位"""
    def __init__(self, in_channels: int = 512, num_kp: int = 32):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, num_kp, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        x = self.conv(x)
        B, K, H, W = x.shape
        pos_x, pos_y = torch.meshgrid(
            torch.linspace(-1.0, 1.0, W, device=x.device, dtype=x.dtype),
            torch.linspace(-1.0, 1.0, H, device=x.device, dtype=x.dtype),
            indexing="xy",
        )
        pos_x = pos_x.reshape(-1)  # (H*W,)
        pos_y = pos_y.reshape(-1)  # (H*W,)

        attention = F.softmax(x.reshape(B, K, -1), dim=-1)  # (B, K, H*W)
        expected_x = torch.sum(pos_x * attention, dim=-1, keepdim=True)
        expected_y = torch.sum(pos_y * attention, dim=-1, keepdim=True)
        return torch.cat([expected_x, expected_y], dim=-1).reshape(B, K * 2)


class VisionEncoderFiLM(nn.Module):
    """ResNet18 (GroupNorm) + 语言 FiLM 特征调制 + SpatialSoftmax"""
    def __init__(self, lang_dim: int = 256, num_kp: int = 32, pretrained: bool = True):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        # 去掉 avgpool 和 fc，保留到 layer4 输出 (B, 512, H/32, W/32)
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])
        replace_bn_with_gn(self.backbone, num_groups=8)

        self.film = nn.Linear(lang_dim, 512 * 2)
        self.spatial_softmax = SpatialSoftmax(in_channels=512, num_kp=num_kp)
        self.out_dim = num_kp * 2

    def forward(self, img: torch.Tensor, lang_feat: torch.Tensor) -> torch.Tensor:
        # img: (B, 3, H, W), lang_feat: (B, lang_dim)
        feat = self.backbone(img)  # (B, 512, h, w)
        gamma, beta = self.film(lang_feat).chunk(2, dim=-1)
        feat = feat * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        return self.spatial_softmax(feat)


class FrozenCLIPTextEncoder(nn.Module):
    """冻结的 CLIP 文本编码器，带缓存机制（极速零开销）"""
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        super().__init__()
        self.tokenizer = CLIPTokenizer.from_pretrained(model_name)
        self.text_model = CLIPTextModel.from_pretrained(model_name)
        for p in self.text_model.parameters():
            p.requires_grad = False
        self.text_model.eval()
        self.cache = {}
        self.out_dim = self.text_model.config.hidden_size  # 512

    @torch.no_grad()
    def forward(self, texts: list[str], device: torch.device) -> torch.Tensor:
        uncached = [t for t in set(texts) if t not in self.cache]
        if uncached:
            self.text_model.to(device)
            inputs = self.tokenizer(uncached, padding=True, truncation=True, return_tensors="pt").to(device)
            outputs = self.text_model(**inputs)
            embs = F.normalize(outputs.pooler_output, dim=-1).cpu()
            for t, e in zip(uncached, embs):
                self.cache[t] = e
        return torch.stack([self.cache[t] for t in texts], dim=0).to(device)


class MultiModalObsEncoder(nn.Module):
    """融合：双视角图像 + 本体状态 + 语言指令 -> 全局条件特征"""
    def __init__(
        self,
        obs_horizon: int = 2,
        proprio_dim: int = 12,
        lang_proj_dim: int = 256,
        cond_dim: int = 512,
        num_kp: int = 32,
        pretrained: bool = True,
    ):
        super().__init__()
        self.obs_horizon = obs_horizon
        self.lang_proj = nn.Sequential(
            nn.Linear(512, lang_proj_dim),
            nn.LayerNorm(lang_proj_dim),
            nn.GELU(),
        )
        # 第三视角与腕部视角分布不同，使用两个独立视觉编码器
        self.agent_encoder = VisionEncoderFiLM(lang_proj_dim, num_kp=num_kp, pretrained=pretrained)
        self.wrist_encoder = VisionEncoderFiLM(lang_proj_dim, num_kp=num_kp, pretrained=pretrained)

        step_dim = self.agent_encoder.out_dim + self.wrist_encoder.out_dim + proprio_dim
        total_dim = step_dim * obs_horizon + lang_proj_dim

        self.fusion = nn.Sequential(
            nn.Linear(total_dim, cond_dim),
            nn.LayerNorm(cond_dim),
            nn.GELU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.cond_dim = cond_dim

        # ImageNet 归一化常数
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _norm_img(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.img_mean) / self.img_std

    def forward(
        self,
        agentview: torch.Tensor,
        eye_in_hand: torch.Tensor,
        proprio: torch.Tensor,
        lang_emb: torch.Tensor,
    ) -> torch.Tensor:
        B, T_o, C, H, W = agentview.shape
        lang_feat = self.lang_proj(lang_emb)  # (B, 256)
        lang_rep = lang_feat.unsqueeze(1).expand(B, T_o, -1).reshape(B * T_o, -1)

        agent_in = self._norm_img(agentview.reshape(B * T_o, C, H, W))
        wrist_in = self._norm_img(eye_in_hand.reshape(B * T_o, C, H, W))

        agent_feat = self.agent_encoder(agent_in, lang_rep).reshape(B, T_o, -1)
        wrist_feat = self.wrist_encoder(wrist_in, lang_rep).reshape(B, T_o, -1)

        step_feats = torch.cat([agent_feat, wrist_feat, proprio], dim=-1).reshape(B, -1)
        global_feat = torch.cat([step_feats, lang_feat], dim=-1)
        return self.fusion(global_feat)  # (B, cond_dim)


class MultiModalTokenEncoder(nn.Module):
    """输出多模态 Token 序列 (供 DiT Cross-Attention) + 全局向量 (供 AdaLN-Zero)"""
    def __init__(
        self,
        obs_horizon: int = 2,
        proprio_dim: int = 12,
        lang_proj_dim: int = 256,
        hidden_dim: int = 384,
        num_kp: int = 32,
        pretrained: bool = True,
    ):
        super().__init__()
        self.obs_horizon = obs_horizon
        self.hidden_dim = hidden_dim

        self.lang_proj = nn.Sequential(
            nn.Linear(512, lang_proj_dim),
            nn.LayerNorm(lang_proj_dim),
            nn.GELU(),
        )
        self.agent_encoder = VisionEncoderFiLM(lang_proj_dim, num_kp=num_kp, pretrained=pretrained)
        self.wrist_encoder = VisionEncoderFiLM(lang_proj_dim, num_kp=num_kp, pretrained=pretrained)

        # 各模态独立映射到统一 Token 维度
        self.agent_token_proj = nn.Linear(self.agent_encoder.out_dim, hidden_dim)
        self.wrist_token_proj = nn.Linear(self.wrist_encoder.out_dim, hidden_dim)
        self.proprio_token_proj = nn.Linear(proprio_dim, hidden_dim)
        self.lang_token_proj = nn.Linear(lang_proj_dim, hidden_dim)

        # 7 个多模态 Token 的可学习模态+时间位置编码: 2(agent) + 2(wrist) + 2(proprio) + 1(lang)
        self.num_tokens = obs_horizon * 3 + 1
        self.token_pos_emb = nn.Parameter(torch.randn(1, self.num_tokens, hidden_dim) * 0.02)
        self.token_norm = nn.LayerNorm(hidden_dim)

        # 全局汇总特征用于 AdaLN-Zero 调制
        self.global_proj = nn.Sequential(
            nn.Linear(hidden_dim * self.num_tokens, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _norm_img(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.img_mean) / self.img_std

    def forward(
        self,
        agentview: torch.Tensor,
        eye_in_hand: torch.Tensor,
        proprio: torch.Tensor,
        lang_emb: torch.Tensor,
    ):
        B, T_o, C, H, W = agentview.shape
        lang_feat = self.lang_proj(lang_emb)  # (B, 256)
        lang_rep = lang_feat.unsqueeze(1).expand(B, T_o, -1).reshape(B * T_o, -1)

        agent_in = self._norm_img(agentview.reshape(B * T_o, C, H, W))
        wrist_in = self._norm_img(eye_in_hand.reshape(B * T_o, C, H, W))

        agent_tok = self.agent_token_proj(self.agent_encoder(agent_in, lang_rep).reshape(B, T_o, -1))
        wrist_tok = self.wrist_token_proj(self.wrist_encoder(wrist_in, lang_rep).reshape(B, T_o, -1))
        proprio_tok = self.proprio_token_proj(proprio)
        lang_tok = self.lang_token_proj(lang_feat).unsqueeze(1)  # (B, 1, D)

        cond_tokens = torch.cat([agent_tok, wrist_tok, proprio_tok, lang_tok], dim=1)  # (B, 7, D)
        cond_tokens = self.token_norm(cond_tokens + self.token_pos_emb)
        global_cond = self.global_proj(cond_tokens.reshape(B, -1))  # (B, D)
        return cond_tokens, global_cond
