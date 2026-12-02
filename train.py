import os
import copy
import time
import math
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from data.libero_dataset import LiberoSpatialDataset
from models.encoders import FrozenCLIPTextEncoder
from models.policy import VisuomotorDiffusionPolicy
from models.flow_policy import FlowMatchingDiTPolicy


class EMA:
    """带 Warmup 的指数移动平均"""
    def __init__(self, model: torch.nn.Module, max_decay: float = 0.995):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.max_decay = max_decay
        self.step = 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        self.step += 1
        decay = min(self.max_decay, (1.0 + self.step) / (10.0 + self.step))
        for ema_p, p in zip(self.ema.parameters(), model.parameters()):
            ema_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for ema_b, b in zip(self.ema.buffers(), model.buffers()):
            ema_b.data.copy_(b.data)


def apply_color_jitter(imgs: torch.Tensor, brightness: float = 0.15, contrast: float = 0.15) -> torch.Tensor:
    B = imgs.shape[0]
    b_factor = 1.0 + (torch.rand(B, 1, 1, 1, 1, device=imgs.device) * 2 - 1) * brightness
    c_factor = 1.0 + (torch.rand(B, 1, 1, 1, 1, device=imgs.device) * 2 - 1) * contrast
    mean = imgs.mean(dim=(-2, -1), keepdim=True)
    imgs = (imgs - mean) * c_factor + mean
    imgs = imgs * b_factor
    return imgs.clamp(0.0, 1.0)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/root/autodl-tmp/libero_datasets/datasets/libero_spatial")
    parser.add_argument("--suite_name", type=str, default="libero_spatial")
    parser.add_argument("--exp_name", type=str, default="flow_dit_pi0")
    parser.add_argument("--policy_type", type=str, default="flow_dit", choices=["ddpm_unet", "flow_dit"])
    parser.add_argument("--time_sampling", type=str, default="pi0_beta", choices=["pi0_beta", "uniform"])
    parser.add_argument("--obs_horizon", type=int, default=2)
    parser.add_argument("--pred_horizon", type=int, default=16)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--warmup_steps", type=int, default=500)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--color_jitter", action="store_true", default=True)
    parser.add_argument("--save_every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = os.path.join("checkpoints", args.exp_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=os.path.join("runs", args.exp_name))

    dataset = LiberoSpatialDataset(
        data_dir=args.data_dir,
        suite_name=args.suite_name,
        obs_horizon=args.obs_horizon,
        pred_horizon=args.pred_horizon,
        is_train=True,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )

    text_encoder = FrozenCLIPTextEncoder()
    task_lang_embs = text_encoder(dataset.task_languages, device)
    del text_encoder
    torch.cuda.empty_cache()

    if args.policy_type == "flow_dit":
        policy = FlowMatchingDiTPolicy(
            obs_horizon=args.obs_horizon,
            pred_horizon=args.pred_horizon,
            time_sampling=args.time_sampling,
        ).to(device)
    else:
        policy = VisuomotorDiffusionPolicy(
            obs_horizon=args.obs_horizon,
            pred_horizon=args.pred_horizon,
        ).to(device)

    total_params = sum(p.numel() for p in policy.parameters() if p.requires_grad) / 1e6
    ema = EMA(policy, max_decay=0.995)

    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(dataloader)

    def lr_lambda(step):
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        progress = float(step - args.warmup_steps) / float(max(1, total_steps - args.warmup_steps))
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    print(f"\n[Train] 实验: {args.exp_name} | 架构: {args.policy_type} ({total_params:.2f}M) | 总步数: {total_steps}")
    global_step = 0
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        policy.train()
        ep_loss = 0.0
        t0 = time.time()

        for batch in dataloader:
            agent = batch["agentview"].to(device, non_blocking=True)
            wrist = batch["eye_in_hand"].to(device, non_blocking=True)
            proprio = batch["proprio"].to(device, non_blocking=True)
            actions = batch["actions"].to(device, non_blocking=True)
            lang_emb = task_lang_embs[batch["task_id"].to(device, non_blocking=True)]

            if args.color_jitter:
                agent = apply_color_jitter(agent)
                wrist = apply_color_jitter(wrist)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = policy.compute_loss(agent, wrist, proprio, lang_emb, actions)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ema.update(policy)

            ep_loss += loss.item()
            global_step += 1

            if global_step % 100 == 0:
                writer.add_scalar("train/loss", loss.item(), global_step)
                writer.add_scalar("train/lr", scheduler.get_last_lr()[0], global_step)

        avg_loss = ep_loss / len(dataloader)
        ep_time = time.time() - t0
        elapsed = (time.time() - start_time) / 60.0
        print(f"Epoch [{epoch:03d}/{args.epochs:03d}] | Loss: {avg_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.2e} | {ep_time:.1f}s/ep | Total: {elapsed:.1f}m")

        if epoch % args.save_every == 0 or epoch == args.epochs:
            ckpt = {
                "epoch": epoch,
                "model": policy.state_dict(),
                "ema_model": ema.ema.state_dict(),
                "stats": dataset.stats,
                "args": vars(args),
            }
            save_path = os.path.join(ckpt_dir, f"ckpt_ep{epoch:03d}.pt")
            torch.save(ckpt, save_path)
            torch.save(ckpt, os.path.join(ckpt_dir, "latest.pt"))
            print(f"  --> 已保存权重至 {save_path}")

    writer.close()
    print(f"\n[Train] 训练全部完成！总耗时: {(time.time() - start_time) / 60.0:.1f} 分钟。")


if __name__ == "__main__":
    main()
