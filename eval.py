import os
import json
import time
import argparse
from collections import deque
import imageio
import numpy as np
import torch
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

from models.encoders import FrozenCLIPTextEncoder
from models.policy import VisuomotorDiffusionPolicy
from models.flow_policy import FlowMatchingDiTPolicy


def center_crop_and_norm(img: np.ndarray, crop_size: int = 116) -> torch.Tensor:
    H, W, _ = img.shape
    top = (H - crop_size) // 2
    left = (W - crop_size) // 2
    cropped = img[top:top + crop_size, left:left + crop_size, :]
    return torch.from_numpy(np.ascontiguousarray(cropped)).permute(2, 0, 1).float() / 255.0


def extract_obs(obs_dict: dict, stats: dict, crop_size: int = 116, noise_std: float = 0.0):
    agent_raw = np.ascontiguousarray(obs_dict["agentview_image"][::-1])
    wrist_raw = np.ascontiguousarray(obs_dict["robot0_eye_in_hand_image"][::-1])

    agent_t = center_crop_and_norm(agent_raw, crop_size)
    wrist_t = center_crop_and_norm(wrist_raw, crop_size)

    if noise_std > 0.0:
        agent_t = (agent_t + torch.randn_like(agent_t) * noise_std).clamp(0.0, 1.0)
        wrist_t = (wrist_t + torch.randn_like(wrist_t) * noise_std).clamp(0.0, 1.0)

    proprio = np.concatenate([
        obs_dict["robot0_joint_pos"],
        obs_dict["robot0_gripper_qpos"],
        obs_dict["robot0_eef_pos"],
    ], axis=-1).astype(np.float32)
    proprio_norm = (proprio - stats["proprio_mean"]) / stats["proprio_std"]

    return agent_t, wrist_t, torch.from_numpy(proprio_norm), agent_raw, wrist_raw


def unnormalize_action(action_norm: np.ndarray, stats: dict) -> np.ndarray:
    a_min = stats["action_min"]
    a_max = stats["action_max"]
    action = 0.5 * (action_norm + 1.0) * (a_max - a_min) + a_min
    return np.clip(action, -1.0, 1.0)


def summarize_latency(latencies_ms: list[float], warmup: int = 10) -> dict:
    arr = np.array(latencies_ms[warmup:] if len(latencies_ms) > warmup else latencies_ms, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "num_calls": int(len(arr)),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--num_episodes", type=int, default=10)
    parser.add_argument("--max_steps", type=int, default=220)
    parser.add_argument("--num_inference_steps", type=int, default=10)
    parser.add_argument("--use_ddim", action="store_true")
    parser.add_argument("--solver", type=str, default="euler", choices=["euler", "midpoint"])
    parser.add_argument("--exec_horizon", type=int, default=8)
    parser.add_argument("--temporal_ensemble", action="store_true")
    parser.add_argument("--ensemble_k", type=float, default=0.01)
    parser.add_argument("--obs_noise_std", type=float, default=0.0)
    parser.add_argument("--save_video", action="store_true")
    parser.add_argument("--video_dir", type=str, default="videos/eval_out")
    parser.add_argument("--save_json", type=str, default="")
    return parser.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    train_args = ckpt["args"]
    stats = ckpt["stats"]
    obs_horizon = train_args["obs_horizon"]
    pred_horizon = train_args["pred_horizon"]
    policy_type = train_args.get("policy_type", "ddpm_unet")
    suite_name = train_args.get("suite_name", "libero_spatial")

    if policy_type == "flow_dit":
        policy = FlowMatchingDiTPolicy(
            obs_horizon=obs_horizon,
            pred_horizon=pred_horizon,
            pretrained_vision=False,
        ).to(device)
        sampler_name = f"FlowDiT-{args.solver}-{args.num_inference_steps}"
    else:
        policy = VisuomotorDiffusionPolicy(
            obs_horizon=obs_horizon,
            pred_horizon=pred_horizon,
            pretrained_vision=False,
        ).to(device)
        sampler_name = f"DDIM-{args.num_inference_steps}" if args.use_ddim else f"DDPM-{args.num_inference_steps}"

    policy.load_state_dict(ckpt["ema_model"])
    policy.eval()

    text_encoder = FrozenCLIPTextEncoder()
    task_suite = benchmark.get_benchmark_dict()[suite_name]()
    if args.save_video:
        os.makedirs(args.video_dir, exist_ok=True)

    print(f"\n[Eval] 套件: {suite_name} | 架构: {policy_type} | 采样器: {sampler_name} | TE: {args.temporal_ensemble} | Episodes/Task: {args.num_episodes}")

    per_task_logs = []
    infer_latencies_ms = []

    for task_id in range(task_suite.n_tasks):
        task = task_suite.get_task(task_id)
        init_states = task_suite.get_task_init_states(task_id)
        lang_emb = text_encoder([task.language], device)

        env = OffScreenRenderEnv(
            bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
            camera_heights=128,
            camera_widths=128,
        )

        successes = 0
        num_eval = min(args.num_episodes, len(init_states))

        for ep in range(num_eval):
            env.seed(ep)
            env.reset()
            env.set_init_state(init_states[ep])

            dummy_action = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
            for _ in range(10):
                obs, _, _, _ = env.step(dummy_action)

            agent_q = deque(maxlen=obs_horizon)
            wrist_q = deque(maxlen=obs_horizon)
            proprio_q = deque(maxlen=obs_horizon)

            a_t, w_t, p_t, a_raw, w_raw = extract_obs(obs, stats, noise_std=args.obs_noise_std)
            for _ in range(obs_horizon):
                agent_q.append(a_t)
                wrist_q.append(w_t)
                proprio_q.append(p_t)

            frames = []
            record_this = args.save_video and (ep == 0)
            action_queue = deque()
            all_time_actions = np.zeros((args.max_steps, args.max_steps + pred_horizon, 7), dtype=np.float32)
            populated_mask = np.zeros((args.max_steps, args.max_steps + pred_horizon), dtype=bool)

            ep_success = False
            for t in range(args.max_steps):
                if record_this:
                    frames.append(np.concatenate([a_raw, w_raw], axis=1))

                need_predict = args.temporal_ensemble or (len(action_queue) == 0)
                if need_predict:
                    agent_in = torch.stack(list(agent_q), dim=0).unsqueeze(0).to(device)
                    wrist_in = torch.stack(list(wrist_q), dim=0).unsqueeze(0).to(device)
                    proprio_in = torch.stack(list(proprio_q), dim=0).unsqueeze(0).to(device)

                    torch.cuda.synchronize()
                    t_start = time.perf_counter()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        if policy_type == "flow_dit":
                            pred_chunk = policy.predict_action(
                                agent_in, wrist_in, proprio_in, lang_emb,
                                num_inference_steps=args.num_inference_steps,
                                solver=args.solver,
                            )
                        else:
                            pred_chunk = policy.predict_action(
                                agent_in, wrist_in, proprio_in, lang_emb,
                                num_inference_steps=args.num_inference_steps,
                                use_ddim=args.use_ddim,
                            )
                    torch.cuda.synchronize()
                    infer_latencies_ms.append((time.perf_counter() - t_start) * 1000.0)

                    pred_chunk = pred_chunk[0].float().cpu().numpy()
                    pred_chunk = unnormalize_action(pred_chunk, stats)

                    if args.temporal_ensemble:
                        all_time_actions[t, t:t + pred_horizon] = pred_chunk
                        populated_mask[t, t:t + pred_horizon] = True
                    else:
                        for k in range(min(args.exec_horizon, pred_horizon)):
                            action_queue.append(pred_chunk[k])

                if args.temporal_ensemble:
                    valid = populated_mask[:t + 1, t]
                    actions_for_curr = all_time_actions[:t + 1, t][valid]
                    weights = np.exp(-args.ensemble_k * np.arange(len(actions_for_curr)))
                    weights = weights / weights.sum()
                    action = (actions_for_curr * weights[:, None]).sum(axis=0)
                else:
                    action = action_queue.popleft()

                obs, reward, done, info = env.step(action.tolist())
                if done or env.check_success():
                    ep_success = True
                    if record_this:
                        _, _, _, a_raw, w_raw = extract_obs(obs, stats)
                        frames.append(np.concatenate([a_raw, w_raw], axis=1))
                    break

                a_t, w_t, p_t, a_raw, w_raw = extract_obs(obs, stats, noise_std=args.obs_noise_std)
                agent_q.append(a_t)
                wrist_q.append(w_t)
                proprio_q.append(p_t)

            if ep_success:
                successes += 1

            if record_this:
                status = "SUCCESS" if ep_success else "FAIL"
                vid_path = os.path.join(args.video_dir, f"task{task_id:02d}_{status}.mp4")
                imageio.mimsave(vid_path, frames, fps=20)

        env.close()
        sr = successes / num_eval * 100.0
        per_task_logs.append({
            "task_id": task_id,
            "language": task.language,
            "successes": successes,
            "num_episodes": num_eval,
            "success_rate": round(sr, 2),
        })
        print(f"  Task {task_id:02d} | SR: {sr:5.1f}% ({successes}/{num_eval}) | {task.language}")

    avg_sr = float(np.mean([x["success_rate"] for x in per_task_logs]))
    lat_stats = summarize_latency(infer_latencies_ms)
    single_hz = 1000.0 / lat_stats["mean_ms"]
    eff_hz = single_hz * (1 if args.temporal_ensemble else args.exec_horizon)

    print("\n" + "=" * 78)
    print(f"[总结] 套件: {suite_name} | 采样器: {sampler_name} | TE: {args.temporal_ensemble} | 平均成功率: {avg_sr:.2f}%")
    print(f"[延迟] Mean: {lat_stats['mean_ms']:.2f}±{lat_stats['std_ms']:.2f}ms | P50: {lat_stats['p50_ms']:.2f}ms | P95: {lat_stats['p95_ms']:.2f}ms | P99: {lat_stats['p99_ms']:.2f}ms | 单步频: {single_hz:.1f}Hz")
    print("=" * 78)

    if args.save_json:
        os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)
        out = {
            "suite_name": suite_name,
            "policy_type": policy_type,
            "sampler": sampler_name,
            "temporal_ensemble": args.temporal_ensemble,
            "exec_horizon": args.exec_horizon,
            "obs_noise_std": args.obs_noise_std,
            "num_episodes_per_task": args.num_episodes,
            "total_rollouts": sum(x["num_episodes"] for x in per_task_logs),
            "avg_success_rate": round(avg_sr, 2),
            "latency": {**lat_stats, "single_step_hz": round(single_hz, 1), "effective_hz": round(eff_hz, 1)},
            "per_task": per_task_logs,
        }
        with open(args.save_json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"[Log] 逐任务详细日志已保存至: {args.save_json}")


if __name__ == "__main__":
    main()
