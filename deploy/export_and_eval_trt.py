import os
import sys
import json
import time
import argparse
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import tensorrt as trt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from models.encoders import FrozenCLIPTextEncoder
from models.flow_policy import FlowMatchingDiTPolicy
from eval import extract_obs, unnormalize_action, summarize_latency


class FlowPolicyExportWrapper(nn.Module):
    """将双视角观测编码 + K步 Euler ODE 采样融合为单一端到端静态计算图"""
    def __init__(self, policy: FlowMatchingDiTPolicy, num_steps: int = 5):
        super().__init__()
        self.obs_encoder = policy.obs_encoder
        self.dit = policy.dit
        self.num_steps = num_steps

    def forward(
        self,
        agentview: torch.Tensor,
        eye_in_hand: torch.Tensor,
        proprio: torch.Tensor,
        lang_emb: torch.Tensor,
        init_noise: torch.Tensor,
    ) -> torch.Tensor:
        cond_tokens, global_cond = self.obs_encoder(agentview, eye_in_hand, proprio, lang_emb)
        x = init_noise
        dt = 1.0 / float(self.num_steps)
        for i in range(self.num_steps):
            t_cur = torch.tensor([i * dt], device=x.device, dtype=torch.float32)
            v = self.dit(x, t_cur, cond_tokens, global_cond)
            x = x + dt * v
        return torch.clamp(x, -1.0, 1.0)


def build_trt_engine(onnx_path: str, engine_path: str, fp16: bool = True):
    print(f"\n[TRT {trt.__version__}] 正在编译 TensorRT 引擎 ({'FP16' if fp16 else 'FP32'}): {engine_path} ...")
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)

    if not parser.parse_from_file(onnx_path):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("ONNX 解析失败:\n" + "\n".join(errors))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    t0 = time.time()
    serialized = builder.build_serialized_network(network, config)
    assert serialized is not None, "TensorRT 引擎编译失败！"
    with open(engine_path, "wb") as f:
        f.write(serialized)
    print(f"[TRT] 编译成功！耗时 {time.time() - t0:.1f}s，引擎体积: {os.path.getsize(engine_path) / 1024**2:.1f} MB")


class TRTPolicyRunner:
    """零 pycuda 依赖 + 非默认独立 CUDA Stream 的 TensorRT 10 高性能推理封装"""
    def __init__(self, engine_path: str, device: str = "cuda"):
        self.device = torch.device(device)
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        with open(engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        # 使用非默认 CUDA Stream，消除 TensorRT default stream 同步警告与隐式开销
        self.stream = torch.cuda.Stream(device=self.device)

        self.input_specs = []
        self.output_names = []
        self.outputs = {}
        dtype_map = {
            trt.float32: torch.float32,
            trt.float16: torch.float16,
            trt.int32: torch.int32,
            trt.int64: torch.int64,
        }
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = dtype_map[self.engine.get_tensor_dtype(name)]
            if mode == trt.TensorIOMode.INPUT:
                self.input_specs.append((name, dtype))
            else:
                self.output_names.append(name)
                self.outputs[name] = torch.empty(shape, dtype=dtype, device=self.device)

    def __call__(self, inputs: dict) -> torch.Tensor:
        # 严格等待调用方所在流完成输入张量准备，杜绝跨流竞态
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        keep_alive = []
        with torch.cuda.stream(self.stream):
            for name, dtype in self.input_specs:
                t = inputs[name].to(device=self.device, dtype=dtype, non_blocking=True).contiguous()
                keep_alive.append(t)
                self.context.set_tensor_address(name, int(t.data_ptr()))
            for name in self.output_names:
                self.context.set_tensor_address(name, int(self.outputs[name].data_ptr()))
            self.context.execute_async_v3(stream_handle=int(self.stream.cuda_stream))
        self.stream.synchronize()
        return self.outputs[self.output_names[0]]


def benchmark_backends(wrapper_fp32, trt_runner, dummy_fp32, n_warmup=50, n_runs=300):
    print("\n" + "=" * 86)
    print(f"[Benchmark] 推理后端速度与精度对比 (Batch=1, {n_runs}次独立测速，含 P50/P95/P99)")
    print("=" * 86)
    a, w, p, l, z = dummy_fp32
    inputs_dict = {"agentview": a, "eye_in_hand": w, "proprio": p, "lang_emb": l, "init_noise": z}

    def _measure(fn):
        for _ in range(n_warmup):
            out = fn()
        times = []
        for _ in range(n_runs):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = fn()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
        return out, summarize_latency(times, warmup=0)

    with torch.no_grad():
        ref_out, s_fp32 = _measure(lambda: wrapper_fp32(a, w, p, l, z))
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _, s_bf16 = _measure(lambda: wrapper_fp32(a, w, p, l, z))
    trt_out, s_trt = _measure(lambda: trt_runner(inputs_dict))

    max_err = (ref_out - trt_out.float()).abs().max().item()
    mean_err = (ref_out - trt_out.float()).abs().mean().item()

    for name, st in [("PyTorch FP32 ", s_fp32), ("PyTorch BF16 ", s_bf16), ("TensorRT FP16", s_trt)]:
        spd = s_fp32["mean_ms"] / st["mean_ms"]
        print(f"  {name} | Mean: {st['mean_ms']:5.2f}±{st['std_ms']:4.2f}ms | P50: {st['p50_ms']:5.2f} | P95: {st['p95_ms']:5.2f} | P99: {st['p99_ms']:5.2f}ms | {1000/st['mean_ms']:6.1f}Hz | {spd:5.2f}x")
    print(f"  TensorRT FP16 数值误差 vs FP32 -> MeanErr: {mean_err:.5f} | MaxErr: {max_err:.5f}")
    print("=" * 86)
    return {"pytorch_fp32": s_fp32, "pytorch_bf16": s_bf16, "tensorrt_fp16": s_trt, "mean_err": mean_err, "max_err": max_err}


@torch.no_grad()
def eval_trt_closed_loop(
    trt_runner,
    stats,
    obs_horizon,
    pred_horizon,
    suite_name="libero_spatial",
    num_episodes=50,
    exec_horizon=8,
    max_steps=220,
    temporal_ensemble=False,
    ensemble_k=0.01,
    save_json="",
    bench_summary=None,
):
    mode_str = "Temporal Ensembling (每步重规划)" if temporal_ensemble else f"Receding Horizon (Exec={exec_horizon})"
    print(f"\n[TRT 闭环仿真验收] 套件: {suite_name} | 模式: {mode_str} | {num_episodes}回合/任务 (总计 {num_episodes*10} 回合)...")
    device = torch.device("cuda")
    text_encoder = FrozenCLIPTextEncoder()
    task_suite = benchmark.get_benchmark_dict()[suite_name]()

    per_task_logs = []
    latencies = []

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
        num_eval = min(num_episodes, len(init_states))

        for ep in range(num_eval):
            env.seed(ep)
            env.reset()
            env.set_init_state(init_states[ep])

            dummy_action = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
            for _ in range(10):
                obs, _, _, _ = env.step(dummy_action)

            agent_q, wrist_q, proprio_q = deque(maxlen=obs_horizon), deque(maxlen=obs_horizon), deque(maxlen=obs_horizon)
            a_t, w_t, p_t, _, _ = extract_obs(obs, stats)
            for _ in range(obs_horizon):
                agent_q.append(a_t)
                wrist_q.append(w_t)
                proprio_q.append(p_t)

            action_queue = deque()
            all_time_actions = np.zeros((max_steps, max_steps + pred_horizon, 7), dtype=np.float32)
            populated_mask = np.zeros((max_steps, max_steps + pred_horizon), dtype=bool)
            ep_success = False

            for t in range(max_steps):
                need_predict = temporal_ensemble or (len(action_queue) == 0)
                if need_predict:
                    inputs_dict = {
                        "agentview": torch.stack(list(agent_q), dim=0).unsqueeze(0).to(device),
                        "eye_in_hand": torch.stack(list(wrist_q), dim=0).unsqueeze(0).to(device),
                        "proprio": torch.stack(list(proprio_q), dim=0).unsqueeze(0).to(device),
                        "lang_emb": lang_emb,
                        "init_noise": torch.randn((1, pred_horizon, 7), device=device),
                    }
                    t0 = time.perf_counter()
                    pred_chunk = trt_runner(inputs_dict)
                    latencies.append((time.perf_counter() - t0) * 1000.0)

                    pred_chunk = unnormalize_action(pred_chunk[0].float().cpu().numpy(), stats)
                    if temporal_ensemble:
                        all_time_actions[t, t:t + pred_horizon] = pred_chunk
                        populated_mask[t, t:t + pred_horizon] = True
                    else:
                        for k in range(min(exec_horizon, pred_horizon)):
                            action_queue.append(pred_chunk[k])

                if temporal_ensemble:
                    valid = populated_mask[:t + 1, t]
                    actions_for_curr = all_time_actions[:t + 1, t][valid]
                    weights = np.exp(-ensemble_k * np.arange(len(actions_for_curr)))
                    weights = weights / weights.sum()
                    action = (actions_for_curr * weights[:, None]).sum(axis=0)
                else:
                    action = action_queue.popleft()

                obs, _, done, _ = env.step(action.tolist())
                if done or env.check_success():
                    ep_success = True
                    break

                a_t, w_t, p_t, _, _ = extract_obs(obs, stats)
                agent_q.append(a_t)
                wrist_q.append(w_t)
                proprio_q.append(p_t)

            if ep_success:
                successes += 1

        env.close()
        sr = successes / num_eval * 100.0
        per_task_logs.append({
            "task_id": task_id,
            "language": task.language,
            "successes": successes,
            "num_episodes": num_eval,
            "success_rate": round(sr, 2),
        })
        print(f"  Task {task_id:02d} | TRT-FP16 SR: {sr:5.1f}% ({successes:2d}/{num_eval}) | {task.language}")

    avg_sr = float(np.mean([x["success_rate"] for x in per_task_logs]))
    lat_stats = summarize_latency(latencies, warmup=20)
    single_hz = 1000.0 / lat_stats["mean_ms"]
    eff_hz = single_hz * (1 if temporal_ensemble else exec_horizon)

    print("\n" + "=" * 86)
    print(f"[TRT-FP16 全量闭环总结] 套件: {suite_name} | 模式: {mode_str} | 总回合: {sum(x['num_episodes'] for x in per_task_logs)}")
    print(f"[TRT-FP16 准确率]       10 任务平均成功率: {avg_sr:.2f}%")
    print(f"[TRT-FP16 实测延迟]     Mean: {lat_stats['mean_ms']:.2f}±{lat_stats['std_ms']:.2f}ms | P50: {lat_stats['p50_ms']:.2f}ms | P95: {lat_stats['p95_ms']:.2f}ms | P99: {lat_stats['p99_ms']:.2f}ms | 单步频: {single_hz:.1f}Hz")
    print("=" * 86)

    if save_json:
        os.makedirs(os.path.dirname(save_json) or ".", exist_ok=True)
        out = {
            "suite_name": suite_name,
            "backend": f"TensorRT-{trt.__version__}-FP16-NonDefaultStream",
            "temporal_ensemble": temporal_ensemble,
            "exec_horizon": exec_horizon,
            "num_episodes_per_task": num_episodes,
            "total_rollouts": sum(x["num_episodes"] for x in per_task_logs),
            "avg_success_rate": round(avg_sr, 2),
            "closed_loop_latency": {**lat_stats, "single_step_hz": round(single_hz, 1), "effective_hz": round(eff_hz, 1)},
            "micro_benchmark": bench_summary,
            "per_task": per_task_logs,
        }
        with open(save_json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"[Log] 逐任务全量日志已保存至: {save_json}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="checkpoints/flow_dit_pi0/latest.pt")
    parser.add_argument("--num_steps", type=int, default=5)
    parser.add_argument("--num_episodes", type=int, default=50)
    parser.add_argument("--max_steps", type=int, default=220)
    parser.add_argument("--exec_horizon", type=int, default=8)
    parser.add_argument("--temporal_ensemble", action="store_true")
    parser.add_argument("--rebuild", action="store_true", help="强制重新导出ONNX与编译引擎")
    parser.add_argument("--skip_bench", action="store_true")
    parser.add_argument("--save_json", type=str, default="")
    args = parser.parse_args()

    device = torch.device("cuda")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    train_args = ckpt["args"]
    obs_horizon = train_args["obs_horizon"]
    pred_horizon = train_args["pred_horizon"]
    suite_name = train_args.get("suite_name", "libero_spatial")

    policy = FlowMatchingDiTPolicy(
        obs_horizon=obs_horizon,
        pred_horizon=pred_horizon,
        pretrained_vision=False,
    ).to(device)
    policy.load_state_dict(ckpt["ema_model"])
    policy.eval()

    wrapper = FlowPolicyExportWrapper(policy, num_steps=args.num_steps).to(device).eval()

    onnx_path = f"deploy/flow_dit_euler{args.num_steps}.onnx"
    engine_path = f"deploy/flow_dit_euler{args.num_steps}_fp16.engine"

    dummy_inputs = (
        torch.rand(1, obs_horizon, 3, 116, 116, device=device),
        torch.rand(1, obs_horizon, 3, 116, 116, device=device),
        torch.randn(1, obs_horizon, 12, device=device),
        torch.randn(1, 512, device=device),
        torch.randn(1, pred_horizon, 7, device=device),
    )

    if args.rebuild or not os.path.exists(engine_path):
        print(f"[ONNX] 正在导出端到端计算图至 {onnx_path} ...")
        torch.onnx.export(
            wrapper,
            dummy_inputs,
            onnx_path,
            input_names=["agentview", "eye_in_hand", "proprio", "lang_emb", "init_noise"],
            output_names=["actions"],
            opset_version=17,
            do_constant_folding=True,
        )
        build_trt_engine(onnx_path, engine_path, fp16=True)
    else:
        print(f"[TRT] 复用已编译引擎: {engine_path}")

    trt_runner = TRTPolicyRunner(engine_path)
    bench_summary = None if args.skip_bench else benchmark_backends(wrapper, trt_runner, dummy_inputs)
    eval_trt_closed_loop(
        trt_runner,
        ckpt["stats"],
        obs_horizon,
        pred_horizon,
        suite_name=suite_name,
        num_episodes=args.num_episodes,
        exec_horizon=args.exec_horizon,
        max_steps=args.max_steps,
        temporal_ensemble=args.temporal_ensemble,
        save_json=args.save_json,
        bench_summary=bench_summary,
    )


if __name__ == "__main__":
    main()
