import os
import sys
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
from eval import extract_obs, unnormalize_action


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
    """零 pycuda 依赖的 TensorRT 10 高性能推理封装（直接复用 PyTorch CUDA 显存指针）"""
    def __init__(self, engine_path: str, device: str = "cuda"):
        self.device = torch.device(device)
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        with open(engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.current_stream(self.device)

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
        keep_alive = []
        for name, dtype in self.input_specs:
            t = inputs[name].to(device=self.device, dtype=dtype).contiguous()
            keep_alive.append(t)
            self.context.set_tensor_address(name, int(t.data_ptr()))
        for name in self.output_names:
            self.context.set_tensor_address(name, int(self.outputs[name].data_ptr()))
        self.context.execute_async_v3(stream_handle=int(self.stream.cuda_stream))
        self.stream.synchronize()
        return self.outputs[self.output_names[0]]


def benchmark_backends(wrapper_fp32, trt_runner, dummy_fp32, n_warmup=30, n_runs=200):
    print("\n" + "=" * 78)
    print("[Benchmark] 推理后端速度与数值精度对比 (Batch=1, 200次实测均值)")
    print("=" * 78)
    a, w, p, l, z = dummy_fp32
    inputs_dict = {"agentview": a, "eye_in_hand": w, "proprio": p, "lang_emb": l, "init_noise": z}

    with torch.no_grad():
        for _ in range(n_warmup):
            ref_out = wrapper_fp32(a, w, p, l, z)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_runs):
            ref_out = wrapper_fp32(a, w, p, l, z)
        torch.cuda.synchronize()
        pt_fp32_ms = (time.perf_counter() - t0) * 1000.0 / n_runs

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(n_warmup):
            _ = wrapper_fp32(a, w, p, l, z)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_runs):
            _ = wrapper_fp32(a, w, p, l, z)
        torch.cuda.synchronize()
        pt_bf16_ms = (time.perf_counter() - t0) * 1000.0 / n_runs

    for _ in range(n_warmup):
        trt_out = trt_runner(inputs_dict)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_runs):
        trt_out = trt_runner(inputs_dict)
    torch.cuda.synchronize()
    trt_fp16_ms = (time.perf_counter() - t0) * 1000.0 / n_runs

    max_err = (ref_out - trt_out.float()).abs().max().item()
    mean_err = (ref_out - trt_out.float()).abs().mean().item()

    print(f"  PyTorch FP32  | 延迟: {pt_fp32_ms:6.2f} ms | 单步频: {1000/pt_fp32_ms:6.1f} Hz | 加速比: 1.00x")
    print(f"  PyTorch BF16  | 延迟: {pt_bf16_ms:6.2f} ms | 单步频: {1000/pt_bf16_ms:6.1f} Hz | 加速比: {pt_fp32_ms/pt_bf16_ms:4.2f}x")
    print(f"  TensorRT FP16 | 延迟: {trt_fp16_ms:6.2f} ms | 单步频: {1000/trt_fp16_ms:6.1f} Hz | 加速比: {pt_fp32_ms/trt_fp16_ms:4.2f}x | MeanErr: {mean_err:.5f} (Max: {max_err:.5f})")
    print("=" * 78)


@torch.no_grad()
def eval_trt_closed_loop(trt_runner, stats, obs_horizon, pred_horizon, num_episodes=10, exec_horizon=8, max_steps=220):
    print(f"\n[TRT 闭环仿真验收] 正在用 TensorRT FP16 引擎运行 LIBERO-Spatial ({num_episodes}回合/任务)...")
    device = torch.device("cuda")
    text_encoder = FrozenCLIPTextEncoder()
    task_suite = benchmark.get_benchmark_dict()["libero_spatial"]()

    task_srs = []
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
            ep_success = False
            for t in range(max_steps):
                if len(action_queue) == 0:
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
                    for k in range(min(exec_horizon, pred_horizon)):
                        action_queue.append(pred_chunk[k])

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
        task_srs.append(sr)
        print(f"  Task {task_id:02d} | TRT-FP16 SR: {sr:5.1f}% ({successes}/{num_eval}) | {task.language}")

    avg_sr = np.mean(task_srs)
    avg_lat = np.mean(latencies[10:])
    print("\n" + "=" * 78)
    print(f"[TRT-FP16 闭环总结] 10 任务平均成功率: {avg_sr:.1f}%")
    print(f"[TRT-FP16 实测速度] 单次端到端耗时: {avg_lat:.2f} ms | 单步频: {1000/avg_lat:.1f} Hz | 等效控制频: {1000/avg_lat*exec_horizon:.1f} Hz")
    print("=" * 78)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="checkpoints/flow_dit_pi0/latest.pt")
    parser.add_argument("--num_steps", type=int, default=5)
    parser.add_argument("--num_episodes", type=int, default=10)
    args = parser.parse_args()

    device = torch.device("cuda")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    train_args = ckpt["args"]
    obs_horizon = train_args["obs_horizon"]
    pred_horizon = train_args["pred_horizon"]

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
    print(f"[ONNX] 导出成功！文件大小: {os.path.getsize(onnx_path) / 1024**2:.1f} MB")

    build_trt_engine(onnx_path, engine_path, fp16=True)
    trt_runner = TRTPolicyRunner(engine_path)

    benchmark_backends(wrapper, trt_runner, dummy_inputs)
    eval_trt_closed_loop(trt_runner, ckpt["stats"], obs_horizon, pred_horizon, num_episodes=args.num_episodes)


if __name__ == "__main__":
    main()
