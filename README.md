# FlowDiT-Policy: Real-Time Language-Conditioned Visuomotor Manipulation via Flow Matching, DiT & TensorRT 10

[![PyTorch](https://img.shields.io/badge/PyTorch-2.3+-ee4c2c.svg)](https://pytorch.org/)
[![TensorRT](https://img.shields.io/badge/TensorRT-10.3_FP16-76b900.svg)](https://developer.nvidia.com/tensorrt)
[![Benchmark](https://img.shields.io/badge/Benchmark-LIBERO--Spatial_%26_Long-blue.svg)](https://libero-project.github.io/)

An end-to-end, real-time language-conditioned robotic manipulation framework inspired by **$\pi_0$ (Flow Matching)** and **RDT-1B (DiT)**. Built from scratch in PyTorch and deployed with a **fused, non-default CUDA stream TensorRT 10.3 FP16 engine**.

**Core Result**: While matching the accuracy of a strong 100-step DDPM UNet1D baseline (~95% on LIBERO-Spatial / ~92% on LIBERO-Long), our 5-step **Flow Matching + DiT** policy achieves **~21.4× algorithmic speedup** in PyTorch (`435.47 ms` $\rightarrow$ `20.37 ms`) and an additional **17.3× deployment speedup** via TensorRT 10.3 FP16 (`28.23 ms` FP32 $\rightarrow$ `1.64 ms` pure / `2.61 ms` closed-loop), unlocking real-time **383.3 Hz per-step Temporal Ensembling** (`94.4%` across **500 official LIBERO-Spatial rollouts**).

<p align="center">
  <img src="assets/demo_grid.gif" width="760" alt="Dual-view LIBERO-Spatial & LIBERO-Long Rollouts"/>
  <br>
  <em>Closed-loop rollouts on LIBERO-Spatial (top) and multi-stage LIBERO-Long (bottom). Each cell shows synchronized Agentview (left) and Eye-in-Hand wrist camera (right).</em>
</p>

---

## Key Highlights

1. **Algorithmic Efficiency (`100-step DDPM UNet1D` $\rightarrow$ `5-step Flow Matching DiT`)**:
   - **Vision-Language Alignment**: Dual independent ResNet18 encoders with **GroupNorm** (avoiding EMA/BN divergence), **Language FiLM modulation** (frozen CLIP), and **SpatialSoftmax** for 2D keypoint localization.
   - **Parameter-Matched Action DiT (~37.9M vs. 37.5M UNet1D)**: 4-layer Diffusion Transformer with **AdaLN-Zero** continuous timestep conditioning and **Multi-Token Cross-Attention** over 7 multimodal tokens (`[agent_t-1, agent_t, wrist_t-1, wrist_t, proprio_t-1, proprio_t, lang]`).
   - **Optimal Transport Flow Matching**: Straight-line velocity field regression with **$\pi_0$-style shifted Beta timestep sampling** (($`t = 1 - \text{Beta}(1.5, 1.0)`$)), maintaining baseline-level accuracy in **5 Euler steps** (**~21.4× faster** than 100-step DDPM in `eval.py` BF16 closed-loop).
2. **Deployment Acceleration (`TensorRT 10.3 FP16 + Non-Default CUDA Stream + Temporal Ensembling`)**:
   - Fused the dual-view encoder and unrolled 5-step Euler ODE loop into a single static ONNX graph and compiled a zero-`pycuda` **TensorRT 10.3 FP16 engine** (`76.1 MB`, `MeanErr = 0.00043` vs. FP32) running on a dedicated non-default CUDA stream with explicit `wait_stream` synchronization.
   - Achieves **17.26× speedup** in isolated Batch=1 micro-benchmark (`28.23 ms` PyTorch FP32 $\rightarrow$ `1.64 ± 0.04 ms`, `P99 1.71 ms`, `611.3 Hz`).
   - Verified on **LIBERO-Spatial official full-scale 500 rollouts** (`57,548` closed-loop calls): per-step **Temporal Ensembling** improves success rate from **91.4% (457/500) $\rightarrow$ 94.4% (472/500, +3.0 pp)** at **2.61 ms mean / 4.04 ms P99 (383.3 Hz)**. *(By contrast, per-step TE on 100-step DDPM at 435 ms/step would run at only 2.3 Hz, impractical for real-time control.)*
3. **Visual Noise Robustness (Simulation)**:
   - Under Gaussian pixel noise ($\sigma = 0.08$, 100 rollouts, `Exec=8`, no TE) on `LIBERO-Spatial`, `FlowDiT (Euler-5)` shows a smaller degradation trend (`94.0%` $\rightarrow$ `91.0%`, `-3.0 pp`) compared to `UNet1D (DDIM-10)` (`93.0%` $\rightarrow$ `85.0%`, `-8.0 pp`; `+6.0 pp` higher under noise).

---

## Experimental Results (RTX 4090)

> **Evaluation Protocol Note**: Latency numbers below distinguish three distinct protocols:
> 1. **Closed-loop PyTorch BF16** (`eval.py` with `torch.amp.autocast(bfloat16)`, 100 rollouts = 10 ep/task);
> 2. **Isolated Micro-Benchmark** (`export_and_eval_trt.py`, Batch=1, 300 independent runs with per-call `cuda.synchronize()`, comparing PyTorch FP32 vs. TensorRT 10.3 FP16);
> 3. **Official Full-Scale Closed-Loop TRT FP16** (500 rollouts = 50 ep/task on `LIBERO-Spatial`, including H2D/D2H prep and TE).

<p align="center">
  <img src="assets/pareto_latency_sr.png" width="740" alt="Pareto Curve"/>
</p>

### 1. Official Full-Scale 500-Rollout TensorRT 10.3 FP16 Verification (`LIBERO-Spatial`, 50 ep × 10 tasks)
Auditable per-task JSON logs: [`results/spatial_trt_fp16_exec8_500ep.json`](results/spatial_trt_fp16_exec8_500ep.json) | [`results/spatial_trt_fp16_te_500ep.json`](results/spatial_trt_fp16_te_500ep.json).

| Control Mode (`FlowDiT Euler-5`, TRT 10.3 FP16) | Rollouts | Avg Success Rate | Closed-Loop Mean ± Std | P50 / P95 / P99 (ms) | Single-Step Freq |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Receding Horizon (`Exec=8`, no TE, 7,707 calls) | 500 (457/500) | 91.4% | 2.66 ± 0.48 ms | 2.50 / 3.50 / 4.13 ms | 375.3 Hz |
| **Temporal Ensembling (`TE=Yes`, 57,548 calls)** | **500 (472/500)** | **94.4% (+3.0 pp)** | **2.61 ± 0.47 ms** | **2.46 / 3.37 / 4.04 ms** | **383.3 Hz** |

### 2. Dual-Suite & Sampler Comparison (`LIBERO-Spatial` & `LIBERO-Long`)
*Published generalist VLA baselines (`Octo-Base`, `OpenVLA-7B`) are paper-reported values shown for scale reference only; controlled comparisons are against our parameter-matched `UNet1D` baseline.*

| Policy Architecture | Backend & Sampler | TE | Rollouts/Suite | LIBERO-Spatial | LIBERO-Long | Closed-Loop Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Octo-Base *(Paper-reported)* | Diffusion | - | 500 | 78.9% | 51.1% | - |
| OpenVLA-7B *(Paper-reported)* | Autoregressive | - | 500 | 84.7% | 53.7% | ~150+ ms |
| Baseline (`UNet1D`, 37.5M) | PyTorch BF16, DDPM-100 | No | 100 | 95.0% | 92.0% | 435.47 ms *(Spatial)* / 411.82 ms *(Long)* |
| Baseline (`UNet1D`, 37.5M) | PyTorch BF16, DDIM-10 | No | 100 | 93.0% | 86.0% | 49.59 ms *(Spatial)* / 44.74 ms *(Long)* |
| Baseline (`UNet1D`, 37.5M) | PyTorch BF16, DDIM-5 | No | 100 | 87.0% | 94.0% | 27.65 ms *(Spatial)* / 26.56 ms *(Long)* |
| **Ours (`FlowDiT`, 37.9M)** | PyTorch BF16, Euler-10 | No | 100 | 95.0% | 86.0% | 34.21 ms *(Spatial)* / 33.76 ms *(Long)* |
| **Ours (`FlowDiT`, 37.9M)** | PyTorch BF16, Euler-5 | No | 100 | 94.0% | 89.0% | 20.37 ms *(Spatial)* / 19.94 ms *(Long)* |
| **Ours (`FlowDiT`, 37.9M)** | PyTorch BF16, Euler-5 | **Yes** | 100 | 99.0% | **91.0%** | 18.97 ms *(Spatial)* / 20.38 ms *(Long)* |
| **Ours (`FlowDiT`, 37.9M)** | **TRT 10.3 FP16, Euler-5** | **Yes** | **500** | **94.4%** | - | **2.61 ms** *(P99 4.04 ms, 383.3 Hz)* |

### 3. Deployment Micro-Benchmark (Batch=1, 300 runs) & Visual Noise Robustness

<p align="center">
  <img src="assets/benchmark_and_deployment.png" width="900" alt="Benchmark and Deployment"/>
</p>

| Deployment Backend (`FlowDiT Euler-5`, Batch=1) | Mean ± Std (ms) | P50 / P95 / P99 (ms) | Throughput (Hz) | Speedup vs FP32 | Mean Abs Err vs FP32 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PyTorch FP32 (300 runs) | 28.23 ± 1.61 | 27.67 / 30.44 / 31.74 | 35.4 Hz | 1.00× | 0.00000 |
| **TensorRT 10.3 FP16 (Pure, 300 runs)** | **1.64 ± 0.04** | **1.61 / 1.70 / 1.71** | **611.3 Hz** | **17.26×** | **0.00043** |
| **TensorRT 10.3 FP16 + TE (Closed-Loop, 57,548 calls)** | **2.61 ± 0.47** | **2.46 / 3.37 / 4.04** | **383.3 Hz** | **10.82×** | - |

| Visual Noise Robustness (`LIBERO-Spatial`, 100 rollouts, `Exec=8`, no TE) | Clean Obs | Gaussian Noise ($\sigma = 0.08$) | Drop |
| :--- | :---: | :---: | :---: |
| Baseline (`UNet1D`, DDIM-10) | 93.0% | 85.0% | -8.0 pp |
| **Ours (`FlowDiT`, Euler-5)** | **94.0%** | **91.0%** | **-3.0 pp (+6.0 pp vs Baseline)** |

---

## Quick Start

```bash
# 1. Train FlowDiT on LIBERO-Spatial (or pass --suite_name libero_10 for LIBERO-Long)
python train.py --policy_type flow_dit --time_sampling pi0_beta --exp_name flow_dit_pi0 --epochs 100

# 2. Closed-loop PyTorch evaluation with explicit-mask Temporal Ensembling & JSON logging
python eval.py --ckpt checkpoints/flow_dit_pi0/latest.pt --num_episodes 50 --num_inference_steps 5 --solver euler --temporal_ensemble --save_json results/eval.json

# 3. Export fused ONNX -> build TensorRT 10.3 FP16 engine -> run 500-rollout closed-loop verification
python deploy/export_and_eval_trt.py --ckpt checkpoints/flow_dit_pi0/latest.pt --num_steps 5 --num_episodes 50 --temporal_ensemble --save_json results/spatial_trt_fp16_te_500ep.json
