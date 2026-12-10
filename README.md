# FlowDiT-Policy: Real-Time Language-Conditioned Visuomotor Manipulation via Flow Matching, DiT & TensorRT 10

[![PyTorch](https://img.shields.io/badge/PyTorch-2.3+-ee4c2c.svg)](https://pytorch.org/)
[![TensorRT](https://img.shields.io/badge/TensorRT-10.3_FP16-76b900.svg)](https://developer.nvidia.com/tensorrt)
[![Benchmark](https://img.shields.io/badge/Benchmark-LIBERO--Spatial_%26_Long-blue.svg)](https://libero-project.github.io/)

An end-to-end, real-time language-conditioned robotic manipulation framework inspired by **$\pi_0$ (Flow Matching)** and **RDT-1B (DiT)**. Built from scratch in PyTorch and deployed with a **fused, non-default CUDA stream TensorRT 10.3 FP16 engine**, achieving **94.4% on full-scale LIBERO-Spatial (500 official rollouts)**, **91.0% on multi-stage LIBERO-Long**, and **1.64 ms pure / 2.61 ms closed-loop (383.3 Hz, P99 4.04 ms)** with per-step Temporal Ensembling (**17.3× faster** than PyTorch FP32 and **>260× faster** than DDPM-100).

<p align="center">
  <img src="assets/demo_grid.gif" width="760" alt="Dual-view LIBERO-Spatial & LIBERO-Long Rollouts"/>
  <br>
  <em>Closed-loop rollouts on LIBERO-Spatial (top) and multi-stage LIBERO-Long (bottom). Each cell shows synchronized Agentview (left) and Eye-in-Hand wrist camera (right).</em>
</p>

---

## Key Highlights

1. **Architecture Upgrade (`UNet1D + DDPM` $\rightarrow$ `Multimodal DiT + Conditional Flow Matching`)**:
   - **Vision-Language Alignment**: Dual independent ResNet18 encoders with **GroupNorm** (preventing EMA/BN divergence), **Language FiLM modulation** (frozen CLIP), and **SpatialSoftmax** for 2D spatial keypoint localization.
   - **Action DiT Backbone**: 4-layer Diffusion Transformer (~37.9M total params, parameter-matched to 37.5M UNet baseline) with **AdaLN-Zero** continuous timestep conditioning and **Multi-Token Cross-Attention** over 7 multimodal tokens (`[agent_t-1, agent_t, wrist_t-1, wrist_t, proprio_t-1, proprio_t, lang]`).
   - **Optimal Transport Flow Matching**: Straight-line velocity field regression with **$\pi_0$-style shifted Beta timestep sampling** ($t = 1 - \text{Beta}(1.5, 1.0)$), compressing ODE sampling from 100 steps down to **5 Euler steps**.
2. **Algorithm–Deployment Co-Design (`TensorRT 10.3 FP16 + Non-Default CUDA Stream + Temporal Ensembling`)**:
   - Fused the dual-view encoder and unrolled 5-step Euler ODE loop into a single static ONNX graph and compiled a zero-`pycuda` **TensorRT 10.3 FP16 engine** (`76.1 MB`, `MeanErr = 0.00043`) running on a dedicated non-default CUDA stream with explicit stream synchronization (`wait_stream`).
   - Verified over **57,548 consecutive real-time closed-loop calls (500 official rollouts)**: per-step **Temporal Ensembling** boosts LIBERO-Spatial success rate from **91.4% $\rightarrow$ 94.4% (+3.0%)** while running at **2.61 ms mean / 4.04 ms P99 (383.3 Hz)**.
3. **Strong Sim2Real Visual Noise Robustness**:
   - Under heavy Gaussian camera noise ($\sigma = 0.08$), Multimodal Cross-Attention DiT retains **91.0%** success rate vs. **85.0%** for UNet1D (**+6.0%** robustness gain).

---

## Experimental Results (RTX 4090)

<p align="center">
  <img src="assets/pareto_latency_sr.png" width="740" alt="Pareto Curve"/>
</p>

### 1. Official Full-Scale 500-Rollout TensorRT 10.3 FP16 Verification (`LIBERO-Spatial`, 50 ep × 10 tasks)
Full auditable per-task JSON logs are provided in [`results/spatial_trt_fp16_exec8_500ep.json`](results/spatial_trt_fp16_exec8_500ep.json) and [`results/spatial_trt_fp16_te_500ep.json`](results/spatial_trt_fp16_te_500ep.json).

| Control Mode (`FlowDiT Euler-5`, TRT 10.3 FP16) | Total Rollouts | Avg Success Rate | Closed-Loop Mean ± Std | P50 / P95 / P99 (ms) | Single-Step Freq |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Receding Horizon (`Exec=8`, 7,707 calls) | 500 (457/500) | 91.4% | 2.66 ± 0.48 ms | 2.50 / 3.50 / 4.13 ms | 375.3 Hz |
| **Temporal Ensembling (57,548 calls)** | **500 (472/500)** | **94.4% (+3.0%)** | **2.61 ± 0.47 ms** | **2.46 / 3.37 / 4.04 ms** | **383.3 Hz** |

### 2. Dual-Benchmark & Sampler Ablation (`LIBERO-Spatial` & `LIBERO-Long`)

| Policy Architecture | Sampler / Steps | LIBERO-Spatial SR | LIBERO-Long SR | Latency (ms) | Speedup vs DDPM-100 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Octo-Base *(Published, 500 ep)* | Diffusion | 78.9% | 51.1% | - | - |
| OpenVLA-7B *(Published, 500 ep)* | Autoregressive | 84.7% | 53.7% | ~150+ | - |
| Baseline (`UNet1D`, 37.5M) | DDPM-100 *(100 ep)* | 95.0% | 92.0% | 435.47 | 1.0× |
| Baseline (`UNet1D`, 37.5M) | DDIM-10 *(100 ep)* | 93.0% | 86.0% | 49.59 | 8.8× |
| Baseline (`UNet1D`, 37.5M) | DDIM-5 *(100 ep)* | 87.0% | 94.0% | 27.65 | 15.7× |
| **Ours (`FlowDiT`, 37.9M)** | **Euler-5 (PyTorch, 100 ep)** | **94.0%** | **89.0%** | 20.37 | 21.4× |
| **Ours (`FlowDiT`, 37.9M)** | **Euler-5 + TE (PyTorch, 100 ep)** | **99.0%** | **91.0%** | 18.97 | 23.0× |
| **Ours (`FlowDiT`, TRT 10.3 FP16)** | **Euler-5 + TE (Official 500 ep)** | **94.4%** | - | **1.64** *(2.61 loop)* | **265.5×** *(167× loop)* |

### 3. Deployment Micro-Benchmark (Batch=1, 300 runs, Non-Default CUDA Stream) & Visual Robustness

<p align="center">
  <img src="assets/benchmark_and_deployment.png" width="900" alt="Benchmark and Deployment"/>
</p>

| Backend (`FlowDiT Euler-5`, Batch=1) | Mean ± Std (ms) | P50 / P95 / P99 (ms) | Throughput (Hz) | Speedup | Mean Abs Err vs FP32 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PyTorch FP32 | 28.23 ± 1.61 | 27.67 / 30.44 / 31.74 | 35.4 Hz | 1.00× | 0.00000 |
| **TensorRT 10.3 FP16 (Pure)** | **1.64 ± 0.04** | **1.61 / 1.70 / 1.71** | **611.3 Hz** | **17.26×** | **0.00043** |
| **TensorRT 10.3 FP16 + TE (Closed-Loop)** | **2.61 ± 0.47** | **2.46 / 3.37 / 4.04** | **383.3 Hz** | **10.82×** | - |

---

## Quick Start

```bash
# 1. Train FlowDiT on LIBERO-Spatial (or pass --suite_name libero_10 for LIBERO-Long)
python train.py --policy_type flow_dit --time_sampling pi0_beta --exp_name flow_dit_pi0 --epochs 100

# 2. Closed-loop PyTorch evaluation with explicit-mask Temporal Ensembling & JSON logging
python eval.py --ckpt checkpoints/flow_dit_pi0/latest.pt --num_episodes 50 --num_inference_steps 5 --solver euler --temporal_ensemble --save_json results/eval.json

# 3. Export fused ONNX -> build TensorRT 10.3 FP16 engine -> run 500-rollout closed-loop verification
python deploy/export_and_eval_trt.py --ckpt checkpoints/flow_dit_pi0/latest.pt --num_steps 5 --num_episodes 50 --temporal_ensemble --save_json results/spatial_trt_fp16_te_500ep.json
