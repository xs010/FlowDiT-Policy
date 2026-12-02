import os
import glob
import imageio.v2 as imageio
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 200,
})

# ==========================================
# Figure 1: Pareto Curve (Latency vs SR on LIBERO-Spatial)
# ==========================================
fig, ax = plt.subplots(figsize=(8.2, 5.0))

# Baseline UNet1D
b_lat = [435.47, 49.59, 27.65]
b_sr = [95.0, 93.0, 87.0]
b_lbl = ["DDPM-100\n(435.5ms, 95%)", "DDIM-10\n(49.6ms, 93%)", "DDIM-5\n(27.7ms, 87%)"]

# Ours FlowDiT (PyTorch)
f_lat = [34.21, 20.37, 18.97, 9.38]
f_sr = [95.0, 94.0, 99.0, 93.0]
f_lbl = ["FlowDiT Euler-10\n(34.2ms, 95%)", "FlowDiT Euler-5\n(20.4ms, 94%)",
         "FlowDiT Euler-5 + TE\n(19.0ms, 99.0%!)", "FlowDiT Euler-1\n(9.4ms, 93%)"]

# Ours FlowDiT (TensorRT 10.3 FP16)
t_lat = [1.88]
t_sr = [92.0]

ax.plot(b_lat, b_sr, "o--", color="#64748b", lw=2, ms=8, label="Baseline: UNet1D + DDPM/DDIM (PyTorch)")
ax.scatter(f_lat, f_sr, s=110, color="#2563eb", zorder=5, label="Ours: FlowDiT (PyTorch BF16)")
ax.scatter(t_lat, t_sr, s=220, marker="*", color="#dc2626", zorder=6, label="Ours: FlowDiT Euler-5 (TensorRT 10.3 FP16)")

# Real-time 50Hz threshold (20ms)
ax.axvline(20.0, color="#16a34a", linestyle=":", lw=2)
ax.text(17.5, 84.5, "50 Hz Real-Time\nThreshold (20ms)", color="#15803d", ha="right", fontsize=9.5, fontweight="bold")

# Annotations
offsets_b = [(-55, -26), (8, -22), (8, -18)]
for x, y, lbl, (dx, dy) in zip(b_lat, b_sr, b_lbl, offsets_b):
    ax.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, color="#475569")

offsets_f = [(8, 6), (-80, -25), (10, -6), (-20, -26)]
for x, y, lbl, (dx, dy) in zip(f_lat, f_sr, f_lbl, offsets_f):
    ax.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.8, color="#1d4ed8", fontweight="bold" if "99.0" in lbl else "normal")

ax.annotate("TensorRT FP16 Closed-Loop\n(1.88ms / 533Hz, Pure: 1.61ms)\n270x Speedup vs DDPM-100!",
            (1.88, 92.0), xytext=(12, -32), textcoords="offset points",
            fontsize=9.2, color="#b91c1c", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#dc2626", lw=1))

ax.set_xscale("log")
ax.set_xlim(1.0, 750)
ax.set_ylim(83, 102)
ax.set_xlabel("End-to-End Inference Latency (ms, log scale)  ← Faster", fontweight="bold")
ax.set_ylabel("LIBERO-Spatial Avg Success Rate (%)  ↑ Higher", fontweight="bold")
ax.set_title("Accuracy vs. Latency Pareto Frontier on LIBERO-Spatial (RTX 4090)")
ax.legend(loc="lower right", frameon=True, fontsize=9)
plt.tight_layout()
plt.savefig("assets/pareto_latency_sr.png")
plt.close()
print("[OK] 已生成 assets/pareto_latency_sr.png")

# ==========================================
# Figure 2: Dual Benchmark + Noise Robustness + TRT Speedup
# ==========================================
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

# Panel A: Dual Benchmark Comparison
methods = ["Octo-Base\n(Published)", "OpenVLA-7B\n(Published)", "UNet1D\nDDPM-100", "FlowDiT\nEuler-5", "FlowDiT\nEuler-5+TE"]
spatial_sr = [78.9, 84.7, 95.0, 94.0, 99.0]
long_sr = [51.1, 53.7, 92.0, 89.0, 91.0]
x = np.arange(len(methods))
w = 0.36
r1 = axes[0].bar(x - w/2, spatial_sr, w, label="LIBERO-Spatial", color="#3b82f6")
r2 = axes[0].bar(x + w/2, long_sr, w, label="LIBERO-Long", color="#f97316")
axes[0].set_xticks(x)
axes[0].set_xticklabels(methods, fontsize=8.5)
axes[0].set_ylim(0, 112)
axes[0].set_ylabel("Avg Success Rate (%)")
axes[0].set_title("(a) Dual-Suite Benchmark Results")
axes[0].legend(fontsize=8.5)
for bars in (r1, r2):
    for b in bars:
        axes[0].text(b.get_x() + b.get_width()/2, b.get_height() + 1.5, f"{b.get_height():.0f}%", ha="center", fontsize=7.8)

# Panel B: Visual Noise Robustness (std = 0.08)
models_n = ["UNet1D\n(DDIM-10)", "FlowDiT\n(Euler-5)"]
clean_n = [93.0, 94.0]
noisy_n = [85.0, 91.0]
xn = np.arange(len(models_n))
r1 = axes[1].bar(xn - w/2, clean_n, w, label="Clean Obs", color="#94a3b8")
r2 = axes[1].bar(xn + w/2, noisy_n, w, label="Gaussian Noise (σ=0.08)", color="#10b981")
axes[1].set_xticks(xn)
axes[1].set_xticklabels(models_n, fontsize=9.5)
axes[1].set_ylim(70, 102)
axes[1].set_ylabel("LIBERO-Spatial Success Rate (%)")
axes[1].set_title("(b) Visual Noise Robustness (+6% Gain)")
axes[1].legend(fontsize=8.5)
for bars in (r1, r2):
    for b in bars:
        axes[1].text(b.get_x() + b.get_width()/2, b.get_height() + 0.6, f"{b.get_height():.1f}%", ha="center", fontsize=9, fontweight="bold")

# Panel C: Deployment Latency Breakdown (FlowDiT Euler-5)
backends = ["PyTorch\nFP32", "PyTorch\nBF16", "TensorRT 10.3\nFP16 (Pure)", "TensorRT 10.3\nFP16 (Closed-Loop)"]
lats = [20.21, 17.22, 1.61, 1.88]
colors = ["#64748b", "#3b82f6", "#dc2626", "#ef4444"]
bars = axes[2].bar(backends, lats, color=colors, width=0.55)
axes[2].set_ylabel("Latency per Chunk (ms)  ↓ Lower")
axes[2].set_ylim(0, 24.5)
axes[2].set_title("(c) TensorRT 10.3 Deployment (12.6× Faster)")
axes[2].tick_params(axis="x", labelsize=8.5)
for b, val in zip(bars, lats):
    hz = 1000.0 / val
    axes[2].text(b.get_x() + b.get_width()/2, val + 0.5, f"{val:.2f}ms\n({hz:.0f}Hz)", ha="center", fontsize=8.5, fontweight="bold")

plt.tight_layout()
plt.savefig("assets/benchmark_and_deployment.png")
plt.close()
print("[OK] 已生成 assets/benchmark_and_deployment.png")

# ==========================================
# Demo GIF: 2x2 Grid (2 Spatial + 2 Long Dual-View Success Videos)
# ==========================================
spatial_vids = sorted(glob.glob("videos/flow_dit_euler5/*SUCCESS*.mp4"))[:2]
long_vids = sorted(glob.glob("videos/flow_dit_long_euler5/*SUCCESS*.mp4"))[:2]
selected = spatial_vids + long_vids

if len(selected) == 4:
    clips = []
    for vp in selected:
        reader = imageio.get_reader(vp)
        frames = [f for i, f in enumerate(reader) if i % 4 == 0]  # 4x 抽帧加速预览并控制体积
        reader.close()
        clips.append(frames)

    max_len = min(max(len(c) for c in clips), 75)
    grid_frames = []
    for idx in range(max_len):
        f4 = [c[min(idx, len(c) - 1)] for c in clips]
        top = np.concatenate([f4[0], f4[1]], axis=1)
        bot = np.concatenate([f4[2], f4[3]], axis=1)
        grid = np.concatenate([top, bot], axis=0)
        grid_frames.append(grid)

    imageio.mimsave("assets/demo_grid.gif", grid_frames, fps=12, loop=0)
    print(f"[OK] 已生成 2x2 多任务双视角动图 assets/demo_grid.gif ({os.path.getsize('assets/demo_grid.gif')/1024**2:.2f} MB)")
else:
    print(f"[WARN] 仅找到 {len(selected)} 个成功视频，跳过 GIF 拼接（请检查 videos/ 目录）")
