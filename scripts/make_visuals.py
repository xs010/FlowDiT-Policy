import os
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
fig, ax = plt.subplots(figsize=(8.6, 5.2))

# Baseline UNet1D (100 rollouts)
b_lat = [435.47, 49.59, 27.65]
b_sr = [95.0, 93.0, 87.0]
b_lbl = ["DDPM-100\n(435.5ms, 95.0%)", "DDIM-10\n(49.6ms, 93.0%)", "DDIM-5\n(27.7ms, 87.0%)"]

# Ours FlowDiT PyTorch (100 rollouts)
f_lat = [34.21, 20.37, 9.38]
f_sr = [95.0, 94.0, 93.0]
f_lbl = ["FlowDiT Euler-10\n(34.2ms, 95.0%)", "FlowDiT Euler-5\n(20.4ms, 94.0%)", "FlowDiT Euler-1\n(9.4ms, 93.0%)"]

# Ours FlowDiT TensorRT 10.3 FP16 (OFFICIAL 500 ROLLOUTS!)
t_exec8 = (2.66, 91.4)
t_te = (2.61, 94.4)

ax.plot(b_lat, b_sr, "o--", color="#64748b", lw=2, ms=8, label="Baseline: UNet1D + DDPM/DDIM (PyTorch, 100 ep)")
ax.scatter(f_lat, f_sr, s=110, color="#2563eb", zorder=5, label="Ours: FlowDiT (PyTorch BF16, 100 ep)")
ax.scatter([t_exec8[0]], [t_exec8[1]], s=140, marker="D", color="#f97316", zorder=6, label="Ours: TRT 10.3 FP16 Exec=8 (Official 500 ep)")
ax.scatter([t_te[0]], [t_te[1]], s=280, marker="*", color="#dc2626", zorder=7, label="Ours: TRT 10.3 FP16 + Temporal Ensembling (Official 500 ep)")

ax.axvline(20.0, color="#16a34a", linestyle=":", lw=2)
ax.text(17.5, 84.5, "50 Hz Real-Time\nThreshold (20ms)", color="#15803d", ha="right", fontsize=9.5, fontweight="bold")

for x, y, lbl, (dx, dy) in zip(b_lat, b_sr, b_lbl, [(-60, -28), (8, -24), (8, -20)]):
    ax.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, color="#475569")

for x, y, lbl, (dx, dy) in zip(f_lat, f_sr, f_lbl, [(8, 6), (-85, 8), (-25, -28)]):
    ax.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.6, color="#1d4ed8")

ax.annotate("TRT 10.3 FP16 Exec=8\n(500 ep: 91.4%, 2.66ms)",
            t_exec8, xytext=(12, -26), textcoords="offset points", fontsize=8.5, color="#c2410c", fontweight="bold")

ax.annotate("TRT 10.3 FP16 + Temporal Ensembling\nOfficial 500 ep: 94.4% (472/500)\nClosed-Loop: 2.61ms (383Hz, P99 4.04ms)\nPure TRT: 1.64ms (611Hz, 265x vs DDPM-100!)",
            t_te, xytext=(12, 8), textcoords="offset points",
            fontsize=8.8, color="#b91c1c", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", fc="#fef2f2", ec="#dc2626", lw=1.2))

ax.set_xscale("log")
ax.set_xlim(1.2, 780)
ax.set_ylim(83, 102.5)
ax.set_xlabel("End-to-End Closed-Loop Latency (ms, log scale)  ← Faster", fontweight="bold")
ax.set_ylabel("LIBERO-Spatial Avg Success Rate (%)  ↑ Higher", fontweight="bold")
ax.set_title("Accuracy vs. Latency Pareto Frontier on LIBERO-Spatial (RTX 4090)")
ax.legend(loc="lower right", frameon=True, fontsize=8.3)
plt.tight_layout()
plt.savefig("assets/pareto_latency_sr.png")
plt.close()

# ==========================================
# Figure 2: Dual Benchmark + Noise Robustness + TRT Latency (with P99)
# ==========================================
fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.7))

methods = ["Octo-Base\n(Paper)", "OpenVLA-7B\n(Paper)", "UNet1D\nDDPM-100", "FlowDiT\nTRT+Exec8", "FlowDiT\nTRT/PT+TE"]
spatial_sr = [78.9, 84.7, 95.0, 91.4, 94.4]
long_sr = [51.1, 53.7, 92.0, 89.0, 91.0]
x = np.arange(len(methods))
w = 0.36
r1 = axes[0].bar(x - w/2, spatial_sr, w, label="LIBERO-Spatial (500ep TRT)", color="#3b82f6")
r2 = axes[0].bar(x + w/2, long_sr, w, label="LIBERO-Long (100ep)", color="#f97316")
axes[0].set_xticks(x)
axes[0].set_xticklabels(methods, fontsize=8.3)
axes[0].set_ylim(0, 114)
axes[0].set_ylabel("Avg Success Rate (%)")
axes[0].set_title("(a) Dual-Suite Benchmark Results")
axes[0].legend(fontsize=8.2)
for bars in (r1, r2):
    for b in bars:
        axes[0].text(b.get_x() + b.get_width()/2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", fontsize=7.5)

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
axes[1].set_title("(b) Visual Noise Robustness (+6.0% Gain)")
axes[1].legend(fontsize=8.5)
for bars in (r1, r2):
    for b in bars:
        axes[1].text(b.get_x() + b.get_width()/2, b.get_height() + 0.6, f"{b.get_height():.1f}%", ha="center", fontsize=9, fontweight="bold")

backends = ["PyTorch\nFP32", "TRT 10.3 FP16\n(Pure, 300 runs)", "TRT 10.3 FP16 + TE\n(Closed-Loop, 57k calls)"]
means = [28.23, 1.64, 2.61]
p99s = [31.74, 1.71, 4.04]
xb = np.arange(len(backends))
b1 = axes[2].bar(xb - 0.18, means, 0.34, label="Mean Latency (ms)", color="#dc2626")
b2 = axes[2].bar(xb + 0.18, p99s, 0.34, label="P99 Latency (ms)", color="#fca5a5")
axes[2].set_xticks(xb)
axes[2].set_xticklabels(backends, fontsize=8.2)
axes[2].set_ylabel("Latency per Control Step (ms)  ↓ Lower")
axes[2].set_ylim(0, 37)
axes[2].set_title("(c) Non-Default Stream TensorRT (17.3× Faster)")
axes[2].legend(fontsize=8.2)
for b in b1:
    axes[2].text(b.get_x() + b.get_width()/2, b.get_height() + 0.6, f"{b.get_height():.2f}", ha="center", fontsize=8.2, fontweight="bold", color="#991b1b")
for b in b2:
    axes[2].text(b.get_x() + b.get_width()/2, b.get_height() + 0.6, f"{b.get_height():.2f}", ha="center", fontsize=8.0, color="#7f1d1d")

plt.tight_layout()
plt.savefig("assets/benchmark_and_deployment.png")
plt.close()
print("[OK] 两张最新论文级图表已更新完毕！")
