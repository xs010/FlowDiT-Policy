import os
import glob
import h5py
import torch
import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

DATA_DIR = "/root/autodl-tmp/libero_datasets/datasets/libero_spatial"
hdf5_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.hdf5")))

print(f"=== 硬件状态 ===")
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU Only'}")
with open("/proc/meminfo") as f:
    for line in f:
        if "MemAvailable" in line:
            print(f"可用内存: {int(line.split()[1]) / 1024 / 1024:.1f} GB")

print(f"\n=== 数据集统计 ({len(hdf5_files)} 个任务文件) ===")
total_demos = 0
total_steps = 0
all_actions = []

for i, fp in enumerate(hdf5_files):
    with h5py.File(fp, "r") as f:
        demos = list(f["data"].keys())
        steps = sum(f["data"][d]["actions"].shape[0] for d in demos)
        total_demos += len(demos)
        total_steps += steps
        if i == 0:
            print(f"\n示例文件: {os.path.basename(fp)}")
            d0 = f["data"][demos[0]]
            print("demo_0 顶层 keys:", list(d0.keys()))
            print("demo_0/obs keys & shapes:")
            for k in d0["obs"].keys():
                print(f"  - {k:25s}: shape={d0['obs'][k].shape}, dtype={d0['obs'][k].dtype}")
            print(f"actions shape={d0['actions'].shape}, dtype={d0['actions'].dtype}")
        for d in demos:
            all_actions.append(f["data"][d]["actions"][:])

all_actions = np.concatenate(all_actions, axis=0)
print(f"\n总轨迹数 (demos): {total_demos}")
print(f"总时间步 (frames): {total_steps} (双视角 128x128 uint8 全部加载进内存约需 {total_steps * 128 * 128 * 3 * 2 / 1024**3:.2f} GB)")
print(f"Action min: {np.round(all_actions.min(axis=0), 3)}")
print(f"Action max: {np.round(all_actions.max(axis=0), 3)}")

# === 核心校验: HDF5 图像方向 vs 在线环境图像方向 ===
print("\n=== 离线 HDF5 与在线 Env 图像方向校验 ===")
task_suite = benchmark.get_benchmark_dict()["libero_spatial"]()
task = task_suite.get_task(0)
task_file = os.path.join(DATA_DIR, f"{task.name}_demo.hdf5")

with h5py.File(task_file, "r") as f:
    h5_img = f["data"]["demo_0"]["obs"]["agentview_rgb"][0]
    h5_init_state = f["data"]["demo_0"]["states"][0]

env = OffScreenRenderEnv(
    bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
    camera_heights=128,
    camera_widths=128,
)
env.reset()
obs = env.set_init_state(h5_init_state)
env_img = obs["agentview_image"]
env.close()

diff_direct = np.abs(h5_img.astype(float) - env_img.astype(float)).mean()
diff_flip_v = np.abs(h5_img.astype(float) - env_img[::-1].astype(float)).mean()
diff_flip_hv = np.abs(h5_img.astype(float) - env_img[::-1, ::-1].astype(float)).mean()
print(f"直接对比像素误差:     {diff_direct:.2f}")
print(f"上下翻转对比像素误差: {diff_flip_v:.2f}")
print(f"180度旋转对比像素误差:{diff_flip_hv:.2f}")
