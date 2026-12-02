import os
import h5py
import torch
import numpy as np
from torch.utils.data import Dataset
from libero.libero import benchmark


class LiberoSpatialDataset(Dataset):
    """全内存缓存的 LIBERO 多任务数据集，支持 Action Chunking 与视觉随机裁剪"""
    def __init__(
        self,
        data_dir: str,
        suite_name: str = "libero_spatial",
        obs_horizon: int = 2,
        pred_horizon: int = 16,
        crop_size: int = 116,
        is_train: bool = True,
    ):
        super().__init__()
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.crop_size = crop_size
        self.is_train = is_train

        task_suite = benchmark.get_benchmark_dict()[suite_name]()
        self.num_tasks = task_suite.n_tasks
        self.task_languages = [task_suite.get_task(i).language for i in range(self.num_tasks)]

        self.episodes = []
        self.indices = []  # (ep_idx, t)
        all_actions = []
        all_proprios = []

        print(f"[Dataset] 正在将 {suite_name} 全部轨迹加载至内存...")
        for task_id in range(self.num_tasks):
            task = task_suite.get_task(task_id)
            hdf5_path = os.path.join(data_dir, f"{task.name}_demo.hdf5")
            with h5py.File(hdf5_path, "r") as f:
                for demo_key in sorted(f["data"].keys()):
                    demo = f["data"][demo_key]
                    # 统一上下翻转 [::-1] 转为正立图像，保持 uint8 省内存
                    agent_imgs = np.ascontiguousarray(demo["obs"]["agentview_rgb"][:][:, ::-1])
                    wrist_imgs = np.ascontiguousarray(demo["obs"]["eye_in_hand_rgb"][:][:, ::-1])

                    # 12D 本体状态: joint(7) + gripper(2) + ee_pos(3)
                    proprio = np.concatenate([
                        demo["obs"]["joint_states"][:],
                        demo["obs"]["gripper_states"][:],
                        demo["obs"]["ee_pos"][:],
                    ], axis=-1).astype(np.float32)

                    actions = demo["actions"][:].astype(np.float32)
                    T = actions.shape[0]

                    ep_idx = len(self.episodes)
                    self.episodes.append({
                        "agentview": agent_imgs,
                        "eye_in_hand": wrist_imgs,
                        "proprio": proprio,
                        "actions": actions,
                        "task_id": task_id,
                        "language": task.language,
                    })
                    for t in range(T):
                        self.indices.append((ep_idx, t))

                    all_actions.append(actions)
                    all_proprios.append(proprio)

        all_actions = np.concatenate(all_actions, axis=0)
        all_proprios = np.concatenate(all_proprios, axis=0)

        # 计算归一化统计量 (Action -> [-1, 1], Proprio -> Z-score)
        self.stats = {
            "action_min": all_actions.min(axis=0).astype(np.float32),
            "action_max": all_actions.max(axis=0).astype(np.float32),
            "proprio_mean": all_proprios.mean(axis=0).astype(np.float32),
            "proprio_std": np.maximum(all_proprios.std(axis=0), 1e-6).astype(np.float32),
        }
        print(f"[Dataset] 加载完成！共 {len(self.episodes)} 条轨迹，{len(self.indices)} 个样本帧。")

    def normalize_action(self, action: np.ndarray) -> np.ndarray:
        a_min = self.stats["action_min"]
        a_max = self.stats["action_max"]
        return 2.0 * (action - a_min) / np.maximum(a_max - a_min, 1e-6) - 1.0

    def normalize_proprio(self, proprio: np.ndarray) -> np.ndarray:
        return (proprio - self.stats["proprio_mean"]) / self.stats["proprio_std"]

    def _crop_images(self, imgs: np.ndarray) -> torch.Tensor:
        # imgs: (T_o, H, W, 3) uint8 -> (T_o, 3, crop, crop) float32 in [0, 1]
        _, H, W, _ = imgs.shape
        c = self.crop_size
        if self.is_train:
            top = np.random.randint(0, H - c + 1)
            left = np.random.randint(0, W - c + 1)
        else:
            top = (H - c) // 2
            left = (W - c) // 2
        cropped = imgs[:, top:top + c, left:left + c, :]
        tensor = torch.from_numpy(np.ascontiguousarray(cropped)).permute(0, 3, 1, 2).float() / 255.0
        return tensor

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        ep_idx, t = self.indices[idx]
        ep = self.episodes[ep_idx]
        T = ep["actions"].shape[0]

        # 观测序列 [t - T_o + 1, ..., t]，不足在开头重复第 0 帧
        obs_idxs = [max(0, t - self.obs_horizon + 1 + i) for i in range(self.obs_horizon)]
        agentview = self._crop_images(ep["agentview"][obs_idxs])
        eye_in_hand = self._crop_images(ep["eye_in_hand"][obs_idxs])
        proprio = self.normalize_proprio(ep["proprio"][obs_idxs])

        # 动作块 [t, t + 1, ..., t + T_p - 1]，超出末尾用静止增量 + 保持末帧夹爪状态填充
        end_t = t + self.pred_horizon
        if end_t <= T:
            action_chunk = ep["actions"][t:end_t]
        else:
            valid = ep["actions"][t:T]
            pad_len = end_t - T
            pad_action = np.zeros((pad_len, 7), dtype=np.float32)
            pad_action[:, -1] = ep["actions"][-1, -1]  # 保持最后一步夹爪开合指令
            action_chunk = np.concatenate([valid, pad_action], axis=0)

        action_chunk = self.normalize_action(action_chunk)

        return {
            "agentview": agentview,                        # (T_o, 3, 116, 116)
            "eye_in_hand": eye_in_hand,                    # (T_o, 3, 116, 116)
            "proprio": torch.from_numpy(proprio),          # (T_o, 12)
            "actions": torch.from_numpy(action_chunk),     # (T_p, 7)
            "task_id": ep["task_id"],
            "language": ep["language"],
        }
