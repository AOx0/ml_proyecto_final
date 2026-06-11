"""
SmeshTrajectoryDataset -- loads trajectory data from HDF5 for JEPA training.

Normalizes observations using stats stored in the HDF5 file (from
TrajectoryRecorder). Splits data into contiguous sequences respecting
episode boundaries (for recurrent GRU encoder).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    import h5py
except ImportError:
    h5py = None


class SmeshTrajectoryDataset(Dataset):
    """
    Load trajectory data from HDF5, yielding fixed-length sequences.

    Each sample is a dict with:
        obs_seq:    (seq_len, obs_dim) float32  -- normalized obs
        actions:    (seq_len, action_dim) float32
        next_obs:   (seq_len, obs_dim) float32  -- normalized next obs
        rewards:    (seq_len,) float32
        terminated: (seq_len,) bool

    Observations are normalized using the mean/std stored in the HDF5
    file (computed by TrajectoryRecorder on close()).

    Sequences respect episode boundaries -- no sample spans across
    episodes. Short episodes are skipped if shorter than seq_len.
    """

    def __init__(
        self,
        path: str | Path,
        seq_len: int = 32,
        stride: int = 4,
        action_dim: int = 8,  # 2 players * 4 buttons (multi mode)
    ) -> None:
        if h5py is None:
            raise ImportError("SmeshTrajectoryDataset requires h5py")

        self.path = Path(path)
        self.seq_len = seq_len
        self.stride = stride
        self.action_dim = action_dim

        with h5py.File(self.path, "r") as f:
            # Load and normalize obs
            self.obs = f["obs"][:].astype(np.float32)
            self.next_obs = f["next_obs"][:].astype(np.float32)
            self.actions = f["actions"][:].astype(np.float32)

            # Pad or trim actions to action_dim
            if self.actions.shape[1] < action_dim:
                pad = np.zeros(
                    (self.actions.shape[0], action_dim - self.actions.shape[1]),
                    dtype=np.float32,
                )
                self.actions = np.concatenate([self.actions, pad], axis=1)
            elif self.actions.shape[1] > action_dim:
                self.actions = self.actions[:, :action_dim]

            self.rewards = f["rewards"][:].astype(np.float32)
            self.terminated = f["terminated"][:].astype(np.bool_)

            # Normalize obs using stored stats
            meta = f.get("meta", {})
            if "obs_mean" in meta:
                mean = meta["obs_mean"][:].astype(np.float32)
                std = meta["obs_std"][:].astype(np.float32)
                self.obs = (self.obs - mean) / std
                self.next_obs = (self.next_obs - mean) / std
                self._obs_mean = mean
                self._obs_std = std
            else:
                self._obs_mean = None
                self._obs_std = None

            # Episode boundaries
            if "episode_lengths" in f:
                ep_lens = f["episode_lengths"][:]
            else:
                ep_lens = np.array([len(self.obs)], dtype=np.int64)

            # Build index: (episode_idx, start_within_episode)
            self._indices: list[tuple[int, int]] = []
            offset = 0
            for ep_idx, ep_len in enumerate(ep_lens):
                # Only create windows that fit within this episode
                for start in range(0, ep_len - seq_len + 1, stride):
                    self._indices.append((offset + start, offset + start + seq_len))
                offset += ep_len

    @property
    def obs_mean(self) -> np.ndarray | None:
        return self._obs_mean

    @property
    def obs_std(self) -> np.ndarray | None:
        return self._obs_std

    @property
    def obs_dim(self) -> int:
        return self.obs.shape[1]

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        start, end = self._indices[idx]
        return {
            "obs_seq": torch.from_numpy(self.obs[start:end]),
            "next_obs": torch.from_numpy(self.next_obs[start:end]),
            "actions": torch.from_numpy(self.actions[start:end]),
            "rewards": torch.from_numpy(self.rewards[start:end]),
            "terminated": torch.from_numpy(self.terminated[start:end]),
        }
