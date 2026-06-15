"""Frame stacking wrapper for temporal context.

Stacks the last K observations into a single flat vector:
  obs_stacked = [obs_{t-K+1}, obs_{t-K+2}, ..., obs_t]
  shape: (K * obs_dim,)

This gives MLP encoders velocity/acceleration cues, and gives GRU
encoders richer per-frame input so the hidden state is less critical.

Works as both a gym.Wrapper (for online collection) and a standalone
buffer class (for offline BC/JEPA training on trajectory data).
"""
from __future__ import annotations

from collections import deque

import gymnasium as gym
import numpy as np


# ctx:annotate FrameStackWrapper
class FrameStackWrapper(gym.Wrapper):
    """Gym wrapper that stacks the last K observations.

    The returned observation has shape (K * obs_dim,) instead of (obs_dim,).
    On reset, the buffer is filled with copies of the initial observation.
    """

    def __init__(self, env: gym.Env, k: int = 4):
        super().__init__(env)
        self._k = k
        obs_space = env.observation_space
        self._obs_dim = obs_space.shape[0]
        self._buffer: deque[np.ndarray] = deque(maxlen=k)
        low = np.tile(obs_space.low, k)
        high = np.tile(obs_space.high, k)
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._buffer.clear()
        for _ in range(self._k):
            self._buffer.append(obs.copy())
        return self._get_stacked(), info

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        self._buffer.append(obs)
        return self._get_stacked(), reward, term, trunc, info

    def _get_stacked(self) -> np.ndarray:
        return np.concatenate(list(self._buffer), axis=0)


# ctx:annotate FrameStackBuffer
class FrameStackBuffer:
    """Offline frame stacking buffer for trajectory data.

    Usage:
        buf = FrameStackBuffer(k=4, obs_dim=53)
        stacked = buf.process_sequence(obs_seq)  # (T, K*obs_dim)
    """

    def __init__(self, k: int = 4, obs_dim: int = 53):
        self._k = k
        self._obs_dim = obs_dim
        self._stacked_dim = k * obs_dim

    def process_sequence(self, obs_seq: np.ndarray) -> np.ndarray:
        """Convert (T, obs_dim) -> (T, K*obs_dim) with frame stacking.

        For each timestep t, the stacked obs is [obs_{t-K+1}, ..., obs_t].
        At the start of the sequence (t < K-1), earlier frames are padded
        with copies of obs_0.
        """
        T = obs_seq.shape[0]
        result = np.zeros((T, self._stacked_dim), dtype=obs_seq.dtype)

        for t in range(T):
            start = max(0, t - self._k + 1)
            # Number of actual frames available
            n_actual = t - start + 1
            # Pad with copies of the earliest available frame
            n_pad = self._k - n_actual

            if n_pad > 0:
                # Repeat the first available frame n_pad times
                pad_frame = obs_seq[start]
                for i in range(n_pad):
                    result[t, i * self._obs_dim:(i + 1) * self._obs_dim] = pad_frame
                offset = n_pad
            else:
                offset = 0

            # Fill in actual frames
            for i in range(n_actual):
                src_idx = start + i
                result[t, (offset + i) * self._obs_dim:(offset + i + 1) * self._obs_dim] = obs_seq[src_idx]

        return result
