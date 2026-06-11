"""
Trajectory Recorder -- HDF5-backed Gymnasium wrapper for offline training.

Records (obs, action, reward, next_obs, done, info) transitions to HDF5.
Buffers in memory, flushes to disk periodically. Computes and exports
obs normalization stats on close().

Key temporal alignment:
  - obs  = info["prev_obs"] from Layer 4 (s_t, available when action was chosen)
  - next_obs = the obs returned by step() (s_{t+1})
This is correct for (s_t, a_t, s_{t+1}) triples used by JEPA and offline RL.

Depends on: h5py (pip install h5py)
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

try:
    import h5py
except ImportError:
    h5py = None  # will raise on construction


# ctx:annotate TrajectoryRecorder
class TrajectoryRecorder(gym.Wrapper):
    """
    Records transitions to HDF5 for offline training.

    Usage::

        env = SmeshLiteEnv()
        recorder = TrajectoryRecorder(env, path="data/session.h5")
        obs, _ = recorder.reset()
        for _ in range(100_000):
            obs, r, term, trunc, info = recorder.step(env.action_space.sample())
            if term or trunc:
                obs, _ = recorder.reset()
        recorder.close()

    Data layout (HDF5)::

        /
          meta/
            env_id, obs_mode, action_mode, n_players, created
            obs_mean, obs_std, obs_count    # normalization stats
          obs              (T, obs_dim)      float32
          next_obs         (T, obs_dim)      float32
          actions          (T, action_dim)   uint8
          rewards          (T,)              float32
          terminated       (T,)              bool
          truncated        (T,)              bool
          applied_actions  (T, n_players, 4) uint8    [optional]
          action_masks     (T, n_players, 4) bool    [optional]
          rewards_per_agent (T, n_players)  float32  [optional]
          states           (T,)             string   [optional, JSON]
          episode_lengths  (N,)             int64
    """

    def __init__(
        self,
        env: gym.Env,
        path: str | Path,
        buffer_size: int = 100_000,
        record_states: bool = False,
        record_applied_actions: bool = True,
        record_action_masks: bool = True,
        record_rewards_per_agent: bool = True,
    ) -> None:
        if h5py is None:
            raise ImportError(
                "TrajectoryRecorder requires h5py. Install with: pip install h5py"
            )
        super().__init__(env)
        self.path = Path(path)
        self.buffer_size = buffer_size
        self.record_states = record_states
        self.record_applied_actions = record_applied_actions
        self.record_action_masks = record_action_masks
        self.record_rewards_per_agent = record_rewards_per_agent

        # Welford stats for obs normalization (across all recorded obs)
        self._obs_count = 0
        self._obs_mean: np.ndarray | None = None
        self._obs_m2: np.ndarray | None = None  # sum of squared deltas (for Welford)

        # Transition buffers
        self._buffer: dict[str, list] = {
            "obs": [],
            "next_obs": [],
            "actions": [],
            "rewards": [],
            "terminated": [],
            "truncated": [],
        }
        if record_states:
            self._buffer["states"] = []
        if record_applied_actions:
            self._buffer["applied_actions"] = []
        if record_action_masks:
            self._buffer["action_masks"] = []
        if record_rewards_per_agent:
            self._buffer["rewards_per_agent"] = []

        self._episode_lengths: list[int] = []
        self._current_episode_length = 0
        self._last_obs: np.ndarray | None = None
        self._total_steps = 0

    # ------------------------------------------------------------------
    # Gymnasium interface
    # ------------------------------------------------------------------

    def reset(self, **kwargs):
        # If we have a current episode in progress, record its length
        # (even if it didn't terminate -- e.g., recording stopped mid-episode,
        # or auto-reset happened due to truncation)
        if self._current_episode_length > 0:
            self._episode_lengths.append(self._current_episode_length)
        obs, info = super().reset(**kwargs)
        self._last_obs = obs.copy()
        self._current_episode_length = 0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)

        # Record transition: obs = prev_obs (s_t), next_obs = current obs (s_{t+1})
        prev_obs = info.get("prev_obs", self._last_obs)
        if prev_obs is None:
            prev_obs = self._last_obs
        if prev_obs is None:
            # Edge case: very first step with no info["prev_obs"]
            # Skip recording this transition
            self._last_obs = obs.copy()
            self._current_episode_length += 1
            self._total_steps += 1
            return obs, reward, terminated, truncated, info

        self._buffer["obs"].append(prev_obs.copy())
        self._buffer["next_obs"].append(obs.copy())
        self._buffer["actions"].append(np.asarray(action, dtype=np.uint8).flatten())
        self._buffer["rewards"].append(float(reward))
        self._buffer["terminated"].append(bool(terminated))
        self._buffer["truncated"].append(bool(truncated))

        # Optional fields from info dict
        if self.record_states:
            state = info.get("state")
            if state is None:
                state = getattr(self.env, "match", getattr(self.env.unwrapped, "match", None))
                if state is not None:
                    state = state.get_state()
            self._buffer["states"].append(json.dumps(state) if state is not None else "")

        if self.record_applied_actions:
            aa = info.get("applied_actions", [])
            self._buffer["applied_actions"].append(
                np.asarray(aa, dtype=np.uint8).flatten()
            )

        if self.record_action_masks:
            am = info.get("action_masks", [])
            self._buffer["action_masks"].append(
                np.asarray(am, dtype=np.bool_).flatten()
            )

        if self.record_rewards_per_agent:
            ra = info.get("rewards", [])
            self._buffer["rewards_per_agent"].append(
                np.asarray(ra, dtype=np.float32).flatten()
            )

        # Update Welford stats for obs normalization
        self._update_obs_stats(prev_obs)

        self._last_obs = obs.copy()
        self._current_episode_length += 1
        self._total_steps += 1

        # End of episode
        if terminated or truncated:
            self._episode_lengths.append(self._current_episode_length)
            self._current_episode_length = 0
        # Note: episode length is also recorded on reset() for in-progress episodes

        # Flush if buffer is full
        if self._total_steps % self.buffer_size == 0:
            self._flush()

        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        # Record the final in-progress episode (if any)
        if self._current_episode_length > 0:
            self._episode_lengths.append(self._current_episode_length)
            self._current_episode_length = 0
        if self._total_steps > 0:
            self._flush(final=True)
        super().close()

    # ------------------------------------------------------------------
    # Internal: Welford's online stats for obs normalization
    # ------------------------------------------------------------------

    def _update_obs_stats(self, obs: np.ndarray) -> None:
        obs_f = obs.astype(np.float64)
        self._obs_count += 1
        if self._obs_mean is None:
            self._obs_mean = obs_f.copy()
            self._obs_m2 = np.zeros_like(obs_f)
        else:
            delta = obs_f - self._obs_mean
            self._obs_mean += delta / self._obs_count
            delta2 = obs_f - self._obs_mean
            self._obs_m2 += delta * delta2

    # ------------------------------------------------------------------
    # Internal: flush buffer to HDF5
    # ------------------------------------------------------------------

    def _flush(self, final: bool = False) -> None:
        """Write buffered data to HDF5 file (append mode)."""
        n = len(self._buffer["obs"])
        has_episode_lengths = len(self._episode_lengths) > 0

        # Skip if nothing to write at all
        if n == 0 and not has_episode_lengths and not final:
            return
        if n == 0 and not has_episode_lengths and not (final and self._obs_mean is not None):
            return

        self.path.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if self.path.exists() else "w"

        with h5py.File(self.path, mode) as f:
            # First flush: write metadata
            if "meta" not in f:
                meta = f.create_group("meta")
                env_id = self.env.spec.id if self.env.spec else "Unknown"
                meta.create_dataset("env_id", data=env_id)
                meta.create_dataset("obs_mode", data=getattr(self.env, "obs_mode", "unknown"))
                meta.create_dataset("action_mode", data=getattr(self.env, "action_mode", "unknown"))
                meta.create_dataset("n_players", data=getattr(self.env, "n_players", 2))
                meta.create_dataset("created", data=time.strftime("%Y-%m-%dT%H:%M:%S"))

            # Write each dataset (append if exists)
            for key, data_list in self._buffer.items():
                if not data_list:
                    continue
                if key == "states":
                    # Variable-length strings
                    dt = h5py.string_dtype()
                    if key not in f:
                        ds = f.create_dataset(
                            key, shape=(0,), dtype=dt,
                            maxshape=(None,), chunks=True,
                        )
                    else:
                        ds = f[key]
                    old_len = ds.shape[0]
                    item_count = len(data_list)
                    ds.resize(old_len + item_count, axis=0)
                    for i, s in enumerate(data_list):
                        ds[old_len + i] = s
                else:
                    arr = np.stack(data_list)
                    item_count = len(arr)
                    if key not in f:
                        ds = f.create_dataset(
                            key, data=arr,
                            maxshape=(None,) + arr.shape[1:],
                            chunks=True, compression="gzip",
                        )
                    else:
                        ds = f[key]
                        old_len = ds.shape[0]
                        ds.resize(old_len + item_count, axis=0)
                        ds[old_len:old_len + item_count] = arr

            # Episode lengths
            if "episode_lengths" not in f:
                f.create_dataset(
                    "episode_lengths",
                    data=np.array(self._episode_lengths, dtype=np.int64),
                    maxshape=(None,), chunks=True,
                )
            else:
                el = f["episode_lengths"]
                old_len = el.shape[0]
                el.resize(old_len + len(self._episode_lengths), axis=0)
                el[old_len:] = self._episode_lengths

            # On final flush: write obs normalization stats
            if final and self._obs_mean is not None:
                obs_mean = self._obs_mean.astype(np.float32)
                obs_std = np.sqrt(self._obs_m2 / max(self._obs_count, 2)).astype(np.float32) + 1e-8
                if "obs_mean" in f["meta"]:
                    del f["meta"]["obs_mean"]
                    del f["meta"]["obs_std"]
                    del f["meta"]["obs_count"]
                f["meta"].create_dataset("obs_mean", data=obs_mean)
                f["meta"].create_dataset("obs_std", data=obs_std)
                f["meta"].create_dataset("obs_count", data=self._obs_count)

        # Clear buffers
        for key in self._buffer:
            self._buffer[key].clear()
        # Note: DO NOT clear _episode_lengths between flushes --
        # they accumulate across flushes and are only written on flush.
        # They are cleared after being written to HDF5 within the flush method.
        self._episode_lengths.clear()

    # ------------------------------------------------------------------
    # Static: data loading for training
    # ------------------------------------------------------------------

    @staticmethod
    def load_dataset(path: str | Path) -> dict[str, Any]:
        """Load all transition data from an HDF5 recording file.

        Returns a dict with keys: obs, next_obs, actions, rewards,
        terminated, truncated, episode_lengths, meta, and optional
        applied_actions, action_masks, rewards_per_agent, states.
        """
        with h5py.File(path, "r") as f:
            result: dict[str, Any] = {}
            for key in f:
                if key == "meta":
                    result["meta"] = {}
                    for ds_name in f[key]:
                        result["meta"][ds_name] = f[key][ds_name][()]
                elif key == "episode_lengths":
                    result[key] = f[key][:]
                else:
                    result[key] = f[key][:]
            return result

    @staticmethod
    def load_sequences(path: str | Path) -> list[dict[str, np.ndarray]]:
        """Load data split into per-episode sequences.

        Useful for JEPA training where the model processes contiguous
        sequences rather than shuffled individual transitions.
        """
        data = TrajectoryRecorder.load_dataset(path)
        lengths = data.get("episode_lengths", None)
        if lengths is None or len(lengths) == 0:
            return [data]

        sequences = []
        idx = 0
        array_keys = ["obs", "next_obs", "actions", "rewards",
                      "terminated", "truncated",
                      "applied_actions", "action_masks", "rewards_per_agent"]
        for length in lengths:
            seq = {}
            for key in array_keys:
                if key in data:
                    seq[key] = data[key][idx:idx + length]
            idx += length
            sequences.append(seq)
        return sequences

    @staticmethod
    def load_stats(path: str | Path) -> dict[str, np.ndarray]:
        """Load obs normalization stats from a recording file.

        Returns dict with 'mean', 'std', 'count' keys.
        Useful for offline training to normalize the dataset once.
        """
        with h5py.File(path, "r") as f:
            meta = f.get("meta", {})
            if "obs_mean" not in meta:
                raise KeyError(
                    f"No normalization stats found in {path}. "
                    f"Stats are computed on recorder.close()."
                )
            return {
                "mean": meta["obs_mean"][:],
                "std": meta["obs_std"][:],
                "count": int(meta["obs_count"][()]),
            }
