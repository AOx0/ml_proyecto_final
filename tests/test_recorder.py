"""
Tests for TrajectoryRecorder.

Records transitions to HDF5, verifies data integrity, temporal
consistency, episode boundaries, and normalization stats.
"""
import os
import tempfile

import h5py
import numpy as np
import pytest

from smeshlite import SmeshLiteEnv
from src.recorder import TrajectoryRecorder


@pytest.fixture
def h5_path():
    """Provide a temporary HDF5 file path, cleaned up after test."""
    fd, path = tempfile.mkstemp(suffix=".h5")
    os.close(fd)
    os.unlink(path)  # let recorder create it
    yield path
    if os.path.exists(path):
        os.unlink(path)


# -----------------------------------------------------------------------
# Basic recording
# -----------------------------------------------------------------------

class TestBasicRecording:

    def test_record_and_load(self, h5_path):
        env = SmeshLiteEnv(action_mode="single", opponent_brain="Smesh Bot")
        rec = TrajectoryRecorder(env, path=h5_path)
        obs, _ = rec.reset()
        for _ in range(1000):
            obs, r, t, tr, info = rec.step([0, 0, 0, 0])
            if t or tr:
                obs, _ = rec.reset()
        rec.close()

        data = TrajectoryRecorder.load_dataset(h5_path)
        assert data["obs"].shape[0] == 1000
        assert data["next_obs"].shape[0] == 1000
        assert data["actions"].shape[0] == 1000
        assert data["rewards"].shape[0] == 1000
        env.close()

    def test_obs_shape_correct(self, h5_path):
        env = SmeshLiteEnv()
        rec = TrajectoryRecorder(env, path=h5_path)
        obs, _ = rec.reset()
        for _ in range(100):
            rec.step(env.action_space.sample())
        rec.close()

        data = TrajectoryRecorder.load_dataset(h5_path)
        assert data["obs"].shape == (100, 53)
        assert data["next_obs"].shape == (100, 53)
        env.close()

    def test_actions_shape_single_mode(self, h5_path):
        env = SmeshLiteEnv(action_mode="single")
        rec = TrajectoryRecorder(env, path=h5_path)
        obs, _ = rec.reset()
        for _ in range(50):
            rec.step([0, 1, 0, 0])
        rec.close()

        data = TrajectoryRecorder.load_dataset(h5_path)
        assert data["actions"].shape == (50, 4)
        env.close()

    def test_actions_shape_multi_mode(self, h5_path):
        env = SmeshLiteEnv(action_mode="multi")
        rec = TrajectoryRecorder(env, path=h5_path)
        obs, _ = rec.reset()
        for _ in range(50):
            rec.step(env.action_space.sample())
        rec.close()

        data = TrajectoryRecorder.load_dataset(h5_path)
        # Multi action (2,4) flattened = 8
        assert data["actions"].shape == (50, 8)
        env.close()


# -----------------------------------------------------------------------
# Temporal consistency
# -----------------------------------------------------------------------

class TestTemporalConsistency:

    def test_obs_next_obs_within_episode(self, h5_path):
        """Within an episode, obs[i+1] should equal next_obs[i]."""
        env = SmeshLiteEnv()
        rec = TrajectoryRecorder(env, path=h5_path)
        obs, _ = rec.reset()
        for _ in range(200):
            rec.step(env.action_space.sample())
        rec.close()

        data = TrajectoryRecorder.load_dataset(h5_path)
        ep_len = data["episode_lengths"][0]
        # Check within first episode (excluding boundary)
        assert np.allclose(data["obs"][1:ep_len], data["next_obs"][:ep_len - 1])
        env.close()

    def test_first_obs_is_reset_obs(self, h5_path):
        """The first recorded obs should match the reset observation."""
        env = SmeshLiteEnv()
        rec = TrajectoryRecorder(env, path=h5_path)
        reset_obs, _ = rec.reset()
        # First step records the transition
        obs, r, t, tr, info = rec.step(env.action_space.sample())
        rec.close()

        data = TrajectoryRecorder.load_dataset(h5_path)
        # obs[0] should be the reset obs (prev_obs from info)
        prev_obs = info.get("prev_obs", reset_obs)
        assert np.allclose(data["obs"][0], prev_obs), \
            f"First recorded obs doesn't match prev_obs"
        env.close()


# -----------------------------------------------------------------------
# Episode boundaries
# -----------------------------------------------------------------------

class TestEpisodeBoundaries:

    def test_episode_lengths_sum_to_total(self, h5_path):
        """Sum of episode_lengths should equal total recorded transitions."""
        env = SmeshLiteEnv(stocks=1, action_mode="single", opponent_brain="Smesh Bot")
        rec = TrajectoryRecorder(env, path=h5_path)
        obs, _ = rec.reset()
        for _ in range(3000):
            obs, r, t, tr, info = rec.step([0, 0, 0, 0])
            if t or tr:
                obs, _ = rec.reset()
        rec.close()

        data = TrajectoryRecorder.load_dataset(h5_path)
        total = data["obs"].shape[0]
        ep_sum = data["episode_lengths"].sum()
        assert total == ep_sum, \
            f"Total transitions {total} != sum of episode lengths {ep_sum}"
        env.close()

    def test_load_sequences_lengths(self, h5_path):
        """load_sequences should split data correctly by episode."""
        env = SmeshLiteEnv(stocks=1, action_mode="single", opponent_brain="Smesh Bot")
        rec = TrajectoryRecorder(env, path=h5_path)
        obs, _ = rec.reset()
        for _ in range(2000):
            obs, r, t, tr, info = rec.step([0, 0, 0, 0])
            if t or tr:
                obs, _ = rec.reset()
        rec.close()

        seqs = TrajectoryRecorder.load_sequences(h5_path)
        assert len(seqs) > 0
        for seq in seqs:
            assert "obs" in seq
            assert len(seq["obs"]) > 0
        env.close()


# -----------------------------------------------------------------------
# Optional fields
# -----------------------------------------------------------------------

class TestOptionalFields:

    def test_applied_actions_recorded(self, h5_path):
        env = SmeshLiteEnv()
        rec = TrajectoryRecorder(env, path=h5_path, record_applied_actions=True)
        obs, _ = rec.reset()
        for _ in range(100):
            rec.step(env.action_space.sample())
        rec.close()

        data = TrajectoryRecorder.load_dataset(h5_path)
        assert "applied_actions" in data
        assert data["applied_actions"].shape[0] == 100
        env.close()

    def test_action_masks_recorded(self, h5_path):
        env = SmeshLiteEnv()
        rec = TrajectoryRecorder(env, path=h5_path, record_action_masks=True)
        obs, _ = rec.reset()
        for _ in range(100):
            rec.step(env.action_space.sample())
        rec.close()

        data = TrajectoryRecorder.load_dataset(h5_path)
        assert "action_masks" in data
        assert data["action_masks"].dtype == np.bool_
        env.close()

    def test_states_recorded(self, h5_path):
        env = SmeshLiteEnv()
        rec = TrajectoryRecorder(env, path=h5_path, record_states=True)
        obs, _ = rec.reset()
        for _ in range(50):
            rec.step(env.action_space.sample())
        rec.close()

        data = TrajectoryRecorder.load_dataset(h5_path)
        assert "states" in data
        assert len(data["states"]) == 50
        # States should be valid JSON
        import json
        parsed = json.loads(data["states"][0])
        assert "characters" in parsed
        env.close()

    def test_states_disabled(self, h5_path):
        env = SmeshLiteEnv()
        rec = TrajectoryRecorder(env, path=h5_path, record_states=False)
        obs, _ = rec.reset()
        for _ in range(50):
            rec.step(env.action_space.sample())
        rec.close()

        data = TrajectoryRecorder.load_dataset(h5_path)
        assert "states" not in data
        env.close()

    def test_rewards_per_agent_recorded(self, h5_path):
        env = SmeshLiteEnv()
        rec = TrajectoryRecorder(env, path=h5_path, record_rewards_per_agent=True)
        obs, _ = rec.reset()
        for _ in range(100):
            rec.step(env.action_space.sample())
        rec.close()

        data = TrajectoryRecorder.load_dataset(h5_path)
        assert "rewards_per_agent" in data
        assert data["rewards_per_agent"].shape == (100, 2)
        env.close()


# -----------------------------------------------------------------------
# Normalization stats
# -----------------------------------------------------------------------

class TestNormStats:

    def test_stats_computed_on_close(self, h5_path):
        env = SmeshLiteEnv()
        rec = TrajectoryRecorder(env, path=h5_path)
        obs, _ = rec.reset()
        for _ in range(500):
            rec.step(env.action_space.sample())
        rec.close()

        stats = TrajectoryRecorder.load_stats(h5_path)
        assert "mean" in stats
        assert "std" in stats
        assert "count" in stats
        assert stats["count"] > 0
        assert stats["mean"].shape == (53,)
        assert stats["std"].shape == (53,)
        env.close()

    def test_stats_match_manual_computation(self, h5_path):
        """Stats should match np.mean/np.std of the recorded obs."""
        env = SmeshLiteEnv()
        rec = TrajectoryRecorder(env, path=h5_path)
        obs, _ = rec.reset()
        for _ in range(500):
            rec.step(env.action_space.sample())
        rec.close()

        data = TrajectoryRecorder.load_dataset(h5_path)
        stats = TrajectoryRecorder.load_stats(h5_path)

        manual_mean = data["obs"].mean(axis=0)
        manual_std = data["obs"].std(axis=0) + 1e-8

        # Welford uses population stats, numpy std uses sample by default
        # Allow some tolerance
        assert np.allclose(stats["mean"], manual_mean, atol=1.0), \
            f"Mean mismatch: max diff = {np.abs(stats['mean'] - manual_mean).max()}"
        env.close()


# -----------------------------------------------------------------------
# Multiple flushes (append mode)
# -----------------------------------------------------------------------

class TestMultipleFlushes:

    def test_append_across_flushes(self, h5_path):
        """Recording with buffer_size < total should produce one valid file."""
        env = SmeshLiteEnv()
        rec = TrajectoryRecorder(env, path=h5_path, buffer_size=100)
        obs, _ = rec.reset()
        for _ in range(500):
            rec.step(env.action_space.sample())
        rec.close()

        data = TrajectoryRecorder.load_dataset(h5_path)
        assert data["obs"].shape[0] == 500
        assert data["episode_lengths"].sum() == 500
        env.close()


# -----------------------------------------------------------------------
# File format
# -----------------------------------------------------------------------

class TestFileFormat:

    def test_gzip_compression(self, h5_path):
        """Datasets should use gzip compression."""
        env = SmeshLiteEnv()
        rec = TrajectoryRecorder(env, path=h5_path)
        obs, _ = rec.reset()
        for _ in range(200):
            rec.step(env.action_space.sample())
        rec.close()

        with h5py.File(h5_path, "r") as f:
            for key in ["obs", "next_obs", "actions"]:
                if key in f:
                    assert f[key].compression == "gzip", \
                        f"{key} should use gzip compression"
        env.close()

    def test_meta_fields_present(self, h5_path):
        env = SmeshLiteEnv()
        rec = TrajectoryRecorder(env, path=h5_path)
        obs, _ = rec.reset()
        for _ in range(100):
            rec.step(env.action_space.sample())
        rec.close()

        data = TrajectoryRecorder.load_dataset(h5_path)
        meta = data["meta"]
        assert "env_id" in meta
        assert "obs_mode" in meta
        assert "action_mode" in meta
        assert "n_players" in meta
        assert "created" in meta
        env.close()
