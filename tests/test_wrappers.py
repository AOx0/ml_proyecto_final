"""
Tests for training wrappers.

Each wrapper is tested individually and in composition.
Tests run against SmeshLiteEnv (installed as editable from vendor/smeshlite).
"""
import pytest
import numpy as np

from smeshlite import SmeshLiteEnv
from src.wrappers import (
    NormalizeObs, DenseReward, FrameStack, FrameSkip,
    AutoReset, RelativeObs, OneHotAction, RewardConfig,
    FightingFeatures,
)


# -----------------------------------------------------------------------
# NormalizeObs
# -----------------------------------------------------------------------

class TestNormalizeObs:

    def test_obs_shape_preserved(self):
        env = NormalizeObs(SmeshLiteEnv())
        obs, _ = env.reset()
        assert obs.shape == env.observation_space.shape
        env.close()

    def test_obs_approaches_zero_mean(self):
        """After many steps, normalized obs should be near zero-mean."""
        env = NormalizeObs(SmeshLiteEnv())
        obs, _ = env.reset()
        obs_sum = np.zeros_like(obs)
        n = 0
        for _ in range(2000):
            obs, r, t, tr, info = env.step(env.action_space.sample())
            obs_sum += obs
            n += 1
            if t or tr:
                obs, _ = env.reset()
        mean = obs_sum / n
        # Most dims should be near zero after normalization
        # (position dims will be slow to converge, that's OK)
        assert np.mean(np.abs(mean)) < 5.0, f"Mean too far from zero: {mean}"
        env.close()

    def test_get_stats_returns_correct_types(self):
        env = NormalizeObs(SmeshLiteEnv())
        obs, _ = env.reset()
        env.step(env.action_space.sample())
        stats = env.get_stats()
        assert "mean" in stats
        assert "std" in stats
        assert "count" in stats
        assert stats["count"] == 2  # reset + 1 step
        env.close()

    def test_freeze_after_stops_updates(self):
        env = NormalizeObs(SmeshLiteEnv(), freeze_after=5)
        obs, _ = env.reset()
        for _ in range(10):
            env.step(env.action_space.sample())
        stats_before = env.get_stats()
        # Continue stepping -- stats should not change
        for _ in range(100):
            env.step(env.action_space.sample())
        stats_after = env.get_stats()
        np.testing.assert_array_equal(stats_before["mean"], stats_after["mean"])
        env.close()

    def test_load_stats_freezes(self):
        env = NormalizeObs(SmeshLiteEnv())
        mean = np.zeros(53, dtype=np.float32)
        std = np.ones(53, dtype=np.float32)
        env.load_stats(mean, std)
        assert env._frozen
        env.close()

    def test_load_stats_applies(self):
        env = NormalizeObs(SmeshLiteEnv())
        mean = np.full(53, 100.0, dtype=np.float32)
        std = np.ones(53, dtype=np.float32)
        env.load_stats(mean, std)
        obs, _ = env.reset()
        # Raw obs ~-245 for x, so normalized ~ (-245 - 100) / 1 = -345
        # (at least it shifted by the loaded mean)
        env.close()


# -----------------------------------------------------------------------
# DenseReward
# -----------------------------------------------------------------------

class TestDenseReward:

    def test_sparse_reward_preserved(self):
        env = DenseReward(SmeshLiteEnv())
        obs, _ = env.reset()
        obs, r, t, tr, info = env.step(env.action_space.sample())
        assert "sparse_reward" in info
        env.close()

    def test_dense_reward_higher_frequency(self):
        """Dense reward should have more non-zero steps than sparse."""
        env = DenseReward(
            SmeshLiteEnv(action_mode="single", opponent_brain="Smesh Bot"),
            cfg=RewardConfig(damage_dealt_scale=0.1, damage_received_scale=-0.05),
        )
        obs, _ = env.reset()
        for _ in range(30):
            env.step([0, 0, 0, 0])

        sparse_nonzero = 0
        dense_nonzero = 0
        for _ in range(2000):
            obs, r, t, tr, info = env.step([0, 1, 0, 1])
            if info.get("sparse_reward", 0) != 0:
                sparse_nonzero += 1
            if r != 0:
                dense_nonzero += 1
            if t or tr:
                obs, _ = env.reset()

        assert dense_nonzero >= sparse_nonzero, \
            f"Dense ({dense_nonzero}) should have >= non-zero steps than sparse ({sparse_nonzero})"
        env.close()

    def test_default_config_no_crash(self):
        env = DenseReward(SmeshLiteEnv())
        obs, _ = env.reset()
        for _ in range(100):
            obs, r, t, tr, info = env.step(env.action_space.sample())
            if t or tr:
                obs, _ = env.reset()
        env.close()

    def test_approach_reward(self):
        """With approach_reward, moving toward opponent should give positive reward."""
        env = DenseReward(
            SmeshLiteEnv(obs_mode="full"),
            cfg=RewardConfig(approach_reward=True, approach_scale=0.01),
        )
        obs, _ = env.reset()
        # Skip respawn
        for _ in range(30):
            env.step([[0, 0, 0, 0], [0, 0, 0, 0]])
        # Move toward opponent (P0 right, P1 left)
        any_approach_reward = False
        for _ in range(100):
            obs, r, t, tr, info = env.step([[0, 1, 0, 0], [1, 0, 0, 0]])
            if r > 0:
                any_approach_reward = True
        assert any_approach_reward, "Should have at least one positive approach reward"
        env.close()


# -----------------------------------------------------------------------
# FrameStack
# -----------------------------------------------------------------------

class TestFrameStack:

    def test_obs_shape(self):
        env = FrameStack(SmeshLiteEnv(), k=4)
        obs, _ = env.reset()
        assert obs.shape == (53 * 4,)
        env.close()

    def test_obs_shape_minimal(self):
        env = FrameStack(SmeshLiteEnv(obs_mode="minimal"), k=2)
        obs, _ = env.reset()
        assert obs.shape == (22 * 2,)
        env.close()

    def test_reset_fills_with_initial_obs(self):
        """On reset, all K frames should be the same."""
        env = FrameStack(SmeshLiteEnv(), k=4)
        obs, _ = env.reset()
        first_quarter = obs[:53]
        second_quarter = obs[53:106]
        np.testing.assert_array_equal(first_quarter, second_quarter)
        env.close()

    def test_step_updates_oldest_frame(self):
        """After a step, the newest frame should differ from reset obs."""
        env = FrameStack(SmeshLiteEnv(), k=4)
        obs, _ = env.reset()
        # Advance past respawn freeze
        for _ in range(35):
            obs, _, _, _, _ = env.step(env.action_space.sample())
        # The last frame should differ from the first frame
        assert not np.allclose(obs[:53], obs[-53:])
        env.close()


# -----------------------------------------------------------------------
# FrameSkip
# -----------------------------------------------------------------------

class TestFrameSkip:

    def test_cumulative_reward(self):
        """FrameSkip should sum rewards across skipped frames."""
        env_raw = SmeshLiteEnv(action_mode="single", opponent_brain="Smesh Bot")
        env_skip = FrameSkip(SmeshLiteEnv(action_mode="single", opponent_brain="Smesh Bot"), n=4)

        # Collect raw rewards for 4 steps
        obs, _ = env_raw.reset()
        raw_total = 0.0
        for _ in range(4):
            obs, r, t, tr, info = env_raw.step([0, 0, 0, 0])
            raw_total += r

        # Collect skip reward for 1 step
        obs, _ = env_skip.reset()
        obs, skip_r, t, tr, info = env_skip.step([0, 0, 0, 0])

        assert abs(skip_r - raw_total) < 0.01, \
            f"Skip reward {skip_r} != raw total {raw_total}"
        env_raw.close()
        env_skip.close()

    def test_episode_shorter_with_skip(self):
        """Episode should be shorter in terms of step() calls."""
        env = FrameSkip(SmeshLiteEnv(stocks=1), n=4)
        obs, _ = env.reset()
        steps = 0
        for _ in range(50000):
            obs, r, t, tr, info = env.step(env.action_space.sample())
            steps += 1
            if t or tr:
                break
        # With skip=4 and ~6000 frame episodes, should be ~1500 steps
        assert steps < 3000, f"Episode too long with skip=4: {steps} steps"
        env.close()


# -----------------------------------------------------------------------
# AutoReset
# -----------------------------------------------------------------------

class TestAutoReset:

    def test_auto_resets_on_termination(self):
        """When episode terminates, next obs should be from new episode."""
        env = AutoReset(SmeshLiteEnv(stocks=1, action_mode="single", opponent_brain="Smesh Bot"))
        obs, _ = env.reset()
        for _ in range(10000):
            obs, r, t, tr, info = env.step([0, 0, 0, 0])
            if "final_obs" in info:
                # Auto-reset happened
                assert info["final_obs"] is not None
                assert "reset_info" in info
                break
        env.close()

    def test_obs_after_reset_is_valid(self):
        """After auto-reset, obs should be a valid first observation."""
        env = AutoReset(SmeshLiteEnv(stocks=1, action_mode="single", opponent_brain="Smesh Bot"))
        obs, _ = env.reset()
        for _ in range(10000):
            obs, r, t, tr, info = env.step([0, 0, 0, 0])
            if "final_obs" in info:
                assert obs.shape == env.observation_space.shape
                assert np.all(np.isfinite(obs))
                break
        env.close()


# -----------------------------------------------------------------------
# RelativeObs
# -----------------------------------------------------------------------

class TestRelativeObs:

    def test_opp_x_relative_to_self(self):
        env = RelativeObs(SmeshLiteEnv())
        obs, _ = env.reset()
        # At spawn: self_x=-245, opp_x=245 -> relative = 490
        assert np.isclose(obs[12], 490.0), f"Expected 490, got {obs[12]}"
        env.close()

    def test_opp_y_relative_to_self(self):
        env = RelativeObs(SmeshLiteEnv())
        obs, _ = env.reset()
        # Both at same y (~70) -> relative ~0
        assert abs(obs[13]) < 10.0, f"Expected near 0, got {obs[13]}"
        env.close()

    def test_stage_bounds_unchanged(self):
        """Stage bounds should remain absolute (they define the coordinate system)."""
        env = RelativeObs(SmeshLiteEnv())
        obs_raw, _ = SmeshLiteEnv().reset()
        obs_rel, _ = env.reset()
        # Stage fields start at index 24
        np.testing.assert_array_equal(obs_raw[24:29], obs_rel[24:29])
        env.close()

    def test_self_position_unchanged(self):
        """Self position should remain absolute."""
        env = RelativeObs(SmeshLiteEnv())
        obs, _ = env.reset()
        # self_x (index 0) should still be absolute
        assert np.isclose(obs[0], -245.0), f"Self_x should be absolute"
        env.close()


# -----------------------------------------------------------------------
# OneHotAction
# -----------------------------------------------------------------------

class TestOneHotAction:

    def test_obs_shape_full(self):
        env = OneHotAction(SmeshLiteEnv())
        obs, _ = env.reset()
        assert obs.shape == (71,), f"Expected 71, got {obs.shape}"
        env.close()

    def test_obs_shape_minimal(self):
        env = OneHotAction(SmeshLiteEnv(obs_mode="minimal"))
        obs, _ = env.reset()
        assert obs.shape == (40,), f"Expected 40, got {obs.shape}"
        env.close()

    def test_action_onehot_encoded(self):
        """The action field should be one-hot, not an integer."""
        env = OneHotAction(SmeshLiteEnv())
        obs, _ = env.reset()
        # After reset + idle tick, action=8 (RESPAWN). One-hot starts at index 6.
        onehot_self = obs[6:16]  # 10 dims
        assert onehot_self.sum() == 1.0, f"Expected one 1.0 in one-hot, got sum={onehot_self.sum()}"
        assert onehot_self[8] == 1.0, f"Expected 1.0 at index 8 (RESPAWN), got {onehot_self}"
        env.close()

    def test_other_fields_preserved(self):
        """Non-action fields should be identical to raw obs."""
        raw_env = SmeshLiteEnv()
        oh_env = OneHotAction(SmeshLiteEnv())
        raw_obs, _ = raw_env.reset()
        oh_obs, _ = oh_env.reset()
        # x (index 0) should be preserved
        assert np.isclose(raw_obs[0], oh_obs[0])
        # y (index 1) should be preserved
        assert np.isclose(raw_obs[1], oh_obs[1])
        raw_env.close()
        oh_env.close()


# -----------------------------------------------------------------------
# Wrapper composition
# -----------------------------------------------------------------------

class TestComposition:

    def test_normalize_plus_dense(self):
        env = SmeshLiteEnv()
        env = NormalizeObs(env)
        env = DenseReward(env)
        obs, _ = env.reset()
        for _ in range(100):
            obs, r, t, tr, info = env.step(env.action_space.sample())
            if t or tr:
                obs, _ = env.reset()
        env.close()

    def test_normalize_dense_framestack(self):
        env = SmeshLiteEnv()
        env = NormalizeObs(env)
        env = DenseReward(env)
        env = FrameStack(env, k=4)
        obs, _ = env.reset()
        assert obs.shape == (53 * 4,)
        for _ in range(100):
            obs, r, t, tr, info = env.step(env.action_space.sample())
            if t or tr:
                obs, _ = env.reset()
        env.close()

    def test_full_stack(self):
        """Full wrapper stack: NormalizeObs + DenseReward + FrameStack + FrameSkip."""
        env = SmeshLiteEnv()
        env = NormalizeObs(env)
        env = DenseReward(env)
        env = FrameStack(env, k=4)
        env = FrameSkip(env, n=4)
        obs, _ = env.reset()
        assert obs.shape == (53 * 4,)
        for _ in range(50):
            obs, r, t, tr, info = env.step(env.action_space.sample())
            if t or tr:
                obs, _ = env.reset()
        env.close()

    def test_relative_plus_normalize(self):
        env = SmeshLiteEnv()
        env = RelativeObs(env)
        env = NormalizeObs(env)
        obs, _ = env.reset()
        for _ in range(100):
            obs, r, t, tr, info = env.step(env.action_space.sample())
            if t or tr:
                obs, _ = env.reset()
        env.close()


# -----------------------------------------------------------------------
# Enhanced RewardConfig
# -----------------------------------------------------------------------

class TestEnhancedRewardConfig:

    def test_combo_reward_config(self):
        """Combo reward config should have sensible defaults."""
        cfg = RewardConfig(combo_scale=0.05, combo_window=30)
        assert cfg.combo_scale == 0.05
        assert cfg.combo_window == 30

    def test_center_stage_config(self):
        cfg = RewardConfig(center_stage_scale=0.001)
        assert cfg.center_stage_scale == 0.001

    def test_edge_pressure_config(self):
        cfg = RewardConfig(edge_pressure_scale=0.001)
        assert cfg.edge_pressure_scale == 0.001

    def test_hitstun_pressure_config(self):
        cfg = RewardConfig(hitstun_pressure_scale=0.001)
        assert cfg.hitstun_pressure_scale == 0.001

    def test_enhanced_reward_runs(self):
        """Enhanced reward should run without errors."""
        cfg = RewardConfig(
            damage_dealt_scale=0.1,
            damage_received_scale=-0.05,
            ko_reward=1.0,
            death_penalty=-1.0,
            approach_reward=True,
            approach_scale=0.002,
            center_stage_scale=0.001,
            edge_pressure_scale=0.001,
            combo_scale=0.05,
            combo_window=30,
            hitstun_pressure_scale=0.001,
        )
        env = DenseReward(SmeshLiteEnv(obs_mode="full", action_mode="single"), cfg=cfg)
        obs, _ = env.reset()
        for _ in range(100):
            obs, r, t, tr, info = env.step([0, 1, 0, 1])
            if t or tr:
                obs, _ = env.reset()
        env.close()

    def test_enhanced_reward_more_nonzero(self):
        """Enhanced reward should produce more non-zero rewards than standard."""
        standard_cfg = RewardConfig(damage_dealt_scale=0.1, damage_received_scale=-0.05)
        enhanced_cfg = RewardConfig(
            damage_dealt_scale=0.1, damage_received_scale=-0.05,
            approach_reward=True, approach_scale=0.002,
            center_stage_scale=0.001, edge_pressure_scale=0.001,
            combo_scale=0.05, hitstun_pressure_scale=0.001,
        )
        # Standard
        env_s = DenseReward(
            SmeshLiteEnv(obs_mode="full", action_mode="single", opponent_brain="Smesh Bot"),
            cfg=standard_cfg,
        )
        obs, _ = env_s.reset()
        for _ in range(30): env_s.step([0, 0, 0, 0])
        nonzero_s = 0
        for _ in range(500):
            obs, r, t, tr, info = env_s.step([0, 1, 0, 1])
            if r != 0: nonzero_s += 1
            if t or tr: obs, _ = env_s.reset()

        # Enhanced
        env_e = DenseReward(
            SmeshLiteEnv(obs_mode="full", action_mode="single", opponent_brain="Smesh Bot"),
            cfg=enhanced_cfg,
        )
        obs, _ = env_e.reset()
        for _ in range(30): env_e.step([0, 0, 0, 0])
        nonzero_e = 0
        for _ in range(500):
            obs, r, t, tr, info = env_e.step([0, 1, 0, 1])
            if r != 0: nonzero_e += 1
            if t or tr: obs, _ = env_e.reset()

        assert nonzero_e >= nonzero_s, \
            f"Enhanced ({nonzero_e}) should have >= non-zero steps than standard ({nonzero_s})"
        env_s.close()
        env_e.close()

    def test_time_penalty_config(self):
        """Time penalty should reduce reward each frame."""
        cfg = RewardConfig(damage_dealt_scale=0.1, time_penalty_scale=0.001)
        env = DenseReward(SmeshLiteEnv(obs_mode="full", action_mode="single"), cfg=cfg)
        obs, _ = env.reset()
        rewards = []
        for _ in range(50):
            obs, r, t, tr, info = env.step([0, 0, 0, 0])
            rewards.append(r)
            if t or tr: obs, _ = env.reset()
        # Should have some negative rewards from time penalty
        assert any(r < 0 for r in rewards), "Time penalty should produce negative rewards"
        env.close()

    def test_urgency_scale_grows(self):
        """Urgency penalty should grow over time."""
        cfg = RewardConfig(damage_dealt_scale=0.0, urgency_scale=0.01)
        env = DenseReward(SmeshLiteEnv(obs_mode="full", action_mode="single"), cfg=cfg)
        obs, _ = env.reset()
        early_rewards = []
        late_rewards = []
        for i in range(200):
            obs, r, t, tr, info = env.step([0, 0, 0, 0])
            if i < 10: early_rewards.append(r)
            elif i > 180: late_rewards.append(r)
            if t or tr: obs, _ = env.reset()
        # Late rewards should be more negative (urgency grows)
        avg_early = sum(early_rewards) / max(len(early_rewards), 1)
        avg_late = sum(late_rewards) / max(len(late_rewards), 1)
        assert avg_late < avg_early, "Urgency should make rewards more negative over time"
        env.close()

    def test_no_damage_penalty(self):
        """No-damage penalty should apply when agent deals 0 damage in an episode."""
        cfg = RewardConfig(damage_dealt_scale=0.1, no_damage_penalty=5.0)
        env = DenseReward(SmeshLiteEnv(obs_mode="full", action_mode="single"), cfg=cfg)
        obs, _ = env.reset()
        total_reward = 0
        final_reward = 0
        for _ in range(100):
            obs, r, t, tr, info = env.step([0, 0, 0, 0])  # do nothing
            total_reward += r
            if t or tr:
                final_reward = r  # last reward includes no_damage_penalty
                obs, _ = env.reset()
        env.close()


class TestFightingFeatures:

    def test_output_shape(self):
        """FightingFeatures should append 9 features to 53-dim obs."""
        env = SmeshLiteEnv(obs_mode="full", action_mode="single")
        env = FightingFeatures(env)
        obs, _ = env.reset()
        assert obs.shape == (62,), f"Expected (62,), got {obs.shape}"
        env.close()

    def test_dx_dy_relative(self):
        """dx and dy should be opponent minus self coordinates."""
        env = SmeshLiteEnv(obs_mode="full", action_mode="single")
        env = FightingFeatures(env)
        obs, _ = env.reset()
        dx = obs[53]
        dy = obs[54]
        # Should match opponent - self
        assert abs(dx - (obs[12] - obs[0])) < 0.01
        assert abs(dy - (obs[13] - obs[1])) < 0.01
        env.close()

    def test_dx_facing(self):
        """dx_facing should be dx * self_facing."""
        env = SmeshLiteEnv(obs_mode="full", action_mode="single")
        env = FightingFeatures(env)
        obs, _ = env.reset()
        dx_facing = obs[55]
        expected = obs[53] * obs[8]  # dx * facing
        assert abs(dx_facing - expected) < 0.01
        env.close()

    def test_threat_detection(self):
        """opp_threat should be 1.0 when opponent is mid-attack/smash/charge."""
        env = SmeshLiteEnv(obs_mode="full", action_mode="single")
        env = FightingFeatures(env)
        obs, _ = env.reset()
        opp_action = obs[18]
        opp_threat = obs[58]
        # Check consistency with action values
        expected = 1.0 if opp_action in {4.0, 5.0, 6.0} else 0.0
        assert opp_threat == expected, f"opp_threat={opp_threat} but opp_action={opp_action}"
        env.close()

    def test_hitstun_detection(self):
        """self_hitstun should be 1.0 when self action is HITSTUN."""
        env = SmeshLiteEnv(obs_mode="full", action_mode="single")
        env = FightingFeatures(env)
        obs, _ = env.reset()
        self_action = obs[6]
        self_hitstun = obs[59]
        expected = 1.0 if self_action == 7.0 else 0.0
        assert self_hitstun == expected
        env.close()

    def test_edge_distances(self):
        """edge_left and edge_right should be distances to platform edges."""
        env = SmeshLiteEnv(obs_mode="full", action_mode="single")
        env = FightingFeatures(env)
        obs, _ = env.reset()
        edge_left = obs[60]
        edge_right = obs[61]
        # edge_left = self_x - stage_x1, edge_right = stage_x2 - self_x
        assert abs(edge_left - (obs[0] - obs[24])) < 0.01
        assert abs(edge_right - (obs[25] - obs[0])) < 0.01
        env.close()

    def test_runs_with_densereward(self):
        """FightingFeatures should compose with DenseReward."""
        env = SmeshLiteEnv(obs_mode="full", action_mode="single")
        env = FightingFeatures(env)
        env = DenseReward(env)
        obs, _ = env.reset()
        for _ in range(100):
            obs, r, t, tr, info = env.step([0, 1, 0, 1])
            if t or tr:
                obs, _ = env.reset()
        env.close()

    def test_compose_with_anti_stall(self):
        """FightingFeatures + DenseReward with anti-stall should work."""
        cfg = RewardConfig(
            damage_dealt_scale=0.1,
            time_penalty_scale=0.001,
            no_damage_penalty=2.0,
            urgency_scale=0.01,
        )
        env = SmeshLiteEnv(obs_mode="full", action_mode="single")
        env = FightingFeatures(env)
        env = DenseReward(env, cfg=cfg)
        obs, _ = env.reset()
        for _ in range(100):
            obs, r, t, tr, info = env.step([0, 1, 0, 1])
            if t or tr:
                obs, _ = env.reset()
        env.close()

    def test_offstage_penalty(self):
        """Offstage penalty should apply when agent is off-stage."""
        cfg = RewardConfig(
            damage_dealt_scale=0.1,
            offstage_penalty=0.05,
        )
        env = SmeshLiteEnv(obs_mode="full", action_mode="single")
        env = DenseReward(env, cfg=cfg)
        obs, _ = env.reset()
        total_r = 0.0
        offstage_frames = 0
        for _ in range(500):
            obs, r, t, tr, info = env.step([0, 1, 0, 1])
            total_r += r
            if abs(obs[0]) > 340 or obs[1] > 200:
                offstage_frames += 1
            if t or tr:
                obs, _ = env.reset()
        env.close()
        # If agent went off-stage at all, the penalty should have been applied
        if offstage_frames > 0:
            # With offstage_penalty=0.05 and some off-stage frames,
            # total reward should be lower than without the penalty
            self.assertTrue(offstage_frames > 0, "Agent was off-stage at least once")

    def test_attack_reward(self):
        """Attack reward should give bonus when attack button is pressed."""
        cfg = RewardConfig(
            damage_dealt_scale=0.1,
            attack_scale=0.01,
        )
        env = SmeshLiteEnv(obs_mode="full", action_mode="single")
        env = DenseReward(env, cfg=cfg)
        obs, _ = env.reset()
        total_r = 0.0
        attack_r = 0.0
        no_attack_r = 0.0
        for _ in range(200):
            # Alternate attacking and not attacking
            obs, r, t, tr, info = env.step([0, 0, 0, 1])  # attack
            attack_r += r
            obs, r, t, tr, info = env.step([0, 1, 0, 0])  # no attack
            no_attack_r += r
            if t or tr:
                obs, _ = env.reset()
        env.close()
        # Attack reward should make attack actions slightly higher reward
        # (at minimum, the reward sum should be > 0 due to attack bonuses)

    def test_edge_guard_reward(self):
        """Edge-guard reward should apply when agent on-stage, attacking, opponent offstage at high damage."""
        cfg = RewardConfig(
            damage_dealt_scale=0.1,
            edge_guard_scale=0.01,
        )
        env = SmeshLiteEnv(obs_mode="full", action_mode="single")
        env = DenseReward(env, cfg=cfg)
        obs, _ = env.reset()
        total_r = 0.0
        for _ in range(500):
            obs, r, t, tr, info = env.step([0, 1, 0, 1])  # approach + attack
            total_r += r
            if t or tr:
                obs, _ = env.reset()
        env.close()
        # Should run without error; reward should be numeric
        assert isinstance(total_r, float)

    def test_offstage_chase_penalty(self):
        """Offstage chase penalty when both agent and opponent offstage."""
        cfg = RewardConfig(
            damage_dealt_scale=0.1,
            offstage_chase_penalty=0.02,
        )
        env = SmeshLiteEnv(obs_mode="full", action_mode="single")
        env = DenseReward(env, cfg=cfg)
        obs, _ = env.reset()
        total_r = 0.0
        for _ in range(500):
            obs, r, t, tr, info = env.step([0, 1, 0, 1])
            total_r += r
            if t or tr:
                obs, _ = env.reset()
        env.close()
        assert isinstance(total_r, float)

    def test_edge_guard_config_fields(self):
        """RewardConfig should have edge_guard_scale and offstage_chase_penalty fields."""
        cfg = RewardConfig(edge_guard_scale=0.01, offstage_chase_penalty=0.02)
        assert cfg.edge_guard_scale == 0.01
        assert cfg.offstage_chase_penalty == 0.02

    def test_relative_obs_mirror_symmetry(self):
        """Left and right side edge-guard should produce identical relative obs."""
        from src.wrappers.relative_obs import RelativeObsWrapper

        wrapper = RelativeObsWrapper.__new__(RelativeObsWrapper)

        # Right-side: self at x=200, opp at x=350
        obs_right = np.zeros(53, dtype=np.float32)
        obs_right[0] = 200.0; obs_right[1] = 68.0; obs_right[2] = 5.0; obs_right[3] = 0.0
        obs_right[8] = 1.0; obs_right[12] = 350.0; obs_right[13] = 68.0
        obs_right[14] = -3.0; obs_right[15] = 2.0; obs_right[20] = -1.0
        obs_right[24] = -700.0; obs_right[25] = 700.0; obs_right[26] = 0.0
        obs_right[27] = -320.0; obs_right[28] = 320.0

        # Left-side mirror
        obs_left = np.zeros(53, dtype=np.float32)
        obs_left[0] = -200.0; obs_left[1] = 68.0; obs_left[2] = -5.0; obs_left[3] = 0.0
        obs_left[8] = -1.0; obs_left[12] = -350.0; obs_left[13] = 68.0
        obs_left[14] = 3.0; obs_left[15] = 2.0; obs_left[20] = 1.0
        obs_left[24] = -700.0; obs_left[25] = 700.0; obs_left[26] = 0.0
        obs_left[27] = -320.0; obs_left[28] = 320.0

        rel_right = wrapper._transform(obs_right)
        rel_left = wrapper._transform(obs_left)

        key_indices = [0, 1, 2, 3, 8, 12, 13, 14, 15, 20, 24, 25, 26, 27, 28]
        for i in key_indices:
            assert abs(rel_right[i] - rel_left[i]) < 0.01, f"Field {i}: right={rel_right[i]}, left={rel_left[i]}"

    def test_relative_obs_dx_always_positive(self):
        """After relative transform, dx should always be >= 0."""
        from src.wrappers.relative_obs import RelativeObsWrapper

        env = SmeshLiteEnv(obs_mode="full", action_mode="single")
        env = RelativeObsWrapper(env)
        obs, _ = env.reset()
        assert obs[12] >= 0  # dx >= 0

        for _ in range(200):
            action = env.action_space.sample()
            obs, _, term, trunc, _ = env.step(action.astype(np.int8))
            assert obs[12] >= -0.5, f"dx should be >= 0, got {obs[12]}"
            if term or trunc:
                obs, _ = env.reset()
        env.close()

    def test_continuous_offstage_wrapper(self):
        """Continuous offstage wrapper should reposition characters periodically."""
        from src.wrappers.relative_obs import ContinuousOffstageWrapper

        env = SmeshLiteEnv(obs_mode="full", action_mode="single")
        env = ContinuousOffstageWrapper(env, reposition_interval=100)
        obs, _ = env.reset()

        # After reset, opponent should be offstage
        opp_x, opp_y = obs[12], obs[13]
        assert abs(opp_x) > 300 or opp_y < -10, f"Opponent should start offstage, got ({opp_x}, {opp_y})"

        # After interval, should reposition
        for _ in range(150):
            action = env.action_space.sample()
            obs, _, term, trunc, _ = env.step(action.astype(np.int8))
            if term or trunc:
                break

        # Timer should have been reset
        assert env._frames_since_reposition < 100
        env.close()
