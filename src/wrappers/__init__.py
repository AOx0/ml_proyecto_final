"""
Training wrappers for SmeshLite -- composable Gymnasium transforms.

Each wrapper does one thing. They compose freely:

    env = SmeshLiteEnv()
    env = NormalizeObs(env)
    env = DenseReward(env, cfg=RewardConfig(damage_dealt_scale=0.1))
    env = FrameStack(env, k=4)
    env = FrameSkip(env, n=4)

No wrapper modifies the engine's internal state or breaks
state serialization. The engine provides raw data; these
wrappers transform it for learning.

SmeshLite-specific wrappers (DenseReward, RelativeObs, OneHotAction)
read from the info dict produced by SmeshLiteEnv.step().
Generic wrappers (NormalizeObs, FrameStack, FrameSkip, AutoReset)
work with any Gymnasium env.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import gymnasium as gym
from gymnasium import spaces
import numpy as np


# -----------------------------------------------------------------------
# 6.1 NormalizeObs
# -----------------------------------------------------------------------

# ctx:annotate NormalizeObs
class NormalizeObs(gym.ObservationWrapper):
    """Running mean/std normalization using Welford's online algorithm.

    Normalizes observations to approximately zero-mean, unit-variance.
    Stats can be frozen for evaluation or loaded from pre-computed values.

    Args:
        env: Gymnasium environment.
        eps: Small constant for numerical stability in division.
        freeze_after: If set, freeze running stats after this many steps.
    """

    def __init__(self, env: gym.Env, eps: float = 1e-8, freeze_after: int | None = None) -> None:
        super().__init__(env)
        self.eps = eps
        self.freeze_after = freeze_after
        self._count = 0
        obs_shape = env.observation_space.shape
        self._mean = np.zeros(obs_shape, dtype=np.float64)
        self._var = np.ones(obs_shape, dtype=np.float64)
        self._frozen = False

    def observation(self, obs: np.ndarray) -> np.ndarray:
        if not self._frozen:
            self._update(obs)
        std = np.sqrt(self._var) + self.eps
        return ((obs - self._mean) / std).astype(np.float32)

    def _update(self, obs: np.ndarray) -> None:
        """Welford's online algorithm for numerical stability."""
        self._count += 1
        delta = obs.astype(np.float64) - self._mean
        self._mean += delta / self._count
        delta2 = obs.astype(np.float64) - self._mean
        self._var += delta * delta2 / self._count
        if self.freeze_after is not None and self._count >= self.freeze_after:
            self._frozen = True

    def get_stats(self) -> dict[str, np.ndarray]:
        """Export current mean/std for offline use."""
        return {
            "mean": self._mean.astype(np.float32).copy(),
            "std": (np.sqrt(self._var) + self.eps).astype(np.float32).copy(),
            "count": self._count,
        }

    def load_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        """Load frozen stats (e.g., from a pre-computed dataset)."""
        self._mean = mean.astype(np.float64).copy()
        self._var = (std ** 2).astype(np.float64).copy()
        self._frozen = True


# -----------------------------------------------------------------------
# 6.2 DenseReward
# -----------------------------------------------------------------------

@dataclass
class RewardConfig:
    """Configuration for dense reward shaping.

    The engine provides raw damage/stock events in the info dict.
    This config controls how those events become reward signals.
    """
    damage_dealt_scale: float = 0.1       # reward per point of damage dealt
    damage_received_scale: float = -0.05  # penalty per point of damage received
    ko_reward: float = 1.0               # reward for KOing opponent
    death_penalty: float = -1.0           # penalty for dying
    approach_reward: bool = False         # reward for moving toward opponent
    approach_scale: float = 0.001        # scale for approach reward
    time_alive_scale: float = 0.0        # reward per step alive
    # --- Fighting-game-specific rewards ---
    center_stage_scale: float = 0.0       # reward for being near center
    edge_pressure_scale: float = 0.0     # reward for pushing opponent to edge
    combo_scale: float = 0.0             # reward for consecutive hits within N frames
    combo_window: int = 30               # max frames between hits to count as combo
    hitstun_pressure_scale: float = 0.0  # reward when opponent is in hitstun/blockstun
    # --- Anti-stall rewards ---
    time_penalty_scale: float = 0.0   # per-frame cost (penalizes stalling)
    no_damage_penalty: float = 0.0    # penalty if cumulative damage dealt == 0 at episode end
    urgency_scale: float = 0.0        # growing time penalty: urgency_scale * (frame / time_limit)
    proximity_scale: float = 0.0      # reward for being close to opponent (inversely proportional to distance)
    attack_scale: float = 0.0         # reward for pressing the attack button (encourages aggression)
    offstage_penalty: float = 0.0     # penalty per frame when agent is off-stage (|x|>340 or y>200)
    aerial_attack_scale: float = 0.0   # reward for attacking while in air (aerial pressure)
    edge_guard_scale: float = 0.0      # reward for being on-stage + attacking when opponent offstage at high damage
    offstage_chase_penalty: float = 0.0 # penalty when BOTH agent and opponent offstage (should recover, not chase)
    # --- Recovery-specific rewards ---
    recovery_success_reward: float = 0.0   # bonus for landing on stage after being off-stage
    offstage_urgency_scale: float = 0.0    # growing per-frame penalty while off-stage (teaches urgency)
    recovery_path_reward: float = 0.0      # reward for moving toward stage while off-stage
    landing_precision_reward: float = 0.0  # bonus for landing on platform (after being airborne)
    flight_control_reward: float = 0.0     # reward for maintaining altitude while airborne (controlled flight)


# ctx:annotate DenseReward
class DenseReward(gym.Wrapper):
    """Replace sparse reward with dense reward computed from info dict events.

    Uses info["damage"], info["stocks"], and optionally info["obs"]
    to compute shaped reward. The original sparse reward is preserved
    in info["sparse_reward"].

    This wrapper is SmeshLite-specific: it reads from the info dict
    fields that SmeshLiteEnv.step() produces.
    """

    def __init__(self, env: gym.Env, cfg: RewardConfig | None = None) -> None:
        super().__init__(env)
        self.cfg = cfg or RewardConfig()
        self._prev_damage: list[float] | None = None
        self._prev_stocks: list[int] | None = None
        self._prev_obs: np.ndarray | None = None

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        n = getattr(self.env, "n_players", 2)
        self._prev_damage = info.get("damage", [0.0] * n)
        self._prev_stocks = info.get("stocks", [3] * n)
        self._prev_obs = obs.copy()
        self._recent_hit_frames = 0  # for combo detection
        self._cumulative_damage_dealt = 0.0  # for no_damage_penalty
        self._episode_frames = 0  # for urgency
        self._was_offstage = False  # for recovery_success_reward
        self._offstage_frames = 0   # for offstage_urgency_scale
        return obs, info

    def step(self, action):
        obs, reward, term, trunc, info = super().step(action)
        # Preserve original reward
        info["sparse_reward"] = reward

        cur_damage = info.get("damage", self._prev_damage)
        cur_stocks = info.get("stocks", self._prev_stocks)
        n = len(cur_damage) if cur_damage is not None else 2

        # Compute dense reward from PLAYER 0's perspective only.
        # In single mode, the env already returns reward from P0's view;
        # in multi mode, we still shape from P0's view (use rewards_per_agent
        # for multi-agent).
        dense_r = 0.0
        if self._prev_damage is not None and cur_damage is not None:
            # Damage dealt by P0 to opponents
            for j in range(1, n):
                dmg_dealt = cur_damage[j] - self._prev_damage[j]
                dense_r += self.cfg.damage_dealt_scale * max(dmg_dealt, 0)
            # Damage received by P0
            dmg_received = cur_damage[0] - self._prev_damage[0]
            dense_r += self.cfg.damage_received_scale * max(dmg_received, 0)

        if self._prev_stocks is not None and cur_stocks is not None:
            # KO dealt by P0
            for j in range(1, n):
                stock_taken = self._prev_stocks[j] - cur_stocks[j]
                dense_r += self.cfg.ko_reward * max(stock_taken, 0)
            # Deaths of P0
            stock_lost = self._prev_stocks[0] - cur_stocks[0]
            dense_r += self.cfg.death_penalty * max(stock_lost, 0)

        if self.cfg.approach_reward and self._prev_obs is not None:
            # Full obs layout: self_x=0, opp_x=12
            if obs.shape[0] >= 13:
                prev_dist = abs(self._prev_obs[0] - self._prev_obs[12])
                cur_dist = abs(obs[0] - obs[12])
                dense_r += self.cfg.approach_scale * max(prev_dist - cur_dist, 0)

        # --- Fighting-game-specific reward terms ---
        if self._prev_obs is not None and obs.shape[0] >= 13:
            # Center stage reward: being near center is advantageous
            if self.cfg.center_stage_scale != 0.0:
                # Stage center is typically at x=0 (obs[0] = self_x)
                # Reward inversely proportional to distance from center
                center_dist = abs(obs[0])  # self x distance from center
                prev_center_dist = abs(self._prev_obs[0])
                # Reward for moving toward center
                dense_r += self.cfg.center_stage_scale * max(prev_center_dist - center_dist, 0)

            # Edge pressure: push opponent toward stage edge
            if self.cfg.edge_pressure_scale != 0.0:
                # Opponent distance from center (obs[12] = opp_x)
                opp_edge_dist = abs(obs[12])  # smaller = closer to center = safer
                prev_opp_edge_dist = abs(self._prev_obs[12])
                # Reward for pushing opponent away from center
                dense_r += self.cfg.edge_pressure_scale * max(opp_edge_dist - prev_opp_edge_dist, 0)

            # Combo reward: consecutive damage dealt within combo_window frames
            if self.cfg.combo_scale != 0.0:
                for j in range(1, n):
                    dmg_dealt = cur_damage[j] - self._prev_damage[j]
                    if dmg_dealt > 0:
                        # Check if we hit recently (within combo_window frames)
                        if self._recent_hit_frames > 0 and self._recent_hit_frames < self.cfg.combo_window:
                            dense_r += self.cfg.combo_scale * dmg_dealt  # bonus for combo hit
                        self._recent_hit_frames = 0  # reset counter on hit
                self._recent_hit_frames += 1  # increment frame counter

            # Hitstun pressure: opponent in hitstun/blockstun
            if self.cfg.hitstun_pressure_scale != 0.0:
                # Use obs to detect hitstun: opponent's action state can indicate stun
                # Full obs layout: opp_action is at index 12+6=18 (action field)
                # Action 7+ typically means hitstun/blockstun in SmeshLite
                if obs.shape[0] >= 19:
                    opp_action = int(round(obs[18]))  # opponent action enum
                    # Actions 7+ in SmeshLite are hitstun/blockstun states
                    if opp_action >= 7:
                        dense_r += self.cfg.hitstun_pressure_scale

        dense_r += self.cfg.time_alive_scale

        # --- Anti-stall rewards ---
        # Per-frame time penalty: flat cost per frame
        dense_r -= self.cfg.time_penalty_scale

        # Urgency: growing penalty over time
        if self.cfg.urgency_scale != 0.0:
            frame = info.get("frame", self._episode_frames)
            time_limit = 7200  # default SmeshLite time limit
            dense_r -= self.cfg.urgency_scale * (frame / time_limit)
        self._episode_frames += 1

        # Proximity reward: being close to the opponent is rewarded
        # This encourages the agent to approach even when the opponent stands still
        if self.cfg.proximity_scale != 0.0 and obs.shape[0] >= 13:
            dist = abs(obs[0] - obs[12])  # self_x - opp_x
            max_dist = 500.0  # rough max distance on stage
            proximity = max(0.0, 1.0 - dist / max_dist)  # 1.0 when close, 0.0 when far
            dense_r += self.cfg.proximity_scale * proximity

        # Attack reward: pressing attack encourages aggression
        if self.cfg.attack_scale != 0.0:
            applied = info.get("applied_actions", None)
            if applied is not None and len(applied) > 0:
                p0_action = applied[0]
                if len(p0_action) >= 4 and p0_action[3]:  # attack button
                    dense_r += self.cfg.attack_scale

        # Offstage penalty: penalize agent for being off-stage
        # Stage: main platform x=[-320, 320], y=0. Off-stage = |x| > 320 or y > 100
        if self.cfg.offstage_penalty != 0.0 and obs.shape[0] >= 13:
            self_x = obs[0]
            self_y = obs[1]
            is_offstage = abs(self_x) > 340 or self_y > 200
            if is_offstage:
                dense_r -= self.cfg.offstage_penalty

        # Aerial attack reward: attacking while in the air is a strong
        # fighting game technique (aerial pressure, edge-guarding from air)
        if self.cfg.aerial_attack_scale != 0.0 and obs.shape[0] >= 13:
            applied = info.get("applied_actions", None)
            if applied is not None and len(applied) > 0:
                p0_action = applied[0]
                is_airborne = obs[1] > 5.0  # y > 5 means above main platform
                is_attacking = len(p0_action) >= 4 and p0_action[3]
                if is_airborne and is_attacking:
                    dense_r += self.cfg.aerial_attack_scale

        # Edge-guarding reward: agent on-stage, attacking, while opponent
        # is offstage at high damage (>100%). Encourages staying on-stage to
        # intercept recovery instead of chasing offstage.
        if self.cfg.edge_guard_scale != 0.0 and obs.shape[0] >= 24:
            opp_x, opp_y, opp_dmg = obs[12], obs[13], obs[16]
            p0_x, p0_y = obs[0], obs[1]
            opp_offstage = abs(opp_x) > 400 or opp_y > 150 or opp_y < -200
            p0_onstage = abs(p0_x) <= 340 and p0_y <= 200
            if opp_offstage and opp_dmg > 100.0 and p0_onstage:
                applied = info.get("applied_actions", None)
                if applied is not None and len(applied) > 0:
                    is_attacking = len(applied[0]) >= 4 and applied[0][3]
                    if is_attacking:
                        dense_r += self.cfg.edge_guard_scale

        # Offstage chase penalty: penalize agent for being offstage when
        # opponent is also offstage. The agent should recover to stage
        # to edge-guard, not chase the opponent offstage.
        if self.cfg.offstage_chase_penalty != 0.0 and obs.shape[0] >= 24:
            opp_x, opp_y = obs[12], obs[13]
            p0_x, p0_y = obs[0], obs[1]
            opp_offstage = abs(opp_x) > 400 or opp_y > 150 or opp_y < -200
            p0_offstage = abs(p0_x) > 400 or p0_y > 150 or p0_y < -200
            if opp_offstage and p0_offstage:
                dense_r -= self.cfg.offstage_chase_penalty

        # --- Recovery-specific rewards ---
        # Track off-stage state
        is_offstage = False
        if obs.shape[0] >= 2:
            p0_x, p0_y = obs[0], obs[1]
            is_offstage = abs(p0_x) > 340 or p0_y < -50

        # Off-stage urgency: growing penalty the longer off-stage
        if self.cfg.offstage_urgency_scale != 0.0 and is_offstage:
            self._offstage_frames = getattr(self, '_offstage_frames', 0) + 1
            dense_r -= self.cfg.offstage_urgency_scale * self._offstage_frames
        elif not is_offstage:
            self._offstage_frames = 0

        # Recovery path reward: moving toward stage center while off-stage
        if self.cfg.recovery_path_reward != 0.0 and is_offstage and self._prev_obs is not None:
            prev_x, prev_y = self._prev_obs[0], self._prev_obs[1]
            # Moving toward center horizontally
            prev_dist = abs(prev_x)
            cur_dist = abs(obs[0])
            if cur_dist < prev_dist:
                dense_r += self.cfg.recovery_path_reward
            # Moving upward when below stage
            if obs[1] < 0 and obs[1] > prev_y:
                dense_r += self.cfg.recovery_path_reward

        # Recovery success: transition from off-stage to on-stage
        if self.cfg.recovery_success_reward != 0.0:
            was_offstage = getattr(self, '_was_offstage', False)
            if was_offstage and not is_offstage:
                dense_r += self.cfg.recovery_success_reward
            self._was_offstage = is_offstage

        # Landing precision: bonus for landing on platform after being airborne
        if self.cfg.landing_precision_reward != 0.0 and self._prev_obs is not None:
            prev_in_air = self._prev_obs[9] > 0.5 if obs.shape[0] >= 10 else False
            cur_in_air = obs[9] > 0.5 if obs.shape[0] >= 10 else False
            if prev_in_air and not cur_in_air:
                # Landed! Bonus for landing on main platform (center)
                landing_x = obs[0]
                if abs(landing_x) < 320:
                    dense_r += self.cfg.landing_precision_reward

        # Flight control: reward for maintaining altitude while airborne
        # (encourages holding UP for variable gravity)
        if self.cfg.flight_control_reward != 0.0 and obs.shape[0] >= 10:
            if obs[9] > 0.5:  # in_air
                # Being above stage level while airborne shows control
                if obs[1] > 0:
                    dense_r += self.cfg.flight_control_reward
                # Also reward NOT fast-falling (vy not too negative)
                if obs[3] > -10.0:  # vy > -10 (not in free fall)
                    dense_r += self.cfg.flight_control_reward * 0.5

        # Track cumulative damage dealt for no_damage_penalty
        if self._prev_damage is not None and cur_damage is not None:
            for j in range(1, n):
                dmg_dealt = cur_damage[j] - self._prev_damage[j]
                self._cumulative_damage_dealt += max(dmg_dealt, 0)

        # No-damage penalty: applies at episode end if agent dealt 0 total damage
        if (term or trunc) and self.cfg.no_damage_penalty != 0.0:
            if self._cumulative_damage_dealt == 0.0:
                dense_r -= self.cfg.no_damage_penalty

        self._prev_damage = cur_damage
        self._prev_stocks = cur_stocks
        self._prev_obs = obs.copy()

        return obs, dense_r, term, trunc, info


# -----------------------------------------------------------------------
# 6.3 FrameStack
# -----------------------------------------------------------------------

# ctx:annotate FrameStack
class FrameStack(gym.Wrapper):
    """Stack last K observations along the observation dimension.

    On reset, the initial observation is duplicated K times.
    On step, the new obs replaces the oldest in the deque.

    Useful for non-recurrent models (PPO-MLP) that need explicit
    history to detect velocity changes and recent events.
    """

    def __init__(self, env: gym.Env, k: int = 4) -> None:
        super().__init__(env)
        self.k = k
        obs_dim = env.observation_space.shape[0]
        self._frames: deque[np.ndarray] = deque(maxlen=k)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(obs_dim * k,), dtype=np.float32,
        )

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        for _ in range(self.k):
            self._frames.append(obs)
        return self._get_stacked(), info

    def step(self, action):
        obs, reward, term, trunc, info = super().step(action)
        self._frames.append(obs)
        return self._get_stacked(), reward, term, trunc, info

    def _get_stacked(self) -> np.ndarray:
        return np.concatenate(list(self._frames), axis=0)


# -----------------------------------------------------------------------
# 6.4 FrameSkip
# -----------------------------------------------------------------------

# ctx:annotate FrameSkip
class FrameSkip(gym.Wrapper):
    """Execute the same action for N consecutive steps.

    Returns the final observation and cumulative reward.
    Reduces episode length and decision horizon by N.
    """

    def __init__(self, env: gym.Env, n: int = 4) -> None:
        super().__init__(env)
        self.n = n

    def step(self, action):
        total_reward = 0.0
        obs = None
        info = {}
        for _ in range(self.n):
            obs, reward, term, trunc, info = super().step(action)
            total_reward += reward
            if term or trunc:
                break
        return obs, total_reward, term, trunc, info


# -----------------------------------------------------------------------
# 6.5 AutoReset
# -----------------------------------------------------------------------

# ctx:annotate AutoReset
class AutoReset(gym.Wrapper):
    """Auto-reset the environment on termination or truncation.

    On termination/truncation, resets internally and returns the
    first observation of the new episode. The terminal observation
    is saved in info["final_obs"].

    Required by vectorized training (SB3 SyncVectorEnv, CleanRL).
    """

    def step(self, action):
        obs, reward, term, trunc, info = super().step(action)
        if term or trunc:
            info["final_obs"] = obs.copy() if obs is not None else None
            info["final_info"] = {k: v for k, v in info.items()
                                  if k not in ("final_obs", "final_info")}
            obs, reset_info = super().reset()
            info["reset_info"] = reset_info
        return obs, reward, term, trunc, info


# -----------------------------------------------------------------------
# 6.6 RelativeObs
# -----------------------------------------------------------------------

# ctx:annotate RelativeObs
class RelativeObs(gym.ObservationWrapper):
    """Replace absolute opponent coordinates with relative coordinates.

    For 1v1 full obs (53 dims), the opponent's x,y are replaced
    with (opp_x - self_x, opp_y - self_y). Stage bounds are kept
    absolute because they define the coordinate system.

    Translation-invariant: the model doesn't overfit to spawn positions.
    """

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)

    def observation(self, obs: np.ndarray) -> np.ndarray:
        rel = obs.copy()
        if obs.shape[0] >= 14:  # full obs has self (0-11) + opponent (12-23)
            rel[12] = obs[12] - obs[0]  # opp_x relative to self_x
            rel[13] = obs[13] - obs[1]  # opp_y relative to self_y
        return rel


# -----------------------------------------------------------------------
# 6.7 OneHotAction
# -----------------------------------------------------------------------

# ctx:annotate OneHotAction
class OneHotAction(gym.ObservationWrapper):
    """One-hot encode the action enum field in observations.

    The `action` field (integer 0-9) is categorical but treated as
    continuous by neural nets. This wrapper replaces it with a
    10-dim one-hot vector per entity.

    For 1v1 full obs: 53 dims -> 71 dims (+9 per entity, 2 entities).
    For 1v1 minimal obs: 22 dims -> 40 dims.
    """

    N_ACTIONS = 10

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        old_dim = env.observation_space.shape[0]
        # Detect number of entities from obs layout
        # minimal: 11 per entity, full: 12 per entity
        if old_dim >= 53:  # full obs with stage/sensors
            n_entities = 2
            action_idx = 6   # action index within each entity block
            entity_size = 12
        elif old_dim >= 22:  # minimal obs
            n_entities = 2
            action_idx = 6
            entity_size = 11
        else:
            n_entities = 1
            action_idx = 6
            entity_size = old_dim

        new_dim = old_dim + n_entities * (self.N_ACTIONS - 1)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(new_dim,), dtype=np.float32,
        )
        self._entity_size = entity_size
        self._action_idx = action_idx
        self._n_entities = n_entities

    def observation(self, obs: np.ndarray) -> np.ndarray:
        parts = []
        for e in range(self._n_entities):
            start = e * self._entity_size
            action_pos = start + self._action_idx
            # Everything before the action field
            if e == 0:
                parts.append(obs[:action_pos])
            else:
                parts.append(obs[start:action_pos])
            # One-hot the action
            onehot = np.zeros(self.N_ACTIONS, dtype=np.float32)
            action_int = int(round(obs[action_pos]))
            onehot[np.clip(action_int, 0, self.N_ACTIONS - 1)] = 1.0
            parts.append(onehot)
            # Everything after the action field until next entity
            end = start + self._entity_size
            parts.append(obs[action_pos + 1:end])

        # Remainder (stage, sensors, etc.)
        remainder_start = self._n_entities * self._entity_size
        if remainder_start < len(obs):
            parts.append(obs[remainder_start:])

        return np.concatenate(parts)


# -----------------------------------------------------------------------
# 6.8 FightingFeatures -- QTableBot-inspired derived features
# -----------------------------------------------------------------------

# ctx:annotate FightingFeatures
class FightingFeatures(gym.ObservationWrapper):
    """Append QTableBot-style derived fighting features to the observation.

    Adds 9 features that QTableBot and DeepQBot found useful, derived
    from the 53-dim full obs:
      1. dx          = opponent_x - self_x (relative horizontal)
      2. dy          = opponent_y - self_y (relative vertical)
      3. dx_facing   = dx * self_facing (is opponent in front/behind)
      4. dvx         = opponent_vx - self_vx (relative velocity x)
      5. dvy         = opponent_vy - self_vy (relative velocity y)
      6. opp_threat  = 1.0 if opponent mid-attack/smash/charge
      7. self_hitstun = 1.0 if self in hitstun
      8. edge_left   = self_x - stage_platform_x1 (distance to left edge)
      9. edge_right  = stage_platform_x2 - self_x (distance to right edge)

    These features are implicitly present in the raw 53-dim obs but
    making them explicit means the encoder doesn't have to discover
    translation-invariant relationships from scratch.

    Full obs (53) -> Fighting obs (62).
    """

    # Action enum values that indicate the opponent is attacking
    # Action.ATTACK=4, Action.SMASH=5, Action.CHARGING=6
    _THREAT_ACTIONS = {4.0, 5.0, 6.0}
    # Action.HITSTUN=7
    _HITSTUN_ACTION = 7.0

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        old_low = env.observation_space.low
        old_high = env.observation_space.high
        n_extra = 9
        new_low = np.full(n_extra, -1000.0, dtype=np.float32)
        new_high = np.full(n_extra, 1000.0, dtype=np.float32)
        self.observation_space = spaces.Box(
            low=np.concatenate([old_low, new_low]),
            high=np.concatenate([old_high, new_high]),
            dtype=np.float32,
        )

    def observation(self, obs: np.ndarray) -> np.ndarray:
        """Append 9 derived fighting features."""
        if obs.shape[0] < 24:
            # Not full obs, skip
            return obs

        # Self fields (obs[0:12]):
        #   0: x, 1: y, 2: vx, 3: vy, 4: damage_pct, 5: stocks,
        #   6: action, 7: action_frame, 8: facing, 9: in_air, 10: charge, 11: pad
        # Opponent fields (obs[12:24]):
        #  12: x, 13: y, 14: vx, 15: vy, 16: damage, 17: stocks,
        #  18: action, 19: action_frame, 20: facing, 21: in_air, 22: charge, 23: pad
        # Stage (obs[24:29]):
        #  24: x1 (left), 25: x2 (right), 26: y, 27: y_bottom, 28: y_top

        dx = obs[12] - obs[0]    # opponent_x - self_x
        dy = obs[13] - obs[1]    # opponent_y - self_y
        dx_facing = dx * obs[8]  # dx * self_facing
        dvx = obs[14] - obs[2]   # opponent_vx - self_vx
        dvy = obs[15] - obs[3]   # opponent_vy - self_vy
        opp_threat = 1.0 if obs[18] in self._THREAT_ACTIONS else 0.0
        self_hitstun = 1.0 if obs[6] == self._HITSTUN_ACTION else 0.0
        # Stage platform bounds from obs[24:26]
        edge_left = obs[0] - obs[24]   # self_x - stage_left
        edge_right = obs[25] - obs[0]  # stage_right - self_x

        derived = np.array([dx, dy, dx_facing, dvx, dvy,
                           opp_threat, self_hitstun,
                           edge_left, edge_right], dtype=np.float32)

        return np.concatenate([obs, derived])

from src.wrappers.relative_obs import RelativeObsWrapper, ContinuousOffstageWrapper
