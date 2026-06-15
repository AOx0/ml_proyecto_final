"""Relative observation wrapper for SmeshLite.

Transforms absolute coordinate observations into agent-relative
and mirror-invariant representations.

Why:
  1. Mirror invariance: If the agent faces left, we flip all x-values
     so the agent always "sees" itself facing right. This makes left-side
     and right-side edge-guard IDENTICAL in observation space -- the agent
     learns one strategy that works on both sides.

  2. Opponent-relative: Instead of memorizing that "x=320 is the edge,"
     the agent sees "I am 20 units from the right ledge, opponent is 80
     units past it." This generalizes across positions.

  3. Stage-relative: Distance to nearest edge replaces absolute stage
     coordinates, giving the agent directly useful spatial awareness.

Original 53-dim layout:
  [self: 12] [opp: 12] [stage: 5] [sensors: 24]
  Per entity: [x, y, vx, vy, dmg, stocks, action, action_frame,
              facing, in_air, charge, invinc]
  Stage: [stage_x1, stage_x2, y_floor, plat_x1, plat_x2]

Transformed 53-dim layout (same size):
  [self: 12] [opp_relative: 12] [stage_relative: 5] [sensors: 24]
  
  Self (12): [x, y, vx, vy, dmg, stocks, action, action_frame,
             facing_abs, in_air, charge, invinc]
    - x, vx: mirrored if original facing < 0
    - facing_abs: always 1.0 (we encoded the mirror into x/vx)
    
  Opp_relative (12): [dx, dy, dvx, dvy, dmg, stocks, action, action_frame,
                      facing_toward, in_air, charge, invinc]
    - dx = opp_x - self_x (after mirror: positive = opponent to my right)
    - dy = opp_y - self_y (positive = opponent above me)
    - dvx = opp_vx - self_vx (relative horizontal velocity)
    - dvy = opp_vy - self_vy (relative vertical velocity)
    - facing_toward: +1 if opponent faces me, -1 if facing away
      = sign(opp_facing * dx) -- after mirror, opp_facing also mirrored
    
  Stage_relative (5): [dist_left_plat, dist_right_plat, dist_above_floor,
                       dist_left_kill, dist_right_kill]
    - dist_left_plat = self_x - plat_x1 (always positive when on stage)
    - dist_right_plat = plat_x2 - self_x (always positive when on stage)
    - dist_above_floor = self_y - floor (positive = above stage)
    - dist_left_kill = self_x + kill_x (distance to left kill zone)
    - dist_right_kill = kill_x - self_x (distance to right kill zone)
    After mirror, "right" is always the agent's forward direction.
    
  Sensors (24): unchanged (already relative raycast distances)
"""

from __future__ import annotations

import numpy as np
from gymnasium import Wrapper, spaces


# ctx:annotate RelativeObsWrapper
class RelativeObsWrapper(Wrapper):
    """Transform absolute SmeshLite obs into mirror-invariant relative obs.

    This wrapper sits between the env and the agent. It:
    1. Mirrors the x-axis when the agent faces left (so it always "sees" right)
    2. Replaces opponent absolute (x,y,vx,vy) with relative (dx,dy,dvx,dvy)
    3. Replaces absolute stage coords with distances-to-edges
    4. Replaces opp_facing with facing_toward (is opponent facing me?)

    The observation size stays the same (53-dim for full obs, 62 for fighting features).
    This wrapper should be applied BEFORE any feature-augmentation wrappers.
    """

    def __init__(self, env):
        super().__init__(env)
        # Observation space shape doesn't change
        orig_space = env.observation_space
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=orig_space.shape, dtype=np.float32,
        )

    def _transform(self, obs: np.ndarray) -> np.ndarray:
        """Apply mirror + relative transform to observation.

        Mirror rule: if opponent is to my LEFT (dx_raw < 0), flip x-axis
        so opponent always appears to my RIGHT. This makes left-side and
        right-side situations identical in observation space.
        """
        out = obs.copy()

        # --- Determine mirror sign from opponent position ---
        dx_raw = obs[12] - obs[0]  # opponent relative to me (before transform)
        mirror_sign = -1.0 if dx_raw < 0 else 1.0
        # After mirror: dx is always >= 0 (opponent always to my right)

        # --- Mirror self x-related dims ---
        out[0] = obs[0] * mirror_sign   # self_x (mirrored)
        out[2] = obs[2] * mirror_sign   # self_vx (mirrored)
        out[8] = obs[8] * mirror_sign   # facing (mirrored: +1 = toward opponent)

        # --- Opponent-relative transform ---
        opp_x = obs[12] * mirror_sign
        opp_y = obs[13]
        opp_vx = obs[14] * mirror_sign
        opp_vy = obs[15]
        opp_facing = obs[20] * mirror_sign

        # Replace absolute opp position/velocity with relative
        out[12] = opp_x - out[0]    # dx (always >= 0: opponent to my right)
        out[13] = opp_y - out[1]   # dy (positive = above me)
        out[14] = opp_vx - out[2]  # dvx (relative horizontal velocity)
        out[15] = opp_vy - out[3]  # dvy (relative vertical velocity)
        out[20] = np.sign(opp_facing) if abs(out[12]) > 1.0 else 0.0
        # facing_toward: +1 = opponent faces same direction as me (both "right")
        #               -1 = opponent faces toward me
        # After mirror, both should face "right" (toward opponent).
        # If opp_facing < 0, opponent faces LEFT = toward me = facing AWAY from
        # the mirrored direction. This is the "facing toward me" case.
        # Actually: after mirror, my facing = +1. If opp also +1, we both face
        # opponent. If opp is -1, opponent faces me (away from opponent direction).
        # For simplicity: facing_toward_me = 1 if opp_facing < 0, else -1
        # (opponent faces left = toward me in mirrored space)
        out[20] = 1.0 if opp_facing < 0 else -1.0

        # --- Stage-relative transform ---
        # After mirroring, plat_x1 and plat_x2 may swap (if mirror_sign = -1).
        # We must ensure back_edge < forward_edge for distance calculations.
        plat_x1_m = obs[27] * mirror_sign
        plat_x2_m = obs[28] * mirror_sign
        plat_back = min(plat_x1_m, plat_x2_m)
        plat_fwd = max(plat_x1_m, plat_x2_m)

        kill_x1_m = obs[24] * mirror_sign
        kill_x2_m = obs[25] * mirror_sign
        kill_back = min(kill_x1_m, kill_x2_m)
        kill_fwd = max(kill_x1_m, kill_x2_m)

        y_floor = obs[26]

        out[24] = out[0] - plat_back     # dist to back platform edge
        out[25] = plat_fwd - out[0]     # dist to forward platform edge (toward opp)
        out[26] = out[1] - y_floor      # dist above floor
        out[27] = out[0] - kill_back     # dist to back kill zone
        out[28] = kill_fwd - out[0]      # dist to forward kill zone

        # Sensors (index 29-52): unchanged -- raycast distances are already relative
        return out

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._transform(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._transform(obs), reward, terminated, truncated, info


class ContinuousOffstageWrapper(Wrapper):
    """Periodically reposition both characters into edge-guard situations.

    Instead of trying to detect the exact moment of recovery (fragile),
    this wrapper uses a simple timer: after each reposition, the episode
    continues for `reposition_interval` frames, then repositions again.

    This guarantees periodic edge-guard situations for data collection
    and A2C training without fragile state tracking.

    After each KO, the opponent gets invincibility frames. After the
    interval, both characters are repositioned regardless of outcome.
    If a KO happened during the interval, that's fine -- we reposition
    with the current stock counts.
    """

    def __init__(self, env, opp_respawn_dmg_range=(100, 150),
                 opp_offstage_x_range=(400, 550),
                 opp_offstage_y_range=(-100, -20),
                 agent_ledge_dist=40,
                 reposition_interval=400):
        super().__init__(env)
        self.opp_dmg_lo, self.opp_dmg_hi = opp_respawn_dmg_range
        self.opp_x_lo, self.opp_x_hi = opp_offstage_x_range
        self.opp_y_lo, self.opp_y_hi = opp_offstage_y_range
        self.agent_ledge_dist = agent_ledge_dist
        self.reposition_interval = reposition_interval
        self._frames_since_reposition = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._frames_since_reposition = 0
        # Reposition immediately on reset
        self._reposition_offstage()
        obs = self.env.unwrapped._get_obs()
        return obs, info

    def _reposition_offstage(self):
        """Move characters to offstage positions."""
        import random
        match = self.env.unwrapped.match
        side = random.choice([-1, 1])

        # Agent: near ledge, grounded, low damage
        agent = match.characters[0]
        ledge_x = side * 320
        agent.x = ledge_x - side * self.agent_ledge_dist
        agent.y = 68.0
        agent.vx = 0.0
        agent.vy = 0.0
        agent.in_air = False
        agent.damage_pct = min(agent.damage_pct, 30.0)  # Keep some damage variety

        # Opponent: offstage, airborne, high damage
        opp = match.characters[1]
        opp.x = side * random.uniform(self.opp_x_lo, self.opp_x_hi)
        opp.y = random.uniform(self.opp_y_lo, self.opp_y_hi)
        opp.vx = 0.0
        opp.vy = -2.0
        opp.in_air = True
        opp.damage_pct = random.uniform(self.opp_dmg_lo, self.opp_dmg_hi)

        # Clear action states so brains can react fresh
        for c in match.characters:
            if c.action not in (8, 9):  # Not RESPAWN or DEAD
                from smeshlite.core.character import Action
                c.action = Action.NONE
                c.action_frame = 0

        self._frames_since_reposition = 0

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        if not terminated:
            self._frames_since_reposition += 1
            if self._frames_since_reposition >= self.reposition_interval:
                self._reposition_offstage()
                obs = self.env.unwrapped._get_obs()

        return obs, reward, terminated, truncated, info
