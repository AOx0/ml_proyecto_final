"""
RandomStartWrapper -- randomize match starting state on each reset().

Prevents agents from memorizing optimal openings by varying starting
positions, damage, and action states. Supports curriculum learning
where the randomization distribution widens over training iterations.

The existing infrastructure already supports arbitrary state injection:
  - Match.set_state(state_dict) restores any valid match state
  - env.reset(options={"state": dict}) loads state dicts
  - scenarios.py has _char_state() / _match_state() helpers

This wrapper composes with other wrappers (DenseReward, AutoReset, etc.)
and works with both offline collection and online RL training.

Usage:
    env = SmeshLiteEnv(obs_mode="full", action_mode="single", render_mode="none")
    env = RandomStartWrapper(env, config=RandomStartConfig(curriculum_enabled=True))

    # In training loop, advance curriculum:
    wrapper.set_curriculum_step(iteration)

    # For offline collection with full randomization:
    env = SmeshLiteEnv(obs_mode="full", action_mode="single", render_mode="none")
    env = RandomStartWrapper(env, config=RandomStartConfig(max_damage=150.0))
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from smeshlite.core.character import Action
from smeshlite.data.stage_data import DEFAULT_STAGE


# Main platform bounds from STAGE_0
_MAIN_PLATFORM_X1 = -320.0
_MAIN_PLATFORM_X2 = 320.0
_MAIN_PLATFORM_Y = 0.0
_GROUND_Y = 68.1  # Character center Y when standing on main platform (y + phys_half_h)

# Side platform bounds
_LEFT_PLATFORM_X1 = -200.0
_LEFT_PLATFORM_X2 = -60.0
_LEFT_PLATFORM_Y = 85.0
_RIGHT_PLATFORM_X1 = 60.0
_RIGHT_PLATFORM_X2 = 200.0
_RIGHT_PLATFORM_Y = 85.0

# Kill zone
_KILL_X = 700.0
_KILL_Y = 350.0


@dataclass
class RandomStartConfig:
    """Configuration for start-state randomization.

    Curriculum mode widens the distribution over training iterations:
      - curriculum_warmup_iters: iterations before full randomization kicks in
      - Early training uses narrow ranges (close to default spawn)
      - Later training uses full ranges

    The curriculum is controlled by calling set_curriculum_step(n) on the wrapper.
    """

    # --- Position ---
    x_range: float = 300.0          # max abs(x) for horizontal position
    y_air_min: float = 30.0         # min y for airborne starts
    y_air_max: float = 180.0        # max y for airborne starts
    airborne_prob: float = 0.3      # probability of starting airborne

    # --- Damage ---
    max_damage: float = 150.0       # max damage_pct
    damage_alpha: float = 2.0       # beta distribution alpha (bias toward low)
    damage_beta: float = 5.0        # beta distribution beta (bias toward low)
    # At alpha=2, beta=5: mean = 2/7 = 28.6%, skewed toward low damage

    # --- Facing ---
    facing_toward_opponent: bool = True  # face opponent at start

    # --- Stocks ---
    randomize_stocks: bool = False  # whether to randomize stock count
    min_stocks: int = 1
    max_stocks: int = 3

    # --- Action state ---
    randomize_action: bool = True   # whether to randomize action state
    action_options: tuple[int, ...] = (0, 1, 3)  # NONE, RUN, AERIAL

    # --- Velocity ---
    randomize_velocity: bool = False  # whether to add random velocity
    max_vx: float = 3.0
    max_vy: float = 5.0

    # --- Scenario mixing ---
    scenario_mix_prob: float = 0.2  # probability of using a built-in scenario instead
    scenario_tags: tuple[str, ...] = ("recovery", "edge_guard", "high_damage")
    scenario_weights: dict[str, float] | None = None  # tag -> weight for weighted sampling

    # --- Curriculum ---
    curriculum_enabled: bool = True
    curriculum_warmup_iters: int = 10  # iters before full randomization
    # At iter 0: damage_max=20, airborne_prob=0.05, x_range=100
    # At warmup_iters: full config values

    # --- Per-player overrides ---
    # If set, these override the global config for specific players
    p0_override: dict | None = None
    p1_override: dict | None = None


# ctx:annotate RandomStartWrapper
class RandomStartWrapper(gym.Wrapper):
    """Randomize match starting state on each reset().

    After the inner env.reset(), modifies the match state using
    Match.set_state() with randomly generated character positions,
    damage percentages, and action states.

    Supports curriculum learning: call set_curriculum_step(n) to
    gradually widen the randomization distribution during training.
    """

    def __init__(
        self,
        env: gym.Env,
        config: RandomStartConfig | None = None,
    ) -> None:
        super().__init__(env)
        self.config = config or RandomStartConfig()
        self._curriculum_step: int = 0
        self._total_resets: int = 0

    def set_curriculum_step(self, step: int) -> None:
        """Advance the curriculum. Higher step = wider randomization."""
        self._curriculum_step = step

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)

        # Check if a scenario was already requested via options
        if kwargs.get("options", {}) and ("scenario" in kwargs.get("options", {}) or
                                            "state" in kwargs.get("options", {})):
            # Don't override explicitly requested scenario/state
            return obs, info

        # Decide: use scenario mix or pure random?
        if (self.config.scenario_mix_prob > 0 and
                random.random() < self.config.scenario_mix_prob):
            obs = self._apply_scenario_mix()
        else:
            obs = self._apply_random_state()

        self._total_resets += 1
        return obs, info

    def _curriculum_scale(self) -> float:
        """Return 0.0-1.0 scale for curriculum. 0=narrow, 1=full."""
        if not self.config.curriculum_enabled:
            return 1.0
        if self.config.curriculum_warmup_iters <= 0:
            return 1.0
        return min(1.0, self._curriculum_step / self.config.curriculum_warmup_iters)

    def _randomize_char(
        self,
        player_id: int,
        n_players: int,
        other_chars: list[dict],
    ) -> dict:
        """Generate a randomized character state dict.

        Returns a dict compatible with Character.set_state().
        """
        scale = self._curriculum_scale()

        # Per-player override
        cfg = self.config
        override = None
        if player_id == 0 and cfg.p0_override:
            override = cfg.p0_override
        elif player_id == 1 and cfg.p1_override:
            override = cfg.p1_override

        def _get(key, default):
            if override and key in override:
                return override[key]
            return getattr(cfg, key)

        # Position
        x_range = _get("x_range", cfg.x_range) * scale + 100.0 * (1.0 - scale)
        x = random.uniform(-x_range, x_range)

        # Airborne or grounded
        airborne_prob = _get("airborne_prob", cfg.airborne_prob) * scale + 0.05 * (1.0 - scale)
        in_air = random.random() < airborne_prob

        if in_air:
            y_air_min = _get("y_air_min", cfg.y_air_min)
            y_air_max = _get("y_air_max", cfg.y_air_max)
            y = random.uniform(y_air_min, y_air_max)
            action = Action.AERIAL.value
            action_frame = random.randint(0, 10)
        else:
            y = _GROUND_Y
            action = random.choice(list(cfg.action_options)) if cfg.randomize_action else Action.NONE.value
            action_frame = 0

        # Damage (beta distribution biased toward low values)
        max_dmg = _get("max_damage", cfg.max_damage) * scale + 20.0 * (1.0 - scale)
        alpha = _get("damage_alpha", cfg.damage_alpha)
        beta_param = _get("damage_beta", cfg.damage_beta)
        damage_pct = float(np.random.beta(alpha, beta_param) * max_dmg)

        # Facing: toward opponent if configured
        facing = 1.0
        if other_chars:
            if _get("facing_toward_opponent", cfg.facing_toward_opponent):
                opp_x = other_chars[0].get("x", 0.0)
                facing = 1.0 if opp_x > x else -1.0
            else:
                facing = random.choice([-1.0, 1.0])

        # Stocks
        stocks = 3
        if cfg.randomize_stocks and scale > 0.5:
            stocks = random.randint(cfg.min_stocks, cfg.max_stocks)

        # Velocity
        vx = 0.0
        vy = 0.0
        if cfg.randomize_velocity and in_air:
            vx = random.uniform(-cfg.max_vx, cfg.max_vx)
            vy = random.uniform(-cfg.max_vy, 0.0)  # slight downward bias

        # Spawn points (for respawn if character dies)
        spawn_x = -245.0 if player_id == 0 else 245.0
        spawn_y = 70.0

        return {
            "player_id": player_id,
            "x": x,
            "y": y,
            "vx": vx,
            "vy": vy,
            "facing": facing,
            "action": action,
            "action_frame": action_frame,
            "in_air": in_air,
            "recover_used": False,
            "falling_through": False,
            "damage_pct": damage_pct,
            "stocks": stocks,
            "attack_num": 0,
            "charge_amount": 0.0,
            "has_hit": False,
            "invincibility": 0,
            "anim_frame": 0.0,
            "pending_damage": 0.0,
            "pending_knockback_vx": 0.0,
            "pending_knockback_vy": 0.0,
            "spawn_x": spawn_x,
            "spawn_y": spawn_y,
        }

    def _apply_random_state(self):
        """Randomize all character states and apply to the match."""
        match = self.env.unwrapped.match
        state = match.get_state()
        n = len(state["characters"])

        # Generate all character states (need other positions for facing)
        char_states = []
        for i in range(n):
            other = [cs for j, cs in enumerate(char_states) if j != i]
            cs = self._randomize_char(i, n, other)
            char_states.append(cs)

        # Update match state
        state["characters"] = char_states
        state["frame"] = 1  # reset frame counter
        state["done"] = False
        state["winner"] = None
        match.set_state(state)

        # One settle tick
        match.tick()

        return self.env.unwrapped._get_obs()

    def _apply_scenario_mix(self):
        """Sample a scenario from the registry and apply it."""
        from smeshlite.scenarios import sample_scenario

        if self.config.scenario_weights:
            # Weighted sampling by tag
            tags = list(self.config.scenario_weights.keys())
            weights = list(self.config.scenario_weights.values())
            tag = random.choices(tags, weights=weights)[0]
            scenario = sample_scenario(tags=(tag,))
        else:
            scenario = sample_scenario(tags=self.config.scenario_tags)

        match = self.env.unwrapped.match
        match.set_state(scenario.state)

        # One settle tick
        match.tick()

        return self.env.unwrapped._get_obs()


# ---------------------------------------------------------------------------
# Convenience presets
# ---------------------------------------------------------------------------

def make_recovery_config() -> RandomStartConfig:
    """Config that heavily emphasizes recovery and off-stage scenarios."""
    return RandomStartConfig(
        airborne_prob=0.5,
        max_damage=130.0,
        damage_alpha=1.5,
        damage_beta=2.0,  # more uniform damage distribution
        scenario_mix_prob=0.4,
        scenario_tags=("recovery", "edge_guard"),
        scenario_weights={"recovery": 0.5, "edge_guard": 0.3, "high_damage": 0.2},
        curriculum_enabled=True,
        curriculum_warmup_iters=5,
    )


def make_neutral_config() -> RandomStartConfig:
    """Config for neutral/grounded play training. Minimal airborne starts."""
    return RandomStartConfig(
        airborne_prob=0.05,
        max_damage=80.0,
        damage_alpha=3.0,
        damage_beta=5.0,  # strongly biased toward low damage
        scenario_mix_prob=0.1,
        scenario_tags=("neutral", "center_stage"),
        curriculum_enabled=True,
        curriculum_warmup_iters=15,
    )


def make_full_random_config() -> RandomStartConfig:
    """Fully random starting states. Maximum diversity."""
    return RandomStartConfig(
        x_range=400.0,
        airborne_prob=0.4,
        max_damage=180.0,
        damage_alpha=1.0,
        damage_beta=1.0,  # uniform damage distribution
        randomize_velocity=True,
        max_vx=5.0,
        max_vy=8.0,
        scenario_mix_prob=0.3,
        scenario_weights={
            "neutral": 0.2,
            "recovery": 0.2,
            "edge_guard": 0.2,
            "high_damage": 0.2,
            "combo": 0.1,
            "pressure": 0.1,
        },
        randomize_stocks=True,
        curriculum_enabled=False,
    )
