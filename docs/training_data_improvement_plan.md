# Training Data Generation: Analysis and Improvement Plan

**Date**: 2026-06-14
**Status**: Planning

## 1. How Training Data Generation Currently Works

### Answer: Rendering is already fully skipped

The SmeshLite environment has `render_mode="none"` which completely bypasses all rendering.
The `Match.tick()` method is pure Python math simulation -- no pygame, no sprites, no pixels.
When generating training data, the pipeline is:

```
SmeshLiteEnv(render_mode="none")
  -> DenseReward (reward shaping from info dict)
  -> AutoReset (auto-reset on episode end)
  -> TrajectoryRecorder (buffer + flush to HDF5)
```

The simulation produces frame data exactly as if it were being rendered -- same physics,
same observations, same rewards -- but without any visual output. The Gymnasium wrapper
adds observation construction (`_get_obs`) and info dict construction on top of `Match.tick()`.

### Performance Baseline (benchmarked 2026-06-14)

| Method | Steps/sec | Notes |
|--------|-----------|-------|
| Raw `Match.tick()` | ~200,000 | Pure simulation, no obs |
| `Match.tick()` + full obs (53-dim) | ~77,000 | Including sensor raycasts |
| Full env (minimal obs) | ~22,900 | Gym wrapper + minimal obs |
| Full env (full obs) | ~17,700 | Gym wrapper + full obs + sensor |
| Full collection pipeline | ~12,000 | + DenseReward + AutoReset + Recorder |
| Multiprocessing x4 | ~58,000 | 4 workers, linear scaling |

### Where is time spent in env.step()?

- ~83% is `Match.tick()` + brain `think()` calls (actual simulation)
- ~15% is `_get_obs()` (observation construction, sensor raycasts)
- ~2% is `_compute_rewards()` (trivial arithmetic)
- The Gymnasium wrapper overhead (info dict construction, type conversions) is significant

## 2. Performance Improvement Plan

### P1: Batch-Sim Mode (HIGH IMPACT, 4-6x speedup for offline collection)

**Goal**: Skip the Gymnasium wrapper entirely for offline data generation.

Create `src/training/batch_collect.py` that:
- Creates `Match` directly (no env wrapper)
- Assigns brains manually (ExternalBrain for random, registered brain for opponent)
- Calls `Match.tick()` in a tight loop
- Manually constructs observations via `brain_context_to_full_obs()`
- Manually computes rewards from damage/stock deltas
- Writes transitions directly to HDF5

**Expected throughput**: 50,000-77,000 steps/sec (4-6x over current 12K)
**Implementation effort**: 1-2 days
**Risk**: Must ensure observation/reward parity with env-based collection

### P2: Vectorized Environments (MEDIUM IMPACT, linear scaling)

**Goal**: Use `gymnasium.vector.AsyncVectorEnv` for parallel online collection.

The current multiprocessing approach in `train_online.py` works but is heavyweight
(pickle model state dict per worker, rebuild model per worker). A lighter approach:
- Use `AsyncVectorEnv` with `shared_memory=True` for observation transfer
- Each worker gets its own env, no model needed (for random/expert collection)
- For online RL with model: keep current Pool approach but optimize serialization

**Expected throughput**: N * 18K steps/sec (N = number of CPU cores)
**Already partially implemented** in `parallel_collect.py`

### P3: Observation Mode Selection (LOW IMPACT, 1.3x)

For BC training that doesn't need sensor data, use `obs_mode="minimal"` (22-dim).
This avoids raycast evaluation entirely, giving ~1.3x speedup.

### P4: Frame Skip (IMPLEMENTED, use when appropriate)

`FrameSkip(n=4)` is already in `src/wrappers/__init__.py`. Reduces data volume
and decision horizon. Particularly useful for:
- Reducing episode length (~1800 frames average -> ~450 decision points)
- Faster collection at the cost of frame-level precision

### P5: Numpy-Vectorized Simulation (FUTURE, HIGH EFFORT)

The Isaac Gym / WarpDrake approach: vectorize physics across N matches using
numpy array operations instead of Python loops. This requires rewriting `Match.tick()`
to operate on arrays of character states rather than individual Character objects.

**Expected throughput**: 500K+ steps/sec (limited by numpy overhead)
**Effort**: 1-2 weeks
**Recommendation**: Defer until batch_collect.py proves insufficient

## 3. Random Starting Positions

### Problem

Agents trained from fixed spawn positions learn:
- Rush strategies optimized for the specific distance/angle from spawn
- Opening sequences that work only from the default starting configuration
- No experience with recovery, edge-guarding, or high-damage play

This is the "opening memorization" problem documented in:
- Firoiu et al. (2017) SSBM RL: agents overfit to specific game states
- Blade & Soul (2022): solved with self-play curriculum across play styles

### Existing Infrastructure

The system already has everything needed for start-state randomization:
- `Match.set_state(state_dict)` -- restores arbitrary match states
- `env.reset(options={"scenario": name})` -- loads from scenario registry
- `env.reset(options={"state": state_dict})` -- loads arbitrary state
- `scenarios.py` has `_char_state()` and `_match_state()` helpers
- 10 built-in scenarios already exist

### Implementation: RandomStartWrapper

```python
# src/wrappers/random_start.py

class RandomStartWrapper(gym.Wrapper):
    """Randomize match start state on each reset().
    
    Configurable distributions for position, damage, stocks, action state.
    Supports curriculum: narrow distribution early, wide distribution later.
    """
    
    def __init__(self, env, config=None):
        super().__init__(env)
        self.config = config or RandomStartConfig()
        self._curriculum_step = 0
    
    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        
        # Build randomized state
        match = self.env.unwrapped.match
        state = match.get_state()
        
        for i, char_state in enumerate(state["characters"]):
            # Randomize position on main platform
            char_state["x"] = random.uniform(
                -self.config.x_range, self.config.x_range
            )
            # Grounded or airborne
            if random.random() < self.config.airborne_prob:
                char_state["y"] = random.uniform(
                    self.config.y_air_min, self.config.y_air_max
                )
                char_state["in_air"] = True
                char_state["action"] = 3  # AERIAL
            else:
                char_state["y"] = 68.1  # on main platform
                char_state["in_air"] = False
                char_state["action"] = 0  # NONE
            
            # Randomize damage
            char_state["damage_pct"] = random.uniform(
                0, self.config.max_damage
            )
            
            # Randomize facing (toward opponent or random)
            opp_idx = 1 - i
            opp_x = state["characters"][opp_idx]["x"]
            if self.config.facing_toward_opponent:
                char_state["facing"] = 1.0 if opp_x > char_state["x"] else -1.0
            else:
                char_state["facing"] = random.choice([-1.0, 1.0])
        
        match.set_state(state)
        
        # Re-settle one tick
        match.tick()
        obs = self.env.unwrapped._get_obs()
        return obs, info
```

### Curriculum-Aware Randomization

```python
@dataclass
class RandomStartConfig:
    # Position
    x_range: float = 320.0        # max abs(x) from center
    y_air_min: float = 20.0       # min airborne y
    y_air_max: float = 200.0      # max airborne y
    airborne_prob: float = 0.3    # probability of airborne start
    
    # Damage
    max_damage: float = 150.0     # max damage_pct
    damage_alpha: float = 2.0     # beta distribution alpha (bias toward low)
    damage_beta: float = 5.0      # beta distribution beta (bias toward low)
    
    # Facing
    facing_toward_opponent: bool = True  # face opponent at start
    
    # Curriculum
    curriculum_enabled: bool = True
    curriculum_warmup_iters: int = 10  # iterations before full randomization
```

Early training: `max_damage=30`, `airborne_prob=0.1`, `x_range=200`
Later training: `max_damage=150`, `airborne_prob=0.3`, `x_range=320`

### Scenario-Weighted Sampling

Instead of pure random, sample from scenario categories:

| Category | Weight | Description |
|----------|--------|-------------|
| neutral | 30% | Near center, low damage, standard play |
| high_damage | 20% | Both >80%, KO imminent |
| recovery | 15% | One player off-stage |
| edge_guard | 15% | Opponent off-stage, agent on stage |
| pressure | 10% | 1 stock left, high damage |
| combo | 10% | Opponent in hitstun |

This is implemented by:
```python
category = random.choices(categories, weights=weights)[0]
scenario = sample_scenario(tags=(category,))
state = scenario.state
# Optionally perturb the scenario state further
```

### Why Damage Randomization is Critical

At 0% damage, knockback is minimal. The character barely moves when hit.
At 150% damage, even a weak attack sends the character flying to the blast zone.
If ALL training data starts at 0%, the model NEVER learns:
- How to DI (directional influence) during hitstun
- How to recover from being knocked off-stage
- How to edge-guard an opponent at high damage
- Risk assessment at different damage levels
- The fundamental fighting game skill of "closing out stocks"

## 4. Recovery and Controlled Flight Training

### The Recovery Mechanic in SmeshLite

In SmeshLite, recovery is simple but skill-demanding:
- **uair** (attack + up while airborne): launches character upward with `vy = jump_speed`
- Consumes `recover_used` flag (reset on landing)
- **NO double jump** -- uair is the ONLY recovery move
- Holding UP while airborne reduces gravity (variable gravity / "floating")
- NOT holding UP applies `fast_fall_gravity` (faster descent)
- Aerial drift: left/right during attacks changes facing and drifts character

Without pressing up+attack at the right time while off-stage, the character
falls below `kill_y = -350` and dies.

### Recovery Training Scenarios

Create 10+ targeted scenarios (add to `scenarios.py`):

```python
# Off-stage at various depths and positions
register_scenario(Scenario(
    name="recovery_shallow",
    description="P0 slightly below stage right, slow fall. Easy recovery.",
    state=_match_state([
        _char_state(0, x=340, y=-20, vy=-5, in_air=True, damage_pct=30),
        _char_state(1, x=0, y=68.1),
    ]),
    difficulty="easy", tags=("recovery",),
))

register_scenario(Scenario(
    name="recovery_deep",
    description="P0 far below and to the side. Must uair immediately.",
    state=_match_state([
        _char_state(0, x=400, y=-100, vy=-12, in_air=True, damage_pct=80),
        _char_state(1, x=280, y=68.1, facing=-1.0),  # opponent edge-guarding
    ]),
    difficulty="hard", tags=("recovery",),
))

register_scenario(Scenario(
    name="recovery_high_dmg",
    description="P0 off-stage at 140% damage. One hit = death.",
    state=_match_state([
        _char_state(0, x=350, y=-50, vy=-8, in_air=True, damage_pct=140),
        _char_state(1, x=0, y=68.1),
    ]),
    difficulty="hard", tags=("recovery",),
))

register_scenario(Scenario(
    name="recovery_wrong_facing",
    description="P0 off-stage facing away. Must reverse uair or drift.",
    state=_match_state([
        _char_state(0, x=-380, y=-80, vy=-6, facing=-1.0, in_air=True, damage_pct=50),
        _char_state(1, x=-280, y=68.1, facing=1.0),
    ]),
    difficulty="medium", tags=("recovery",),
))

register_scenario(Scenario(
    name="aerial_drift",
    description="P0 high above stage. Practice controlled descent.",
    state=_match_state([
        _char_state(0, x=0, y=180, vy=5, in_air=True, damage_pct=20),
        _char_state(1, x=50, y=68.1),
    ]),
    difficulty="easy", tags=("flight",),
))

register_scenario(Scenario(
    name="aerial_combat",
    description="Both players airborne near side platform. Aerial fight.",
    state=_match_state([
        _char_state(0, x=-130, y=160, vy=0, in_air=True, damage_pct=40),
        _char_state(1, x=-80, y=155, vy=-2, in_air=True, damage_pct=40),
    ]),
    difficulty="medium", tags=("flight", "aerial"),
))

register_scenario(Scenario(
    name="recovery_used_falling",
    description="P0 has already used recovery (recover_used=True). Only fast fall + drift available.",
    state=_match_state([
        _char_state(0, x=200, y=50, vy=-3, in_air=True, recover_used=True, damage_pct=60),
        _char_state(1, x=0, y=68.1),
    ]),
    difficulty="hard", tags=("recovery",),
))
```

### Recovery Reward Shaping

Add to `RewardConfig`:

```python
# Recovery-specific rewards
recovery_success_reward: float = 2.0     # bonus for landing on platform after being off-stage
offstage_urgency_scale: float = 0.01    # growing penalty while off-stage (teaches urgency)
recovery_path_reward: float = 0.005     # reward for moving toward stage while off-stage
landing_precision_reward: float = 0.5   # bonus for landing on main platform
flight_control_reward: float = 0.001    # reward for controlled aerial movement
```

Implementation in `DenseReward.step()`:

```python
# Track whether agent was off-stage
self._was_offstage = False

# Off-stage detection
is_offstage = abs(obs[0]) > 340 or obs[1] < -50

# Off-stage urgency: growing penalty the longer you're off-stage
if is_offstage:
    self._offstage_frames += 1
    dense_r -= self.cfg.offstage_urgency_scale * self._offstage_frames

# Recovery path reward: moving toward center while off-stage
if is_offstage and self._prev_obs is not None:
    prev_dist_to_center = abs(self._prev_obs[0])  # |x|
    cur_dist_to_center = abs(obs[0])
    if cur_dist_to_center < prev_dist_to_center:
        dense_r += self.cfg.recovery_path_reward

    # Also reward moving upward when below stage
    if obs[1] < 0 and obs[1] > self._prev_obs[1]:
        dense_r += self.cfg.recovery_path_reward

# Recovery success: transition from off-stage to on-stage
if self._was_offstage and not is_offstage:
    dense_r += self.cfg.recovery_success_reward

self._was_offstage = is_offstage

# Landing precision: bonus for landing on main platform vs side platforms vs dying
if not is_offstage and self._prev_obs is not None:
    prev_airborne = self._prev_obs[9] > 0.5  # in_air feature
    cur_grounded = obs[9] < 0.5
    if prev_airborne and cur_grounded:
        dense_r += self.cfg.landing_precision_reward
```

### Recovery Curriculum in Online Training

Modify `train_online.py` to use scenario-based curriculum:

```python
# In the training loop:
for iteration in range(iterations):
    # Phase 1 (iters 1-10): 80% neutral starts, 10% recovery, 10% edge-guard
    # Phase 2 (iters 11-30): 50% neutral, 25% recovery, 25% edge-guard
    # Phase 3 (iters 31+): 30% neutral, 35% recovery, 35% edge-guard
    
    if iteration <= 10:
        weights = {"neutral": 0.8, "recovery": 0.1, "edge_guard": 0.1}
    elif iteration <= 30:
        weights = {"neutral": 0.5, "recovery": 0.25, "edge_guard": 0.25}
    else:
        weights = {"neutral": 0.3, "recovery": 0.35, "edge_guard": 0.35}
    
    # Sample scenario for each episode
    scenario = sample_scenario_weighted(weights)
    obs, info = env.reset(options={"scenario": scenario.name})
```

### Controlled Flight: What the Model Needs to Learn

1. **Variable gravity mastery**: Holding UP reduces fall speed. The model must learn
   when to hold UP (recovering, staying airborne) vs not (fast-falling to land).

2. **Aerial drift**: Left/right during attacks changes direction. The model must
   learn to drift toward/away from opponent while attacking.

3. **Recovery timing**: The uair (up+attack) must be used at the right moment.
   Too early = waste recovery, still falling. Too late = dead.

4. **DI (Directional Influence)**: During hitstun, pressing a direction changes
   knockback trajectory. The model must learn to DI toward stage when hit off-stage.

These skills emerge naturally from scenario-based curriculum + recovery rewards.
The GRU encoder is particularly well-suited for this because it maintains a hidden
state across frames, allowing it to "remember" that recovery was used, that it
was recently hit, etc.

## 5. Implementation Phases

### Phase 1: Performance (1-2 days)
1. Create `src/training/batch_collect.py` - raw Match loop for offline collection
   - Target: 50K+ steps/sec single-threaded
   - Multi-process support via `multiprocessing.Pool`
   - Validate observation/reward parity with Gym-based collection
2. Add `--workers N` flag to `src/collect.py` CLI
3. Benchmark and validate

### Phase 2: Start-State Randomization (1-2 days)
1. Create `src/wrappers/random_start.py` - `RandomStartWrapper`
   - Configurable distribution (uniform, curriculum-weighted, scenario-weighted)
   - `RandomStartConfig` dataclass with curriculum parameters
2. Add scenario category weights to `scenarios.py`
   - `sample_scenario_weighted(weights_dict)` function
3. Add 10+ new recovery/flight training scenarios
4. Integrate `RandomStartWrapper` into `collect.py` and `train_online.py`
5. Add `--random-start` flag to CLI scripts

### Phase 3: Recovery & Flight Training (2-3 days)
1. Add recovery-specific reward terms to `RewardConfig`
   - `recovery_success_reward`, `offstage_urgency_scale`, `recovery_path_reward`
   - `landing_precision_reward`, `flight_control_reward`
2. Implement recovery detection and rewards in `DenseReward.step()`
3. Implement recovery curriculum in `train_online.py`
   - Phase 1: neutral starts (learn basic play)
   - Phase 2: mix in recovery scenarios (learn to recover)
   - Phase 3: mix in edge-guard scenarios (learn to pressure off-stage opponents)
4. Track recovery success rate as training metric
5. Evaluate with and without recovery curriculum

### Phase 4: Validation & Analysis (1-2 days)
1. Collect new training data with random starts
2. Train JEPA + BC on randomized data
3. Compare win rates vs fixed-start trained agents
4. Evaluate recovery success rate in live matches
5. Measure opening diversity (are agents still rushing?)

## 6. Key Insights from Literature

- **Firoiu et al. (2017)**: Self-play curriculum in SSBM started with in-game AI,
  then self-play. Recovery emerges naturally through self-play but requires significant
  training time. Curriculum speedup is essential.

- **Eric Gu (2024) Melee AI**: Multiprocessing.Pool of Dolphin emulators for parallel
  data collection. Human datasets contain recovery examples naturally. For synthetic
  data, we must INJECT recovery scenarios explicitly.

- **Blade & Soul (2022)**: Self-play curriculum with 3 play styles (Aggressive/Balanced/
  Defensive) enforced diversity. Domain randomization of starting states is analogous.

- **The existing scenario system + Match.set_state() gives us everything we need.**
  No engine changes required -- just wrapper and training loop changes.

- **Damage randomization is the single highest-leverage change.** It teaches the model
  the fundamental risk curve of fighting games: at low damage you're safe, at high
  damage you're one hit from death. Without this, models never learn late-game play.
