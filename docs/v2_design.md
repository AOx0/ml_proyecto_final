# V2 Agent Design: Ground-Up Rebuild

## Philosophy

V1 is a 39K-param agent trained on biased data with 18 reward terms, hardcoded
inference biases, and a fragile curriculum. It beats all opponents at 95% but
is fragile -- every improvement attempt regressed something else.

V2 starts from scratch with three principles:

1. **Let the agent discover strategy** -- minimal reward, no hardcoded biases
2. **Learn temporal skills** -- GRU for planning, solo flight pretraining
3. **Continuous exposure** -- train against ALL opponents always, with graduated
   probability instead of phased curriculum

---

## Architecture

```
Input:  obs(53) + opp_id_onehot(5) = 58 dims
         |
  GRU(58, 128, 1 layer) -- hidden state carries temporal context
         |
  Project: 128 -> 64 (latent z)
         |
  +-- PolicyHead: z(64) + opp_id(5) = 69 -> 128 -> 4
  +-- ValueHead:  69 -> 64 -> 1
  +-- AuxHead:    64 -> 64 -> 4 (action prediction, frozen during A2C)

Total: ~90K params
```

### Why GRU, not MLP with frame stacking

- Frame stacking (V2-C alternative) gives velocity/acceleration cues but
  no sequential reasoning. The agent cannot "plan ahead" -- it reacts.
- GRU hidden state accumulates evidence over time: opponent habits, combo
  timing, recovery windows. This is what enables edge-guarding (waiting
  for opponent to reach ledge height before attacking).
- V1 GRU failed because of bad init. V2 solves this with solo pretraining
  (Phase 0) that gives the GRU hidden state meaningful representations
  before ever seeing combat.

### Opponent ID embedding

5-dim one-hot: [Random, Chaser, SmeshBot, QTable-RR, QTable-Smesh, Self]

Wait, that's 6. Let me reconsider. During training we face 5 opponents +
self-play. At inference we need to tell the agent who it's fighting.

Opponent ID is concatenated to the latent before policy/value heads.
This lets the policy learn opponent-specific response patterns in a
single network, rather than V1's single monolithic strategy.

---

## Training Data

### Phase 0: Solo Movement (NEW)

The agent plays alone on the stage. No opponent. Goal: learn movement
mechanics from raw experience.

**What it learns:**
- Running, jumping, jumping from platforms
- Uair (up+attack airborne) = recovery move, sets vy=12.0
- Variable gravity: holding UP = 0.7/frame, not holding = 1.1/frame
- Fast-fall: letting go of UP accelerates descent
- Stage geometry: main platform, side platforms, blast zones
- NOT: combat, attacks, damage, KOs

**How:**
- `SmeshLiteEnv(n_players=1)` or custom single-character match
- Reward: survive (time_alive), stay on stage (penalty for offstage),
  visit all platform locations (exploration bonus)
- Random starting positions (varied x, y, damage)
- ~50K frames, ~15 min of training

This pretraining gives the GRU hidden state meaningful movement
representations. Without it, the GRU starts with random hidden state
and V1 showed that leads to failure.

### Phase 1: Mixed Expert Data (BC)

Collect fresh data from multiple sources:

| Source | Frames | What it teaches | Weight |
|--------|--------|-----------------|--------|
| SmeshBot expert (mirror) | 300K | Approach, combos, neutral | 1.0 |
| Scripted edge-guarder | ~10K | Edge-guard, recovery, ledge play | 5.0 |
| QTableBot trace | ~27K | QTable-specific patterns | 3.0 |
| Random bot (diversity) | ~50K | Diverse states, low-quality | 0.2 |
| **Total** | **~387K** | | |

**Scripted edge-guarder brain** (NEW, `vendor/smeshlite/agents/edge_guard_bot.py`):
- When opponent offstage + high damage + agent grounded: move to nearest
  ledge, attack when at ledge position (|x| > 260)
- When agent offstage: recover (up+attack)
- When opponent on-stage: approach + attack (neutral)
- This brain produces the edge-guard demonstrations that SmeshBot physically
  cannot (barrier_reaction_threshold=200)

The per-source weights ensure edge-guard frames (0.3% of data) contribute
1.5% of the BC gradient instead of 0.15%.

### Phase 2: JEPA Pretraining

Train GRU-based JEPA on mixed data. 50-100 epochs.

```
Encoder: GRU(58, 128) -> Linear(128, 64) = z
Target encoder: EMA of encoder
Predictor: Linear(64+8, 128) -> Linear(128, 128) -> Linear(128, 64) = z'
Aux head: Linear(64, 64) -> Linear(64, 4) = action logits
```

Freeze encoder after pretraining. Only policy/value heads train during A2C.

### Phase 3: BC Policy Training

Train policy head on mixed data with per-source weights. 20 epochs.

### Phase 4: A2C with Continuous Opponent Exposure

This is the key innovation over V1.

**V1 curriculum (phased):**
```
Iter 1-3:  Random Bot only
Iter 4-6:  Chaser Bot only
Iter 7-10: Smesh Bot only
Iter 11-15: QTable-RR only
Iter 16-20: QTable-Smesh only
```
Problem: agent forgets earlier opponents when training on later ones.
Each phase shift is a potential regression point.

**V2 continuous exposure (probability-shifted):**

The agent faces ALL opponents from iteration 1. But the probability of
facing each opponent shifts over training:

```
                Iter 1    Iter 10    Iter 20    Iter 30    Iter 40
Random Bot:      40%       15%        5%         2%         1%
Chaser Bot:     25%       15%       10%         5%         3%
Smesh Bot:      20%       25%       25%        20%        15%
QTable-RR:      10%       20%       25%        20%        15%
QTable-Smesh:    5%       15%       20%        25%        25%
Self-play:       0%       10%       15%        28%        41%
(current best agent)
```

**Why this works:**
1. Early training: mostly easy opponents, agent learns basic fighting
2. Mid training: gradually shifts to harder opponents
3. Late training: mostly self-play + hardest opponents, agent learns
   to counter its own strategies
4. **The agent NEVER stops seeing easy opponents** -- Random Bot is always
   in the rotation, preventing catastrophic forgetting
5. Self-play fraction grows over time, providing increasingly strong
   training partners

**Implementation:** `_sample_opponent()` function that takes the current
iteration and returns a (brain, name, env) tuple based on the probability
table. No manual phase switches.

**Key difference from V1:** V1 used `--opponents "A,B,C,D,E"` which
cycled through opponents equally. V2 uses weighted sampling that
shifts over training. This is a soft curriculum -- easy opponents
dominate early but never disappear.

---

## Reward Design (Minimal)

V1 had 18 reward terms. Most were added to fix specific problems
(edge-guard, chase penalty, recovery, aerial attack) and most failed.

V2 uses **6 terms only**:

```python
RewardConfig(
    damage_dealt_scale=0.1,      # Core: reward for dealing damage
    damage_received_scale=-0.05,  # Core: penalty for taking damage
    ko_reward=1.0,               # Core: big reward for KO
    death_penalty=-1.0,          # Core: big penalty for dying
    time_penalty_scale=0.02,      # Anti-stall: small per-frame cost
    urgency_scale=0.01,           # Anti-stall: growing urgency
)
```

**What we removed and why:**
- `approach_reward/scale` -- the agent should learn when to approach
- `proximity_scale` -- biased toward always approaching (hurt QTable-RR)
- `attack_scale` -- biased toward always attacking (ignored positioning)
- `offstage_penalty` -- learn to avoid offstage via death_penalty
- `aerial_attack_scale` -- biased toward aerial (caused flying exploit)
- `edge_guard_scale` -- learn edge-guard from data, not reward
- `offstage_chase_penalty` -- learn from death/BC, not penalty
- `recovery_*` -- learn from solo pretraining + BC data
- `center_stage_scale` -- positional bias
- `edge_pressure_scale` -- positional bias
- `combo_scale/combo_window` -- temporal bias
- `hitstun_pressure_scale` -- tactical bias
- `landing_precision_reward` -- learn from solo pretraining
- `flight_control_reward` -- learn from solo pretraining

The philosophy: reward the OUTCOME (damage, KO, death), not the
PROCESS (approach, attack, position). Let the agent discover the
process that maximizes outcome reward.

---

## Inference: No Biases

V1 had approach bias (nudge toward opponent when far, attack when close)
and edge-guard bias (override actions when opponent offstage).

V2 has **zero inference biases**. The agent's learned policy is the
policy. If the policy doesn't edge-guard, that's a training problem
(fix the data/reward), not an inference problem (patch with biases).

The only exception: if the agent truly stalls against a passive opponent
and never attacks, we may need a minimal "interact" trigger. But this
should be learned from self-play training (passive opponents appear
naturally in self-play), not hardcoded.

---

## Full Pipeline

```
Phase 0: Solo movement pretraining (15 min)
         |
Phase 1: Data collection (2-3 hours)
         |   - SmeshBot expert (existing data, re-usable)
         |   - Edge-guarder scripted (NEW, ~10K frames)
         |   - QTableBot trace (existing data, re-usable)
         |   - Random bot volume (existing data, re-usable)
         |
Phase 2: JEPA pretraining (2-3 hours CPU)
         |   GRU encoder + target encoder + predictor + aux head
         |
Phase 3: BC policy training (5 min)
         |   Mixed data with per-source weights
         |   Initialize GRU hidden state from solo pretraining
         |
Phase 4: A2C continuous exposure (1-2 hours CPU)
         |   Probability-shifted opponent sampling
         |   Self-play with growing fraction
         |   BC regularization on mixed data (weight=0.3)
         |   NO inference biases, NO selective BC
         |
         v
      V2 Agent (~90K params, GRU, opponent-aware)
```

Total wall time: ~5-8 hours on CPU

---

## What About the Old Best Agent?

`checkpoints/best_all_opp.pt` (V1, 95% win rate) becomes an OPPONENT
in V2's training. It appears in the self-play rotation starting at
iteration 10 with growing probability.

This means V2's agent trains against V1's best from the start. If V2
can beat V1 in self-play, it's by definition better.

But V2 does NOT warm-start from V1's weights. Fresh random init.

---

## Implementation Steps (Ordered)

1. `vendor/smeshlite/agents/edge_guard_bot.py` -- scripted brain
2. `src/agents/gru_brain.py` -- GRU-based inference brain (replaces JEPABrain)
3. `src/models/gru_jepa.py` -- GRU-based JEPA model
4. `src/training/train_solo.py` -- Phase 0 solo movement pretraining
5. `src/wrappers/__init__.py` -- strip RewardConfig to 6 fields
6. `src/training/train_online.py` -- rewrite with:
   - Probability-shifted opponent sampling
   - Self-play with growing fraction
   - Per-source BC weights
   - GRU policy support
   - Remove all V1 cruft (selective BC, edge-guard bias, etc.)
7. Data collection script for edge-guarder
8. Full end-to-end training run
