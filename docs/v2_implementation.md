# V2 Implementation Plan

## Concrete Steps, In Order

### Step 1: Scripted Edge-Guard Bot (`vendor/smeshlite/agents/edge_guard_bot.py`)

Already validated above. ~50 lines. Register in brain registry.

### Step 2: Collect V2 Mixed Training Data

Run `src/collect.py` with `--expert "Edge Guard"` + `--scenario edge_guard_pressure`
for ~200 short episodes (~30K frames, ~2400 edge-guard frames near ledge).

Then merge with existing SmeshBot mirror data (300K) and QTableBot data (27K)
into `data/v2_mixed.h5` with per-source `bc_weights`.

### Step 3: Strip RewardConfig to 6 Fields

Edit `src/wrappers/__init__.py`:
- Keep: damage_dealt, damage_received, ko_reward, death_penalty, time_penalty, urgency
- Remove all other 12 fields
- Remove all associated logic from DenseReward
- This is a clean break -- no backwards compatibility needed

### Step 4: GRU JEPA Model (`src/models/gru_jepa.py`)

New file. GRU encoder + target encoder (EMA) + predictor + aux head.
Same API as SmeshJEPA but with GRU backbone.

```
Encoder:  GRU(58, 128) -> Linear(128, 64) -> z
Target:   EMA copy of encoder
Predictor: Linear(64+8, 128) -> Linear(128, 128) -> Linear(128, 64)
AuxHead:  Linear(64, 64) -> Linear(64, 4)
```

### Step 5: GRU Inference Brain (`src/agents/gru_brain.py`)

Like JEPABrain but GRU-based. No inference biases. Opponent ID one-hot
concatenated to latent before policy head.

### Step 6: Solo Movement Pretraining (`src/training/train_solo.py`)

New training script. Agent plays alone (P1 is passive/does nothing).
Reward: stay alive + visit diverse platform positions.
Random starting positions. ~50K frames.
Purpose: initialize GRU hidden state with meaningful movement representations.

### Step 7: Probability-Shifted Opponent Sampling

Rewrite `src/training/train_online.py` opponent selection:

```python
def _sample_opponent(iteration, total_iterations, opp_pool):
    """Sample opponent with probability that shifts over training."""
    t = iteration / total_iterations  # 0.0 to 1.0
    
    probs = {
        "Random Bot":     max(0.02, 0.40 * (1 - t)),
        "Chaser Bot":     max(0.03, 0.25 * (1 - t * 0.7)),
        "Smesh Bot":      0.15 + 0.10 * t,
        "QTable-RR":      0.05 + 0.15 * t,
        "QTable-Smesh":   0.02 + 0.20 * t,
        "Self-play":      min(0.41, 0.00 + 0.10 * t + 0.28 * t**2),
    }
    # Normalize
    total = sum(probs.values())
    probs = {k: v/total for k, v in probs.items()}
    
    return random.choices(list(probs.keys()), weights=list(probs.values()))[0]
```

The agent faces ALL opponents from iteration 1. Easy opponents
dominate early but never vanish. Self-play grows quadratically.

### Step 8: Opponent ID Embedding

Add 6-dim one-hot to model input:
[Random, Chaser, Smesh, QTable-RR, QTable-Smesh, Self]

At inference time, the caller provides the opponent ID.
In training, it's determined by which opponent was sampled.

### Step 9: Remove V1 Cruft from train_online.py

- Remove: --selective-bc, --edge-guard-bias, --edge-guard, 
  --offstage-chase-penalty, --recovery-success, --offstage-urgency,
  --recovery-path, --landing-precision, --flight-control,
  --proximity, --attack-reward, --offstage-penalty, --aerial-attack
- Remove: _apply_edge_guard_bias()
- Remove: approach bias in PolicyWrapper
- Keep: --time-penalty, --urgency, --no-damage-penalty, --bc-reg-weight,
  --bc-reg-data, --self-play (absorbed into probability table)
- Add: --opponent-probability-schedule (linear/quadratic/custom)

### Step 10: Full End-to-End Training Run

```
1. Solo pretraining:  ~15 min
2. JEPA pretraining:  ~3 hours (GRU, 100 epochs)
3. BC policy training: ~10 min
4. A2C continuous:     ~1-2 hours (30-40 iterations)
```

Total: ~5 hours CPU

### Step 11: Evaluate

50 matches vs each opponent, 3-stock. Compare:
- V2 (fresh) vs V1 (best_all_opp.pt)
- V2 should learn edge-guarding from data (not biases)
- V2 should handle all opponents via opponent ID embedding
- V2 should be more robust (GRU temporal reasoning)

---

## What V2 Does NOT Have (Deliberately)

- No inference biases (no approach bias, no edge-guard bias)
- No selective BC (no per-frame weighting hack)
- No 18-term reward (6 terms only)
- No warm-start from V1 checkpoints
- No phased curriculum (continuous probability-shifted exposure)
- No C-JEPA / TD-JEPA (keep it simple, add later if needed)
- No MPC (policy gradient first, MPC as future add-on)
