#!/usr/bin/env python3
"""V2 Training Pipeline: from scratch to final agent.

Phases:
  0. Solo movement pretraining (GRU learns movement)
  1. JEPA pretraining on v2_mixed_mirror data
  2. BC policy training with balanced BCE
  3. A2C with probability-shifted curriculum, stripped reward

Usage:
  PYTHONPATH=vendor/smeshlite:. .venv/bin/python scripts/train_v2.py \
      --data data/v2_mixed_mirror.h5 \
      --solo-steps 50000 \
      --jepa-epochs 50 \
      --bc-epochs 20 \
      --a2c-iters 30 \
      --output checkpoints/v2_agent.pt
"""
from __future__ import annotations

import argparse
import sys
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "vendor", "smeshlite"))

from smeshlite.env import SmeshLiteEnv
from smeshlite.core.brain_registry import discover_brains
from src.models.jepa import SmeshJEPA, SmeshEncoder
from src.models.dataset import SmeshTrajectoryDataset
from src.models.losses import balanced_bce_with_logits
from src.training.train_policy import PolicyHead
from src.wrappers import DenseReward, RewardConfig


# ---------------------------------------------------------------------------
# Phase 0: Solo movement pretraining
# ---------------------------------------------------------------------------

def train_solo(steps=50_000, hidden_dim=128, latent_dim=64, lr=3e-4, device="cpu", output="checkpoints/v2_solo.pt"):
    """Pretrain GRU encoder with solo movement REINFORCE."""
    print(f"\n{'='*60}")
    print(f"PHASE 0: Solo Movement Pretraining ({steps:,} steps)")
    print(f"{'='*60}")
    
    from src.training.train_solo import SoloEnv, SoloMovementPolicy
    from src.training.train_solo import train_solo as _train_solo
    _train_solo(steps=steps, hidden_dim=hidden_dim, latent_dim=latent_dim, lr=lr, output=output, device=device)
    return output


# ---------------------------------------------------------------------------
# Phase 1: JEPA pretraining
# ---------------------------------------------------------------------------

def train_jepa(data_path, epochs=50, batch_size=64, seq_len=32, stride=4,
               hidden_dim=128, latent_dim=64, lr=3e-4, aux_weight=1.0,
               device="cpu", output="checkpoints/v2_jepa.pt",
               solo_checkpoint=None):
    """Pretrain JEPA model on v2 mixed data."""
    print(f"\n{'='*60}")
    print(f"PHASE 1: JEPA Pretraining ({epochs} epochs)")
    print(f"{'='*60}")
    
    dataset = SmeshTrajectoryDataset(
        data_path, seq_len=seq_len, stride=stride, action_dim=8,
        bc_target="applied_actions", bc_player=0,
    )
    print(f"  Dataset: {len(dataset)} sequences, obs_dim={dataset.obs_dim}")
    
    obs_dim = dataset.obs_dim
    
    model = SmeshJEPA(
        obs_dim=obs_dim, latent_dim=latent_dim, hidden_dim=hidden_dim,
        encoder_mode="gru", aux_weight=aux_weight, aux_dim=4,
    ).to(device)
    
    # Warm-start encoder from solo pretraining
    if solo_checkpoint and os.path.exists(solo_checkpoint):
        solo_ckpt = torch.load(solo_checkpoint, map_location=device, weights_only=False)
        enc_state = solo_ckpt.get("encoder_state_dict", {})
        if enc_state:
            model.encoder.load_state_dict(enc_state, strict=False)
            model.target_encoder.load_state_dict(enc_state, strict=False)
            print(f"  Warm-started encoder from solo pretraining")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    
    t0 = time.time()
    for epoch in range(epochs):
        epoch_loss = 0.0
        epoch_pred = 0.0
        epoch_aux = 0.0
        n_batches = 0
        
        for batch in loader:
            obs_seq = batch["obs_seq"].to(device)
            actions = batch["actions"].to(device)
            
            result = model(obs_seq, actions)
            loss = result["loss"]
            
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            # EMA update target encoder
            with torch.no_grad():
                for p, tp in zip(model.encoder.parameters(), model.target_encoder.parameters()):
                    tp.data.mul_(model.ema_momentum).add_(p.data, alpha=1 - model.ema_momentum)
            
            epoch_loss += loss.item()
            epoch_pred += result.get("pred_loss", 0.0)
            epoch_aux += result.get("aux_loss", 0.0)
            n_batches += 1
        
        avg_loss = epoch_loss / max(n_batches, 1)
        avg_pred = epoch_pred / max(n_batches, 1)
        avg_aux = epoch_aux / max(n_batches, 1)
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            elapsed = time.time() - t0
            print(f"  Epoch {epoch+1:>3}/{epochs}  loss={avg_loss:.4f}  pred={avg_pred:.4f}  aux={avg_aux:.4f}  t={elapsed:.0f}s")
    
    # Save
    torch.save({
        "encoder_state_dict": model.encoder.state_dict(),
        "target_encoder_state_dict": model.target_encoder.state_dict(),
        "predictor_state_dict": model.predictor.state_dict(),
        "aux_head_state_dict": model.aux_head.state_dict() if model.aux_head else None,
        "obs_dim": obs_dim,
        "latent_dim": latent_dim,
        "hidden_dim": hidden_dim,
        "encoder_mode": "gru",
        "obs_mean": dataset.obs_mean,
        "obs_std": dataset.obs_std,
        "epochs": epochs,
    }, output)
    
    elapsed = time.time() - t0
    print(f"  Saved: {output} ({elapsed:.0f}s)")
    return output


# ---------------------------------------------------------------------------
# Phase 2: BC policy training with balanced BCE
# ---------------------------------------------------------------------------

def train_bc(jepa_checkpoint, data_path, epochs=20, batch_size=256,
             lr=1e-3, device="cpu", output="checkpoints/v2_bc.pt"):
    """Train policy head on BC data with balanced BCE loss."""
    print(f"\n{'='*60}")
    print(f"PHASE 2: BC Policy Training ({epochs} epochs)")
    print(f"{'='*60}")
    
    jepa_ckpt = torch.load(jepa_checkpoint, map_location=device, weights_only=False)
    obs_dim = jepa_ckpt["obs_dim"]
    latent_dim = jepa_ckpt["latent_dim"]
    hidden_dim = jepa_ckpt["hidden_dim"]
    
    # Build and freeze encoder
    encoder = SmeshEncoder(obs_dim, latent_dim, hidden_dim, mode="gru").to(device)
    encoder.load_state_dict(jepa_ckpt["encoder_state_dict"])
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False
    
    # Build policy head
    policy = PolicyHead(latent_dim).to(device)
    
    # Load BC data
    dataset = SmeshTrajectoryDataset(
        data_path, seq_len=1, stride=1, action_dim=8,
        bc_target="applied_actions", bc_player=0,
    )
    print(f"  Dataset: {len(dataset)} samples, obs_dim={dataset.obs_dim}")
    
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    
    t0 = time.time()
    for epoch in range(epochs):
        epoch_loss = 0.0
        epoch_acc = 0.0
        n_batches = 0
        
        for batch in loader:
            obs = batch["obs_seq"].squeeze(1).to(device)  # (B, obs_dim)
            bc_target = batch["bc_actions"].squeeze(1).to(device)  # (B, 4)
            
            with torch.no_grad():
                z, _ = encoder(obs)
            
            logits = policy(z)
            
            # Balanced BCE (fixes class imbalance in attack button)
            loss = balanced_bce_with_logits(logits, bc_target)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Compute accuracy
            preds = (logits > 0).float()
            acc = (preds == bc_target).float().mean()
            
            epoch_loss += loss.item()
            epoch_acc += acc.item()
            n_batches += 1
        
        avg_loss = epoch_loss / max(n_batches, 1)
        avg_acc = epoch_acc / max(n_batches, 1)
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            elapsed = time.time() - t0
            print(f"  Epoch {epoch+1:>3}/{epochs}  loss={avg_loss:.4f}  acc={avg_acc:.3f}  t={elapsed:.0f}s")
    
    # Save
    torch.save({
        "encoder_state_dict": encoder.state_dict(),
        "policy_head_state_dict": policy.state_dict(),
        "obs_dim": obs_dim,
        "latent_dim": latent_dim,
        "hidden_dim": hidden_dim,
        "encoder_mode": "gru",
        "obs_mean": jepa_ckpt["obs_mean"],
        "obs_std": jepa_ckpt["obs_std"],
        "bc_accuracy": avg_acc,
    }, output)
    
    elapsed = time.time() - t0
    print(f"  Saved: {output} (acc={avg_acc:.3f}, {elapsed:.0f}s)")
    return output


# ---------------------------------------------------------------------------
# Phase 3: A2C with probability-shifted curriculum
# ---------------------------------------------------------------------------

# Probability schedule: at fraction t through training, sample from this distribution
# Over time: easy opponents fade, hard opponents + self-play grow
OPPONENT_SCHEDULE = {
    # name:           (t=0.0,  t=0.3,  t=0.6,  t=1.0)
    "Random Bot":     (0.40,   0.10,   0.02,   0.01),
    "Chaser Bot":    (0.25,   0.10,   0.05,   0.02),
    "Smesh Bot":     (0.20,   0.30,   0.25,   0.20),
    "Q-Table Bot":   (0.10,   0.25,   0.25,   0.20),
    "Self":          (0.05,   0.25,   0.43,   0.57),
}

def _sample_opponent(iteration, total_iterations, opp_brains):
    """Sample opponent with probability that shifts over training."""
    t = iteration / max(total_iterations, 1)
    
    # Interpolate schedule
    probs = {}
    for name, schedule in OPPONENT_SCHEDULE.items():
        # Linear interpolation between schedule points
        if t <= 0.3:
            p = schedule[0] + (schedule[1] - schedule[0]) * (t / 0.3)
        elif t <= 0.6:
            p = schedule[1] + (schedule[2] - schedule[1]) * ((t - 0.3) / 0.3)
        else:
            p = schedule[2] + (schedule[3] - schedule[2]) * ((t - 0.6) / 0.4)
        probs[name] = max(0.0, p)
    
    # Only include opponents we have
    available = {}
    for name, brain_spec in opp_brains:
        if name in probs:
            available[name] = probs[name]
    
    # If self-play not available, redistribute
    if "Self" not in available and "Self" in probs:
        remaining = probs["Self"]
        for name in available:
            available[name] += remaining / len(available)
    
    # Normalize
    total = sum(available.values())
    if total == 0:
        return opp_brains[0]
    available = {k: v / total for k, v in available.items()}
    
    names = list(available.keys())
    weights = [available[n] for n in names]
    chosen = np.random.choice(names, p=weights)
    
    for name, spec in opp_brains:
        if name == chosen:
            return (name, spec)
    return opp_brains[0]


# V2 minimal reward config
V2_REWARD = RewardConfig(
    damage_dealt_scale=0.1,
    damage_received_scale=-0.05,
    ko_reward=1.0,
    death_penalty=-1.0,
    time_penalty_scale=0.02,
    urgency_scale=0.01,
)


def train_a2c(bc_checkpoint, data_path, n_iters=30, episodes_per_iter=8,
              lr=1e-3, bc_reg_weight=0.3, device="cpu",
              output="checkpoints/v2_agent.pt"):
    """A2C training with probability-shifted curriculum."""
    print(f"\n{'='*60}")
    print(f"PHASE 3: A2C Training ({n_iters} iterations)")
    print(f"{'='*60}")
    
    brains = discover_brains()
    
    # Build opponent pool
    opp_brains = []
    for name in ["Random Bot", "Chaser Bot", "Smesh Bot", "Q-Table Bot"]:
        if name in brains:
            opp_brains.append((name, name))  # (display_name, brain_name_for_env)
    
    if not opp_brains:
        print("  ERROR: No opponents found!")
        return
    
    print(f"  Opponents: {[n for n, _ in opp_brains]}")
    
    # Load model
    bc_ckpt = torch.load(bc_checkpoint, map_location=device, weights_only=False)
    obs_dim = bc_ckpt["obs_dim"]
    latent_dim = bc_ckpt["latent_dim"]
    hidden_dim = bc_ckpt["hidden_dim"]
    obs_mean = bc_ckpt["obs_mean"]
    obs_std = bc_ckpt["obs_std"]
    
    encoder = SmeshEncoder(obs_dim, latent_dim, hidden_dim, mode="gru").to(device)
    encoder.load_state_dict(bc_ckpt["encoder_state_dict"])
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False
    
    policy = PolicyHead(latent_dim).to(device)
    policy.load_state_dict(bc_ckpt["policy_head_state_dict"])
    
    value_head = nn.Sequential(
        nn.Linear(latent_dim, 64), nn.ReLU(), nn.Linear(64, 1)
    ).to(device)
    
    optimizer = torch.optim.Adam(
        list(policy.parameters()) + list(value_head.parameters()), lr=lr
    )
    
    # BC regularization data
    bc_dataset = SmeshTrajectoryDataset(
        data_path, seq_len=1, stride=4, action_dim=8,
        bc_target="applied_actions", bc_player=0,
    )
    bc_loader = torch.utils.data.DataLoader(bc_dataset, batch_size=256, shuffle=True, num_workers=0)
    bc_iter = iter(bc_loader)
    
    # Self-play brain (reuses current policy)
    from src.agents.gru_brain import GRUBrain
    self_play_ckpt = None  # Will save/update each iteration
    
    t0 = time.time()
    best_win_rate = 0.0
    
    for it in range(n_iters):
        # Sample opponent for this iteration
        opp_name, opp_spec = _sample_opponent(it, n_iters, opp_brains)
        
        is_self_play = (opp_name == "Self")
        
        # Build env
        if is_self_play and os.path.exists(output):
            # Use current best as opponent
            opp_brain = GRUBrain(output)
        else:
            opp_brain = opp_spec  # brain name string for SmeshLiteEnv
        
        env = SmeshLiteEnv(obs_mode="full", action_mode="single", opponent_brain=opp_brain, stocks=3)
        env = DenseReward(env, cfg=V2_REWARD)
        
        # Collect episodes
        all_obs = []
        all_actions = []
        all_rewards = []
        all_values = []
        all_log_probs = []
        
        for ep in range(episodes_per_iter):
            obs, info = env.reset()
            ep_obs = []
            ep_actions = []
            ep_rewards = []
            ep_values = []
            ep_log_probs = []
            hidden = None
            
            for step in range(3600):
                obs_tensor = (torch.from_numpy(obs).float().unsqueeze(0).to(device) - 
                              torch.from_numpy(obs_mean).float().to(device)) / (torch.from_numpy(obs_std).float().to(device) + 1e-8)
                
                with torch.no_grad():
                    z, hidden = encoder(obs_tensor, hidden)
                
                logits = policy(z).squeeze(0)
                probs = torch.sigmoid(logits)
                dist = torch.distributions.Bernoulli(probs)
                action = dist.sample()
                log_prob = dist.log_prob(action).sum()
                value = value_head(z).squeeze()
                
                action_np = action.cpu().numpy().astype(np.int8)
                obs, reward, term, trunc, info = env.step(action_np)
                
                ep_obs.append(obs.copy())
                ep_actions.append(action)
                ep_rewards.append(reward)
                ep_values.append(value.item())
                ep_log_probs.append(log_prob)
                
                if term or trunc:
                    break
            
            all_obs.append(np.array(ep_obs))
            all_actions.append(torch.stack(ep_actions))
            all_rewards.append(ep_rewards)
            all_values.append(ep_values)
            all_log_probs.append(torch.stack(ep_log_probs))
        
        env.close()
        
        # Compute advantages and losses
        policy_loss = 0.0
        value_loss = 0.0
        entropy_bonus = 0.0
        
        for ep_rewards, ep_values, ep_log_probs in zip(all_rewards, all_values, all_log_probs):
            if len(ep_rewards) == 0:
                continue
            
            # Compute returns (discounted)
            returns = []
            G = 0.0
            for r in reversed(ep_rewards):
                G = r + 0.99 * G
                returns.insert(0, G)
            returns = torch.tensor(returns, dtype=torch.float32).to(device)
            
            values = torch.tensor(ep_values, dtype=torch.float32).to(device)
            advantages = returns - values
            
            if len(advantages) > 1:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            
            policy_loss -= (ep_log_probs * advantages.detach()).sum()
            
            # Value loss
            value_preds = []
            for obs_arr in all_obs:
                pass  # We already have values from collection
            value_loss += F.mse_loss(values, returns.detach())
            
            # Entropy
            if len(ep_log_probs) > 0:
                with torch.no_grad():
                    entropy_bonus += -ep_log_probs.mean().item() * 0.01
        
        # BC regularization
        bc_loss = 0.0
        if bc_reg_weight > 0:
            try:
                bc_batch = next(bc_iter)
            except StopIteration:
                bc_iter = iter(bc_loader)
                bc_batch = next(bc_iter)
            
            bc_obs = bc_batch["obs_seq"].squeeze(1).to(device)
            bc_target = bc_batch["bc_actions"].squeeze(1).to(device)
            
            with torch.no_grad():
                bc_z, _ = encoder(bc_obs)
            
            bc_logits = policy(bc_z)
            bc_loss = balanced_bce_with_logits(bc_logits, bc_target)
        
        # Total loss
        total_loss = (
            policy_loss / max(episodes_per_iter, 1) +
            0.5 * value_loss / max(episodes_per_iter, 1) +
            bc_reg_weight * bc_loss -
            0.01 * entropy_bonus
        )
        
        optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(list(policy.parameters()) + list(value_head.parameters()), 1.0)
        optimizer.step()
        
        # Evaluate every 5 iterations
        if (it + 1) % 5 == 0 or it == 0:
            eval_results = {}
            for eval_name in ["Smesh Bot", "Q-Table Bot"]:
                if eval_name not in brains:
                    continue
                eval_env = SmeshLiteEnv(obs_mode="full", action_mode="single", opponent_brain=eval_name, stocks=3)
                
                wins = 0
                for _ in range(10):
                    obs, info = eval_env.reset()
                    hidden = None
                    for step in range(7200):
                        obs_t = (torch.from_numpy(obs).float().unsqueeze(0).to(device) - 
                                 torch.from_numpy(obs_mean).float().to(device)) / (torch.from_numpy(obs_std).float().to(device) + 1e-8)
                        with torch.no_grad():
                            z, hidden = encoder(obs_t, hidden)
                            logits = policy(z).squeeze(0)
                        action = (logits > 0).cpu().numpy().astype(np.int8)
                        obs, _, term, trunc, info = eval_env.step(action)
                        if term or trunc:
                            break
                    winner = info.get("winner")
                    if winner == 0:
                        wins += 1
                eval_env.close()
                eval_results[eval_name] = wins
            
            elapsed = time.time() - t0
            eval_str = "  ".join(f"{k}={v}/10" for k, v in eval_results.items())
            print(f"  Iter {it+1:>3}/{n_iters}  opp={opp_name:<12}  {eval_str}  t={elapsed:.0f}s")
            
            # Save best
            total_wins = sum(eval_results.values())
            if total_wins > best_win_rate:
                best_win_rate = total_wins
                torch.save({
                    "encoder_state_dict": encoder.state_dict(),
                    "policy_head_state_dict": policy.state_dict(),
                    "value_head_state_dict": value_head.state_dict(),
                    "obs_dim": obs_dim,
                    "latent_dim": latent_dim,
                    "hidden_dim": hidden_dim,
                    "encoder_mode": "gru",
                    "obs_mean": obs_mean,
                    "obs_std": obs_std,
                    "iteration": it,
                    "algorithm": "v2_a2c",
                    "win_rates": eval_results,
                }, output)
    
    elapsed = time.time() - t0
    print(f"\n  Best win rate: {best_win_rate}/20")
    print(f"  Saved best to: {output}")
    print(f"  Total time: {elapsed:.0f}s")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="V2 training pipeline")
    parser.add_argument("--data", default="data/v2_mixed_mirror.h5")
    parser.add_argument("--output", default="checkpoints/v2_agent.pt")
    
    # Phase 0: Solo
    parser.add_argument("--solo-steps", type=int, default=50_000)
    parser.add_argument("--skip-solo", action="store_true")
    
    # Phase 1: JEPA
    parser.add_argument("--jepa-epochs", type=int, default=50)
    parser.add_argument("--jepa-lr", type=float, default=3e-4)
    parser.add_argument("--jepa-aux-weight", type=float, default=1.0)
    parser.add_argument("--skip-jepa", action="store_true")
    
    # Phase 2: BC
    parser.add_argument("--bc-epochs", type=int, default=20)
    parser.add_argument("--bc-lr", type=float, default=1e-3)
    parser.add_argument("--skip-bc", action="store_true")
    
    # Phase 3: A2C
    parser.add_argument("--a2c-iters", type=int, default=30)
    parser.add_argument("--a2c-lr", type=float, default=1e-3)
    parser.add_argument("--a2c-episodes", type=int, default=8)
    parser.add_argument("--bc-reg-weight", type=float, default=0.3)
    parser.add_argument("--skip-a2c", action="store_true")
    
    # General
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=64)
    
    args = parser.parse_args()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    
    base = Path(args.output).stem  # e.g. "v2_agent"
    d = Path(args.output).parent
    
    # Phase 0
    if not args.skip_solo:
        solo_ckpt = str(d / f"{base}_solo.pt")
        train_solo(
            steps=args.solo_steps, hidden_dim=args.hidden_dim, latent_dim=args.latent_dim,
            device=args.device, output=solo_ckpt,
        )
    else:
        solo_ckpt = None
    
    # Phase 1
    if not args.skip_jepa:
        jepa_ckpt = str(d / f"{base}_jepa.pt")
        train_jepa(
            data_path=args.data, epochs=args.jepa_epochs, hidden_dim=args.hidden_dim,
            latent_dim=args.latent_dim, lr=args.jepa_lr, aux_weight=args.jepa_aux_weight,
            device=args.device, output=jepa_ckpt, solo_checkpoint=solo_ckpt,
        )
    else:
        jepa_ckpt = None
    
    # Phase 2
    if not args.skip_bc:
        # Use JEPA checkpoint if available, else solo checkpoint
        bc_src = jepa_ckpt or solo_ckpt
        bc_ckpt = str(d / f"{base}_bc.pt")
        train_bc(
            jepa_checkpoint=bc_src, data_path=args.data,
            epochs=args.bc_epochs, lr=args.bc_lr,
            device=args.device, output=bc_ckpt,
        )
    else:
        bc_ckpt = None
    
    # Phase 3
    if not args.skip_a2c:
        a2c_src = bc_ckpt or jepa_ckpt or solo_ckpt
        train_a2c(
            bc_checkpoint=a2c_src, data_path=args.data,
            n_iters=args.a2c_iters, episodes_per_iter=args.a2c_episodes,
            lr=args.a2c_lr, bc_reg_weight=args.bc_reg_weight,
            device=args.device, output=args.output,
        )
    
    print(f"\n{'='*60}")
    print(f"DONE. Final checkpoint: {args.output}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
