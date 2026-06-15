"""Solo movement pretraining (Phase 0 of V2 training).

The agent plays alone on the stage with no opponent. It learns:
- Running, jumping, jumping from platforms
- Uair (up+attack airborne) = recovery move (vy=12.0 boost)
- Variable gravity: holding UP = 0.7/frame, not holding = 1.1/frame
- Fast-fall: letting go of UP accelerates descent
- Stage geometry: platforms, blast zones
- NOT: combat, attacks, damage, KOs

This pretraining initializes the GRU hidden state with meaningful
movement representations before any combat training.

Usage:
  PYTHONPATH=vendor/smeshlite:. .venv/bin/python src/training/train_solo.py \
      --steps 50000 --output checkpoints/solo_pretrain.pt

Takes ~5-10 minutes on CPU.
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "vendor", "smeshlite"))

from smeshlite.env import SmeshLiteEnv
from smeshlite.core.brain import ExternalBrain, InputState
from src.models.jepa import SmeshEncoder


class SoloMovementPolicy(nn.Module):
    """Simple policy for solo movement pretraining.

    Encoder: GRU(58, 128) -> Linear(128, 64) = z
    Policy: z(64) -> 64 -> 4 (left, right, up, attack for movement)
    """
    def __init__(self, obs_dim=53, hidden_dim=128, latent_dim=64):
        super().__init__()
        self.encoder = SmeshEncoder(obs_dim, latent_dim, hidden_dim, mode="gru")
        self.policy = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.GELU(),
            nn.Linear(64, 4),
        )

    def forward(self, obs, hidden=None):
        z, hidden = self.encoder(obs, hidden)
        logits = self.policy(z)
        return logits, hidden


class SoloEnv:
    """Lightweight solo movement environment.

    Wraps SmeshLiteEnv with no opponent (opponent stands at center doing nothing).
    Rewards:
    - stay_on_platform: +0.01 per frame on stage
    - explore: +0.005 per frame where |self_x| > 50 (away from center)
    - survive: +0.01 per frame alive
    - offstage_penalty: -0.1 when offstage
    - uair_bonus: +0.02 when using uair (up+attack airborne) while offstage
    """

    def __init__(self, stocks=5, max_frames=3600):
        self.env = SmeshLiteEnv(obs_mode="full", action_mode="single", stocks=stocks)
        self.max_frames = max_frames
        self._prev_x = 0.0

    def reset(self):
        obs, info = self.env.reset()
        # Set P1 to passive (does nothing)
        from smeshlite.core.brain_registry import discover_brains
        brains = discover_brains()
        if "Passive Bot" in brains:
            self.env.unwrapped.match.characters[1].set_brain(brains["Passive Bot"].cls())
        self._prev_x = obs[0]
        return obs

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        
        # Solo reward (override env reward)
        solo_reward = 0.0
        
        self_x = obs[0]
        self_y = obs[1]
        self_air = obs[9]
        self_dmg = obs[4]
        
        # Stay on platform
        if abs(self_x) < 340 and abs(self_y - 68) < 100 and not self_air:
            solo_reward += 0.01
        
        # Explore (encourage moving away from center)
        if abs(self_x) > 50:
            solo_reward += 0.005
        
        # Survive
        if not term:
            solo_reward += 0.01
        
        # Offstage penalty
        if abs(self_x) > 340 or self_y > 200 or self_y < -200:
            solo_reward -= 0.1
        
        # Uair bonus (up+attack while offstage = recovery)
        is_uair = bool(action[2]) and bool(action[3]) and self_air
        if is_uair and (abs(self_x) > 300 or self_y > 100):
            solo_reward += 0.02
        
        # Movement reward (encourage velocity changes = active control)
        dx = abs(self_x - self._prev_x)
        if dx > 0.5:
            solo_reward += 0.002
        self._prev_x = self_x
        
        return obs, solo_reward, term, trunc, info

    def close(self):
        self.env.close()


# ctx:annotate train_solo
def train_solo(
    steps: int = 50_000,
    hidden_dim: int = 128,
    latent_dim: int = 64,
    lr: float = 3e-4,
    gamma: float = 0.99,
    output: str = "checkpoints/solo_pretrain.pt",
    device: str = "cpu",
):
    """Train solo movement policy using REINFORCE."""
    print(f"=== Solo Movement Pretraining ===")
    print(f"  Steps: {steps}, hidden={hidden_dim}, latent={latent_dim}, lr={lr}")
    
    policy = SoloMovementPolicy(obs_dim=53, hidden_dim=hidden_dim, latent_dim=latent_dim).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    
    env = SoloEnv(stocks=5, max_frames=3600)
    
    obs = env.reset()
    hidden = None
    episode_rewards = []
    episode_log_probs = []
    episode_count = 0
    total_steps = 0
    all_returns = []
    t_start = time.time()

    while total_steps < steps:
        obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(device)
        
        logits, hidden = policy(obs_tensor, hidden)
        probs = F.softmax(logits, dim=-1).squeeze(0)
        
        # Sample action from each button independently (Bernoulli)
        # Actually for 4 binary buttons, use sigmoid
        action_probs = torch.sigmoid(logits.squeeze(0))
        dist = torch.distributions.Bernoulli(action_probs)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum()
        
        action_np = action.cpu().numpy().astype(np.int8)
        obs, reward, term, trunc, info = env.step(action_np)
        
        episode_rewards.append(reward)
        episode_log_probs.append(log_prob)
        total_steps += 1
        
        if term or trunc:
            # Compute returns
            returns = []
            G = 0
            for r in reversed(episode_rewards):
                G = r + gamma * G
                returns.insert(0, G)
            returns = torch.tensor(returns, dtype=torch.float32).to(device)
            if len(returns) > 1:
                returns = (returns - returns.mean()) / (returns.std() + 1e-8)
            
            # REINFORCE loss
            log_probs = torch.stack(episode_log_probs)
            loss = -(log_probs * returns).sum()
            
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            
            all_returns.append(sum(episode_rewards))
            episode_count += 1
            
            # Reset
            episode_rewards = []
            episode_log_probs = []
            hidden = None
            obs = env.reset()
            
            if episode_count % 50 == 0:
                avg_ret = np.mean(all_returns[-50:]) if len(all_returns) >= 50 else np.mean(all_returns)
                elapsed = time.time() - t_start
                print(f"  Step {total_steps:>7,}/{steps:,}  "
                      f"ep={episode_count}  "
                      f"avg_return={avg_ret:.2f}  "
                      f"elapsed={elapsed:.0f}s")

    env.close()
    elapsed = time.time() - t_start
    
    # Save encoder weights (we only need the encoder for transfer)
    torch.save({
        "encoder_state_dict": policy.encoder.state_dict(),
        "hidden_dim": hidden_dim,
        "latent_dim": latent_dim,
        "obs_dim": 53,
        "encoder_mode": "gru",
        "total_steps": total_steps,
        "episodes": episode_count,
        "avg_return": float(np.mean(all_returns[-100:])) if len(all_returns) >= 100 else 0.0,
    }, output)
    
    print(f"\nDone! {total_steps:,} steps, {episode_count} episodes in {elapsed:.0f}s")
    print(f"  Avg return (last 100): {np.mean(all_returns[-100:]):.2f}")
    print(f"  Saved encoder to: {output}")


def main():
    parser = argparse.ArgumentParser(description="Solo movement pretraining for V2 agent")
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--output", default="checkpoints/solo_pretrain.pt")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    train_solo(
        steps=args.steps,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        lr=args.lr,
        gamma=args.gamma,
        output=args.output,
        device=args.device,
    )


if __name__ == "__main__":
    main()
