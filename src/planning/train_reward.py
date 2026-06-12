"""
Train reward and value heads on JEPA latent space.

Uses offline trajectories WITH dense reward annotations to train:
  1. RewardHead: z -> predicted immediate reward
  2. ValueHeadLatent: z -> predicted discounted return (TD target)

These heads enable latent MPC planning: the planner rolls out
action sequences in latent space and scores them by predicted
cumulative reward + terminal value.

Usage:
    # First collect reward data
    python -m src.planning.collect_reward --n-episodes 100 --output data/reward_data_smesh.h5

    # Then train the heads
    python -m src.planning.train_reward \
        --jepa checkpoints/jepa_aux_best.pt \
        --data data/reward_data_smesh.h5 \
        --output checkpoints/reward_head.pt \
        --epochs 20
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.jepa import SmeshEncoder
from src.planning.latent_mpc import RewardHead, ValueHeadLatent


class RewardDataset:
    """Dataset of (z, reward) pairs from pre-encoded trajectories."""

    def __init__(self, data_path: str, encoder: nn.Module, obs_mean, obs_std,
                 device: str = "cpu", seq_len: int = 64):
        self.device = device
        self.seq_len = seq_len

        # Load HDF5
        with h5py.File(data_path, "r") as f:
            obs = f["observations"][:]
            actions = f["actions"][:]
            rewards = f["rewards"][:]
            boundaries = f["episode_boundaries"][:]

        # Normalize obs
        if obs_mean is not None:
            obs_mean_t = torch.from_numpy(obs_mean).float() if isinstance(obs_mean, np.ndarray) else torch.from_numpy(np.array(obs_mean)).float()
            obs_std_t = torch.from_numpy(obs_std).float() if isinstance(obs_std, np.ndarray) else torch.from_numpy(np.array(obs_std)).float()
            obs = (obs - obs_mean_t.numpy()) / (obs_std_t.numpy() + 1e-8)

        self.rewards = rewards

        # Pre-encode all observations into latent space
        print(f"Pre-encoding {len(obs)} observations into latent space...")
        encoder.eval()
        all_z = []
        with torch.no_grad():
            for i in range(0, len(obs), 512):
                batch = torch.from_numpy(obs[i:i+512]).float().to(device)
                if encoder.mode == "gru":
                    z, _ = encoder(batch.unsqueeze(1))
                    z = z.squeeze(1)
                else:
                    z, _ = encoder(batch)
                all_z.append(z.cpu())
        self.z_all = torch.cat(all_z, dim=0)  # (N, latent_dim)
        self.boundaries = boundaries

        # Build index: valid (z_t, z_{t+1}, action, reward) tuples
        self.pairs = []
        for ep in range(len(boundaries) - 1):
            start = boundaries[ep]
            end = boundaries[ep + 1]
            for t in range(start, end - 1):
                self.pairs.append(t)  # index into z_all / rewards

        print(f"  Encoded: {len(self.z_all)} latent vectors, {len(self.pairs)} transition pairs")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        t = self.pairs[idx]
        z_t = self.z_all[t]
        z_tp1 = self.z_all[t + 1]
        r_t = torch.tensor(self.rewards[t], dtype=torch.float32)
        return z_t, z_tp1, r_t


def train_reward_heads(
    jepa_checkpoint: str,
    data_path: str,
    output: str = "checkpoints/reward_head.pt",
    epochs: int = 20,
    batch_size: int = 256,
    lr: float = 3e-4,
    gamma: float = 0.99,
    lam: float = 0.95,
    device: str = "cpu",
):
    """Train reward and value heads on JEPA latent representations."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    # Load JEPA checkpoint
    ckpt = torch.load(jepa_checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["encoder_config"]
    enc_state = ckpt.get("encoder_state_dict", {})

    hidden_dim = 128
    if enc_state and cfg["mode"] == "mlp":
        w = enc_state.get("net.0.weight")
        if w is not None:
            hidden_dim = w.shape[0]

    encoder = SmeshEncoder(
        obs_dim=cfg["obs_dim"],
        latent_dim=cfg["latent_dim"],
        hidden_dim=hidden_dim,
        mode=cfg["mode"],
        history_len=cfg.get("history_len", 8),
    ).to(device)
    if enc_state:
        encoder.load_state_dict(enc_state)
    encoder.eval()

    obs_mean = ckpt.get("obs_mean")
    obs_std = ckpt.get("obs_std")

    # Build dataset
    dataset = RewardDataset(data_path, encoder, obs_mean, obs_std, device=device)

    # Build reward and value heads
    latent_dim = cfg["latent_dim"]
    reward_head = RewardHead(latent_dim=latent_dim).to(device)
    value_head = ValueHeadLatent(latent_dim=latent_dim).to(device)

    optimizer = torch.optim.AdamW(
        list(reward_head.parameters()) + list(value_head.parameters()),
        lr=lr, weight_decay=1e-4,
    )

    print(f"\nTraining reward/value heads:")
    print(f"  latent_dim={latent_dim}, dataset={len(dataset)} pairs")
    print(f"  epochs={epochs}, batch_size={batch_size}")

    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        reward_head.train()
        value_head.train()
        epoch_loss = 0.0
        epoch_r_loss = 0.0
        epoch_v_loss = 0.0
        n_batches = 0

        indices = np.random.permutation(len(dataset))

        for i in range(0, len(indices), batch_size):
            batch_idx = indices[i:i + batch_size]
            z_t_list, z_tp1_list, r_t_list = [], [], []
            for idx in batch_idx:
                z_t, z_tp1, r_t = dataset[idx]
                z_t_list.append(z_t)
                z_tp1_list.append(z_tp1)
                r_t_list.append(r_t)

            z_t = torch.stack(z_t_list).to(device)
            z_tp1 = torch.stack(z_tp1_list).to(device)
            r_t = torch.stack(r_t_list).to(device)

            # Reward prediction: r_hat = RewardHead(z_t)
            r_pred = reward_head(z_t)
            reward_loss = F.mse_loss(r_pred, r_t)

            # Value prediction with TD target: V(z_t) -> r_t + gamma * V(z_{t+1})
            with torch.no_grad():
                v_target = r_t + gamma * value_head(z_tp1)

            v_pred = value_head(z_t)
            value_loss = F.mse_loss(v_pred, v_target)

            loss = reward_loss + 0.5 * value_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(reward_head.parameters()) + list(value_head.parameters()), 1.0
            )
            optimizer.step()

            epoch_loss += loss.item()
            epoch_r_loss += reward_loss.item()
            epoch_v_loss += value_loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        avg_r = epoch_r_loss / max(n_batches, 1)
        avg_v = epoch_v_loss / max(n_batches, 1)

        improved = ""
        if avg_loss < best_loss:
            best_loss = avg_loss
            improved = " *best*"
            torch.save({
                "reward_head_state_dict": reward_head.state_dict(),
                "value_head_state_dict": value_head.state_dict(),
                "encoder_config": cfg,
                "latent_dim": latent_dim,
                "obs_mean": obs_mean,
                "obs_std": obs_std,
                "epoch": epoch,
                "loss": best_loss,
                "jepa_checkpoint": jepa_checkpoint,
            }, output)

        print(f"  Epoch {epoch}/{epochs}: loss={avg_loss:.4f} (r={avg_r:.4f}, v={avg_v:.4f}){improved}")

    print(f"\nReward head training complete. Best loss: {best_loss:.4f}")
    print(f"Checkpoint: {output}")

    return reward_head, value_head


def main():
    parser = argparse.ArgumentParser(description="Train reward/value heads for latent MPC")
    parser.add_argument("--jepa", type=str, required=True, help="JEPA checkpoint")
    parser.add_argument("--data", type=str, required=True, help="Reward data (HDF5 with 'rewards' dataset)")
    parser.add_argument("--output", type=str, default="checkpoints/reward_head.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    train_reward_heads(
        jepa_checkpoint=args.jepa,
        data_path=args.data,
        output=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        gamma=args.gamma,
        device=args.device,
    )


if __name__ == "__main__":
    main()
