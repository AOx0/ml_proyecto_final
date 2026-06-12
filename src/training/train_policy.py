"""
Train a policy head on top of a frozen JEPA encoder.

Two modes:
  1. Behavioral cloning (BC): imitate recorded bot actions from HDF5 data.
     Uses the JEPA encoder as a feature extractor; only the policy head
     is trained.
  2. Online RL (PPO): uses live SmeshLite env with NormalizeObs + DenseReward
     wrappers. JEPA encoder is frozen; policy head is trained with PPO.
     (Requires stable-baselines3 -- optional dependency.)

Usage (BC):
    python -m src.training.train_policy \\
        --data data/smeshbot_vs_smeshbot.h5 \\
        --jepa checkpoints/jepa.pt \\
        --mode bc \\
        --output checkpoints/policy.pt \\
        --epochs 50

Usage (PPO):
    python -m src.training.train_policy \\
        --jepa checkpoints/jepa.pt \\
        --mode ppo \\
        --output checkpoints/policy.pt \\
        --total-timesteps 1000000
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.models.jepa import SmeshJEPA, SmeshEncoder, OpponentHead
from src.models.dataset import SmeshTrajectoryDataset


# ctx:annotate PolicyHead
class PolicyHead(nn.Module):
    """
    Policy head on top of JEPA latent.

    Takes the latent z_t and outputs action logits for player 0 (4 buttons).
    For behavior cloning: cross-entropy per button (independent Bernoulli).
    For PPO: used as the policy network's actor.
    """

    def __init__(self, latent_dim: int = 64, hidden_dim: int = 64, n_actions: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Returns (B, n_actions) raw logits (one per button, independent)."""
        return self.net(z)


class ValueHead(nn.Module):
    """Value head for PPO (optional)."""

    def __init__(self, latent_dim: int = 64, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).squeeze(-1)


# ctx:annotate JEPABCPolicy
class JEPABCPolicy(nn.Module):
    """Combined encoder + trainable policy head for behavior cloning.

    By default the encoder is fully frozen. With unfreeze_last_n > 0,
    the last N layers of the encoder are unfrozen for fine-tuning.
    This allows the encoder to adapt its representations to be
    policy-friendly while keeping early layers frozen as a perceptual
    backbone.
    """

    def __init__(self, encoder: SmeshEncoder, policy: PolicyHead, unfreeze_last_n: int = 0):
        super().__init__()
        self.encoder = encoder
        self.policy = policy
        self._unfreeze_last_n = unfreeze_last_n

        # Freeze all encoder params first
        for p in self.encoder.parameters():
            p.requires_grad = False

        # Optionally unfreeze last N layers
        if unfreeze_last_n > 0:
            self._unfreeze_encoder_layers(unfreeze_last_n)

    def _unfreeze_encoder_layers(self, n: int) -> None:
        """Unfreeze the last n layers of the encoder."""
        if self.encoder.mode == "mlp":
            # net is nn.Sequential: [Linear, GELU, Linear, GELU, Linear]
            total_layers = len(self.encoder.net)
            for i in range(max(0, total_layers - n * 2), total_layers):
                if hasattr(self.encoder.net[i], 'weight'):
                    self.encoder.net[i].weight.requires_grad = True
                    self.encoder.net[i].bias.requires_grad = True
        elif self.encoder.mode == "gru":
            # GRU has 1 layer + proj Linear
            # Unfreeze proj layer and optionally GRU
            if n >= 1:
                for p in self.encoder.proj.parameters():
                    p.requires_grad = True
            if n >= 2:
                for p in self.encoder.gru.parameters():
                    p.requires_grad = True

    def get_trainable_param_groups(self, encoder_lr: float = 1e-5, policy_lr: float = 1e-3):
        """Return param groups with different LRs for encoder vs policy head."""
        encoder_params = [p for p in self.encoder.parameters() if p.requires_grad]
        policy_params = list(self.policy.parameters())
        groups = [{"params": policy_params, "lr": policy_lr}]
        if encoder_params:
            groups.append({"params": encoder_params, "lr": encoder_lr})
        return groups

    def forward(self, obs: torch.Tensor, hidden: torch.Tensor | None = None):
        """
        Args:
            obs: (B, obs_dim) or (B, T, obs_dim)
            hidden: GRU hidden state (if encoder is GRU mode)
        Returns:
            logits: (B, 4) action logits
            new_hidden: updated GRU state (or None)
        """
        z, new_hidden = self.encoder(obs, hidden)
        logits = self.policy(z)
        return logits, new_hidden


# ctx:annotate load_jepa_encoder
def load_jepa_encoder(checkpoint_path: str, device: str = "cpu") -> SmeshEncoder:
    """Load the encoder from a JEPA checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["encoder_config"]
    # Derive hidden_dim from checkpoint state dict
    enc_state = ckpt.get("model_state_dict", {})
    enc_keys = {k.replace("encoder.", ""): v for k, v in enc_state.items() if k.startswith("encoder.")}
    hidden_dim = 128
    if enc_keys:
        if cfg["mode"] == "mlp":
            w = enc_keys.get("net.0.weight")
            if w is not None:
                hidden_dim = w.shape[0]
        else:
            w = enc_keys.get("gru.weight_ih_l0")
            if w is not None:
                hidden_dim = w.shape[0] // 3

    encoder = SmeshEncoder(
        obs_dim=cfg["obs_dim"],
        latent_dim=cfg["latent_dim"],
        hidden_dim=hidden_dim,
        mode=cfg["mode"],
        history_len=cfg["history_len"],
    )
    # Load only encoder weights from the full model state dict
    if enc_keys:
        encoder.load_state_dict(enc_keys)
    encoder.eval()
    return encoder


# ctx:annotate train_bc
def train_bc(
    data_path: str,
    jepa_path: str,
    output_path: str,
    epochs: int = 50,
    batch_size: int = 64,
    seq_len: int = 32,
    stride: int = 4,
    lr: float = 1e-3,
    bc_target: str = "applied_actions",
    bc_player: int = 0,
    device: str = "cpu",
    unfreeze_last_n: int = 0,
    encoder_lr: float = 1e-5,
) -> JEPABCPolicy:
    """Train policy head via behavior cloning on recorded data."""

    # Load frozen encoder
    encoder = load_jepa_encoder(jepa_path, device)

    # Load dataset
    dataset = SmeshTrajectoryDataset(
        data_path, seq_len=seq_len, stride=stride,
        bc_target=bc_target, bc_player=bc_player,
    )
    obs_mean = dataset.obs_mean
    obs_std = dataset.obs_std

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )

    print(f"Dataset: {len(dataset)} sequences")
    print(f"Encoder: mode={encoder.mode}, latent_dim={encoder.latent_dim}")

    # Build policy
    policy = PolicyHead(latent_dim=encoder.latent_dim)
    model = JEPABCPolicy(encoder, policy, unfreeze_last_n=unfreeze_last_n).to(device)

    if unfreeze_last_n > 0:
        optimizer = torch.optim.AdamW(
            model.get_trainable_param_groups(encoder_lr=encoder_lr, policy_lr=lr),
            weight_decay=1e-4,
        )
        n_enc_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
        print(f"Unfreezing last {unfreeze_last_n} encoder layers ({n_enc_params} params, lr={encoder_lr})")
    else:
        optimizer = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)

    # BC target: player 0's first 4 action buttons
    # In multi mode, actions are [p0_left, p0_right, p0_up, p0_attack,
    #                            p1_left, p1_right, p1_up, p1_attack]
    # We want to predict p0's actions from p0's perspective obs
    TARGET_ACTIONS = 4  # player 0 buttons
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    global_step = 0
    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        # Keep encoder in eval mode (no dropout, etc.)
        model.encoder.eval()

        epoch_loss = 0.0
        n_batches = 0
        t0 = time.perf_counter()

        for batch in loader:
            obs_seq = batch["obs_seq"].to(device)       # (B, T, obs_dim)
            actions = batch["actions"].to(device)        # (B, T, action_dim)

            B, T, _ = obs_seq.shape

            # Encode each timestep
            # When unfreezing, we need gradients through the encoder
            need_grad = unfreeze_last_n > 0
            with torch.set_grad_enabled(need_grad):
                if model.encoder.mode == "gru":
                    gru_out, _ = model.encoder.gru(obs_seq, None)
                    z_all = model.encoder.proj(gru_out)  # (B, T, latent_dim)
                else:
                    z_all = model.encoder.net(obs_seq)  # (B, T, latent_dim)

            # Predict actions from each latent
            logits = model.policy(z_all)  # (B, T, 4)

            # Target: BC player actions at each timestep
            target = batch["bc_actions"].to(device)  # (B, T, 4)

            # BCE loss per button (independent Bernoulli)
            loss = F.binary_cross_entropy_with_logits(logits, target)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1
            global_step += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        elapsed = time.perf_counter() - t0
        accuracy = _compute_accuracy(logits, target)

        print(
            f"Epoch {epoch}/{epochs} ({elapsed:.1f}s): "
            f"loss={avg_loss:.4f} accuracy={accuracy:.2%}"
        )

        if avg_loss < best_loss:
            best_loss = avg_loss
            _save_policy_checkpoint(model, obs_mean, obs_std, output_path, epoch, avg_loss)

    _save_policy_checkpoint(model, obs_mean, obs_std, output_path, epochs, avg_loss)
    print(f"BC training complete. Best loss: {best_loss:.4f}")
    return model


def _compute_accuracy(logits: torch.Tensor, target: torch.Tensor) -> float:
    """Compute per-button accuracy."""
    preds = (logits > 0).float()
    correct = (preds == target).float().mean().item()
    return correct


def _save_policy_checkpoint(
    model: JEPABCPolicy,
    obs_mean,
    obs_std,
    path: Path,
    epoch: int,
    loss: float,
) -> None:
    checkpoint = {
        "epoch": epoch,
        "loss": loss,
        "encoder_state_dict": model.encoder.state_dict(),
        "policy_state_dict": model.policy.state_dict(),
        "encoder_config": {
            "obs_dim": model.encoder.obs_dim,
            "latent_dim": model.encoder.latent_dim,
            "mode": model.encoder.mode,
            "history_len": model.encoder.history_len,
        },
        "obs_mean": obs_mean,
        "obs_std": obs_std,
        "opponent_head_state_dict": None,  # placeholder, filled by JEPA training
    }
    torch.save(checkpoint, path)
    print(f"  Saved checkpoint: {path}")


def main():
    parser = argparse.ArgumentParser(description="Train policy head on frozen JEPA encoder")
    parser.add_argument("--data", help="Path to HDF5 trajectory file (required for BC)")
    parser.add_argument("--jepa", required=True, help="Path to JEPA checkpoint")
    parser.add_argument("--mode", choices=["bc", "ppo"], default="bc")
    parser.add_argument("--output", default="checkpoints/policy.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bc-target", default="applied_actions", choices=["actions", "applied_actions"],
                        help="Action field to clone (default: applied_actions)")
    parser.add_argument("--bc-player", type=int, default=0, choices=[0, 1],
                        help="Which player's actions to clone (default: 0)")
    parser.add_argument("--unfreeze-last-n", type=int, default=0,
                        help="Unfreeze last N encoder layers during BC (0=frozen, 1=proj, 2=proj+gru)")
    parser.add_argument("--encoder-lr", type=float, default=1e-5,
                        help="Learning rate for unfrozen encoder layers (default: 1e-5)")
    parser.add_argument("--total-timesteps", type=int, default=1_000_000, help="PPO total timesteps")
    args = parser.parse_args()

    if args.mode == "bc":
        if not args.data:
            parser.error("--data is required for BC mode")
        train_bc(
            data_path=args.data,
            jepa_path=args.jepa,
            output_path=args.output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            stride=args.stride,
            lr=args.lr,
            bc_target=args.bc_target,
            bc_player=args.bc_player,
            device=args.device,
            unfreeze_last_n=args.unfreeze_last_n,
            encoder_lr=args.encoder_lr,
        )
    elif args.mode == "ppo":
        raise NotImplementedError(
            "PPO mode requires stable-baselines3. "
            "Install with: pip install stable-baselines3\n"
            "PPO integration is planned but not yet implemented. "
            "Use BC mode for now."
        )


if __name__ == "__main__":
    main()
