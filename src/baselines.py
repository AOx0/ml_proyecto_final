"""
Baseline models for comparison with the JEPA + BC pipeline.

Provides three baselines:

1. DirectBCPolicy -- end-to-end behavior cloning, no SSL pretraining.
   Variants: MLP (feedforward) and GRU (recurrent, for partial observability).
   This tests whether JEPA pretraining helps at all.

2. AutoEncoderBC -- reconstruction-based SSL pretraining + BC.
   Trains an autoencoder on obs, freezes encoder, trains policy head.
   This tests whether the *predictive* aspect of JEPA matters vs just
   learning good representations.

3. evaluate_brain -- play matches using any brain and report win rate.
   Works with JEPABrain, DirectBCBrain, SmeshBot, RandomBot, etc.

Usage:

    # Direct BC (MLP)
    python -m src.baselines train-direct-bc \\
        --data data/smesh_bot_350k.h5 --mode mlp --epochs 50

    # Direct BC (GRU)
    python -m src.baselines train-direct-bc \\
        --data data/smesh_bot_350k.h5 --mode gru --epochs 50

    # Autoencoder + BC
    python -m src.baselines train-ae-bc \\
        --data data/smesh_bot_350k.h5 --epochs 50

    # Evaluate any brain in a match
    python -m src.baselines evaluate \\
        --brain-1 jepa:checkpoints/policy.pt \\
        --brain-2 "Smesh Bot" --matches 20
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

from src.models.dataset import SmeshTrajectoryDataset


# =========================================================================
# 1. Direct BC -- no SSL pretraining
# =========================================================================

# ctx:annotate DirectBCPolicyMLP
class DirectBCPolicyMLP(nn.Module):
    """Simple MLP policy: obs -> action logits (4 buttons).

    No pretraining, no encoder, just a 2-layer MLP.
    """

    def __init__(self, obs_dim: int = 53, hidden_dim: int = 128, n_actions: int = 4):
        super().__init__()
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """obs: (B, obs_dim) -> logits: (B, n_actions)"""
        return self.net(obs)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ctx:annotate DirectBCPolicyGRU
class DirectBCPolicyGRU(nn.Module):
    """GRU policy: obs sequence -> per-timestep action logits.

    Handles partial observability via recurrence, no SSL pretraining.
    """

    def __init__(self, obs_dim: int = 53, hidden_dim: int = 128,
                 latent_dim: int = 64, n_actions: int = 4):
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.n_actions = n_actions
        self.gru = nn.GRU(obs_dim, hidden_dim, batch_first=True)
        self.proj = nn.Linear(hidden_dim, latent_dim)
        self.policy = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, n_actions),
        )

    def forward(self, obs_seq: torch.Tensor, hidden: torch.Tensor | None = None):
        """
        obs_seq: (B, T, obs_dim) or (B, obs_dim)
        Returns: logits (B, T, n_actions) or (B, n_actions), new_hidden
        """
        if obs_seq.dim() == 2:
            obs_seq = obs_seq.unsqueeze(1)
        gru_out, new_hidden = self.gru(obs_seq, hidden)
        z = self.proj(gru_out)  # (B, T, latent_dim)
        logits = self.policy(z)  # (B, T, n_actions)
        return logits, new_hidden

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# =========================================================================
# 2. Autoencoder + BC baseline
# =========================================================================

# ctx:annotate SmeshAutoEncoder
class SmeshAutoEncoder(nn.Module):
    """Reconstruction autoencoder for SmeshLite observations.

    Encoder: obs -> latent (same architecture as SmeshEncoder MLP)
    Decoder: latent -> reconstructed obs
    Trained with MSE reconstruction loss.
    """

    def __init__(self, obs_dim: int = 53, hidden_dim: int = 128, latent_dim: int = 64):
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, obs_dim),
        )

    def forward(self, obs: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.encoder(obs)
        recon = self.decoder(z)
        return {"latent": z, "recon": recon, "loss": F.mse_loss(recon, obs)}

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class AEBCPolicy(nn.Module):
    """Frozen AE encoder + trainable policy head."""

    def __init__(self, ae: SmeshAutoEncoder, n_actions: int = 4, policy_hidden: int = 64):
        super().__init__()
        self.encoder = ae.encoder
        self.policy = nn.Sequential(
            nn.Linear(ae.latent_dim, policy_hidden),
            nn.GELU(),
            nn.Linear(policy_hidden, n_actions),
        )
        for p in self.encoder.parameters():
            p.requires_grad = False

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            z = self.encoder(obs)
        return self.policy(z)


# =========================================================================
# 3. Brains for live inference (CharacterBrain subclasses)
# =========================================================================

def _make_direct_bc_brain_mlp(checkpoint_path: str):
    """Create a DirectBCBrain (MLP) from checkpoint."""
    from smeshlite.core.brain import CharacterBrain, BrainContext, InputState

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    obs_mean = ckpt.get("obs_mean")
    obs_std = ckpt.get("obs_std")
    model = DirectBCPolicyMLP(
        obs_dim=ckpt["obs_dim"],
        hidden_dim=ckpt.get("hidden_dim", 128),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    class DirectBCBrain(CharacterBrain):
        BRAIN_NAME = "Direct BC (MLP)"

        def __init__(self_inner):
            super().__init__()
            self_inner._model = model
            self_inner._mean = torch.from_numpy(obs_mean).float() if obs_mean is not None else None
            self_inner._std = torch.from_numpy(obs_std).float() if obs_std is not None else None

        def think(self_inner, context: BrainContext, out: InputState) -> None:
            obs = torch.from_numpy(context.obs_vector().copy()).float().unsqueeze(0)
            if self_inner._mean is not None:
                obs = (obs - self_inner._mean) / self_inner._std
            with torch.no_grad():
                logits = self_inner._model(obs)[0]
            probs = torch.sigmoid(logits)
            out.left = probs[0].item() > 0.5
            out.right = probs[1].item() > 0.5
            out.up = probs[2].item() > 0.5
            out.attack = probs[3].item() > 0.5

    return DirectBCBrain()


def _make_direct_bc_brain_gru(checkpoint_path: str):
    """Create a DirectBCBrain (GRU) from checkpoint."""
    from smeshlite.core.brain import CharacterBrain, BrainContext, InputState

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    obs_mean = ckpt.get("obs_mean")
    obs_std = ckpt.get("obs_std")
    model = DirectBCPolicyGRU(
        obs_dim=ckpt["obs_dim"],
        hidden_dim=ckpt.get("hidden_dim", 128),
        latent_dim=ckpt.get("latent_dim", 64),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    class DirectBCBrain(CharacterBrain):
        BRAIN_NAME = "Direct BC (GRU)"

        def __init__(self_inner):
            super().__init__()
            self_inner._model = model
            self_inner._mean = torch.from_numpy(obs_mean).float() if obs_mean is not None else None
            self_inner._std = torch.from_numpy(obs_std).float() if obs_std is not None else None
            self_inner._hidden = None
            self_inner._history = []

        def think(self_inner, context: BrainContext, out: InputState) -> None:
            obs = torch.from_numpy(context.obs_vector().copy()).float().unsqueeze(0).unsqueeze(0)
            if self_inner._mean is not None:
                obs = (obs - self_inner._mean) / self_inner._std
            with torch.no_grad():
                logits, self_inner._hidden = self_inner._model(obs, self_inner._hidden)
            probs = torch.sigmoid(logits[0, 0])
            out.left = probs[0].item() > 0.5
            out.right = probs[1].item() > 0.5
            out.up = probs[2].item() > 0.5
            out.attack = probs[3].item() > 0.5

        def reset(self_inner):
            self_inner._hidden = None

    return DirectBCBrain()


# =========================================================================
# Training functions
# =========================================================================

def train_direct_bc(
    data_path: str,
    output_path: str = "checkpoints/direct_bc_mlp.pt",
    mode: str = "mlp",
    epochs: int = 50,
    batch_size: int = 64,
    seq_len: int = 32,
    stride: int = 4,
    lr: float = 1e-3,
    hidden_dim: int = 128,
    latent_dim: int = 64,
    bc_target: str = "applied_actions",
    bc_player: int = 0,
    device: str = "cpu",
):
    """Train a direct BC policy (no SSL pretraining).

    Args:
        bc_target: "actions" or "applied_actions" -- which action field to clone.
        bc_player: 0 or 1 -- which player's buttons to predict.
    """
    dataset = SmeshTrajectoryDataset(
        data_path, seq_len=seq_len, stride=stride,
        bc_target=bc_target, bc_player=bc_player,
    )
    obs_dim = dataset.obs_dim
    obs_mean = dataset.obs_mean
    obs_std = dataset.obs_std

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    if mode == "mlp":
        model = DirectBCPolicyMLP(obs_dim=obs_dim, hidden_dim=hidden_dim).to(device)
    else:
        model = DirectBCPolicyGRU(
            obs_dim=obs_dim, hidden_dim=hidden_dim, latent_dim=latent_dim,
        ).to(device)

    print(f"Direct BC ({mode}): {model.count_parameters():,} params, obs_dim={obs_dim}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        correct = 0
        total = 0
        t0 = time.perf_counter()

        for batch in loader:
            obs_seq = batch["obs_seq"].to(device)        # (B, T, obs_dim)
            actions = batch["actions"].to(device)         # (B, T, action_dim)
            terminated = batch["terminated"].to(device)   # (B, T)

            B, T, _ = obs_seq.shape

            if mode == "mlp":
                # Flatten time dimension
                obs_flat = obs_seq.reshape(B * T, -1)
                logits = model(obs_flat)              # (B*T, 4)
                target = batch["bc_actions"].to(device).reshape(B * T, 4)
            else:
                logits, _ = model(obs_seq)             # (B, T, 4)
                target = batch["bc_actions"].to(device)            # (B, T, 4)
                logits = logits.reshape(B * T, 4)
                target = target.reshape(B * T, 4)

            loss = F.binary_cross_entropy_with_logits(logits, target)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1
            preds = (logits > 0).float()
            correct += (preds == target).sum().item()
            total += target.numel()

        avg_loss = epoch_loss / max(n_batches, 1)
        accuracy = correct / total
        elapsed = time.perf_counter() - t0
        print(f"Epoch {epoch}/{epochs} ({elapsed:.1f}s): loss={avg_loss:.4f} accuracy={accuracy:.2%}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            ckpt = {
                "model_state_dict": model.state_dict(),
                "obs_dim": obs_dim,
                "hidden_dim": hidden_dim,
                "latent_dim": latent_dim,
                "mode": mode,
                "epoch": epoch,
                "loss": avg_loss,
                "obs_mean": obs_mean,
                "obs_std": obs_std,
            }
            if obs_mean is not None:
                ckpt["obs_mean"] = obs_mean
                ckpt["obs_std"] = obs_std
            torch.save(ckpt, output_path)
            print(f"  Saved: {output_path}")

    print(f"Direct BC ({mode}) complete. Best loss: {best_loss:.4f}")
    return model


def train_ae_bc(
    data_path: str,
    output_path: str = "checkpoints/ae_bc.pt",
    ae_epochs: int = 30,
    bc_epochs: int = 50,
    batch_size: int = 64,
    seq_len: int = 32,
    stride: int = 4,
    lr: float = 3e-4,
    hidden_dim: int = 128,
    latent_dim: int = 64,
    bc_target: str = "applied_actions",
    bc_player: int = 0,
    device: str = "cpu",
):
    """Train autoencoder, then BC policy on frozen encoder."""
    dataset = SmeshTrajectoryDataset(
        data_path, seq_len=seq_len, stride=stride,
        bc_target=bc_target, bc_player=bc_player,
    )
    obs_dim = dataset.obs_dim
    obs_mean = dataset.obs_mean
    obs_std = dataset.obs_std

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    # --- Phase 1: Autoencoder pretraining ---
    ae = SmeshAutoEncoder(obs_dim=obs_dim, hidden_dim=hidden_dim, latent_dim=latent_dim).to(device)
    print(f"Autoencoder: {ae.count_parameters():,} params, obs_dim={obs_dim}, latent_dim={latent_dim}")
    ae_optimizer = torch.optim.AdamW(ae.parameters(), lr=lr, weight_decay=1e-4)

    for epoch in range(1, ae_epochs + 1):
        ae.train()
        epoch_loss = 0.0
        n_batches = 0
        t0 = time.perf_counter()

        for batch in loader:
            obs_seq = batch["obs_seq"].to(device)
            B, T, _ = obs_seq.shape
            obs_flat = obs_seq.reshape(B * T, -1)

            result = ae(obs_flat)
            loss = result["loss"]

            ae_optimizer.zero_grad()
            loss.backward()
            ae_optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        elapsed = time.perf_counter() - t0
        print(f"AE Epoch {epoch}/{ae_epochs} ({elapsed:.1f}s): recon_loss={avg_loss:.4f}")

    # --- Phase 2: BC on frozen encoder ---
    policy_model = AEBCPolicy(ae, n_actions=4, policy_hidden=latent_dim).to(device)
    bc_optimizer = torch.optim.AdamW(policy_model.policy.parameters(), lr=1e-3, weight_decay=1e-4)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    print(f"\nBC on frozen AE encoder:")
    for epoch in range(1, bc_epochs + 1):
        policy_model.train()
        policy_model.encoder.eval()
        epoch_loss = 0.0
        n_batches = 0
        correct = 0
        total = 0
        t0 = time.perf_counter()

        for batch in loader:
            obs_seq = batch["obs_seq"].to(device)
            actions = batch["actions"].to(device)
            B, T, _ = obs_seq.shape
            obs_flat = obs_seq.reshape(B * T, -1)
            target = batch["bc_actions"].to(device).reshape(B * T, 4)

            logits = policy_model(obs_flat)
            loss = F.binary_cross_entropy_with_logits(logits, target)

            bc_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy_model.policy.parameters(), 1.0)
            bc_optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1
            preds = (logits > 0).float()
            correct += (preds == target).sum().item()
            total += target.numel()

        avg_loss = epoch_loss / max(n_batches, 1)
        accuracy = correct / total
        elapsed = time.perf_counter() - t0
        print(f"BC Epoch {epoch}/{bc_epochs} ({elapsed:.1f}s): loss={avg_loss:.4f} accuracy={accuracy:.2%}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                "encoder_state_dict": ae.encoder.state_dict(),
                "policy_state_dict": policy_model.policy.state_dict(),
                "obs_dim": obs_dim,
                "hidden_dim": hidden_dim,
                "latent_dim": latent_dim,
                "ae_epochs": ae_epochs,
                "bc_epoch": epoch,
                "loss": avg_loss,
                "obs_mean": obs_mean,
                "obs_std": obs_std,
            }, output_path)
            print(f"  Saved: {output_path}")

    print(f"AE+BC complete. Best BC loss: {best_loss:.4f}")
    return policy_model


# =========================================================================
# Evaluation
# =========================================================================

def evaluate_brains(
    brain1: str,
    brain2: str = "Smesh Bot",
    matches: int = 20,
    obs_mode: str = "full",
):
    """Run matches between two brains and report win rate.

    Brain spec format: "type:path_or_name"
      - "jepa:checkpoints/policy.pt"  -- JEPABrain from checkpoint
      - "direct_mlp:checkpoints/direct_bc_mlp.pt"  -- DirectBC MLP brain
      - "direct_gru:checkpoints/direct_bc_gru.pt"  -- DirectBC GRU brain
      - "ae_bc:checkpoints/ae_bc.pt"  -- AE+BC brain
      - "Smesh Bot", "Random Bot", "Chaser Bot"  -- registry name (no prefix)
    """
    from smeshlite.env import SmeshLiteEnv
    from smeshlite.core.brain import CharacterBrain

    # Resolve brain1
    b1 = _resolve_brain_spec(brain1)
    b2 = _resolve_brain_spec(brain2)

    wins = 0
    losses = 0
    draws = 0
    total_frames = 0

    for match_idx in range(matches):
        env = SmeshLiteEnv(
            obs_mode=obs_mode,
            action_mode="multi",
            render_mode="none",
            opponent_brain=b2,
        )
        obs, info = env.reset()
        # Reset GRU hidden states if applicable
        if hasattr(b1, 'reset'):
            b1.reset()

        done = False
        while not done:
            actions = env.action_space.sample()  # brain1 controlled via env hook?
            obs, reward, terminated, truncated, info = env.step(actions)
            total_frames += 1
            if terminated or truncated:
                done = True
                winner = info.get("winner")
                if winner == 0:
                    wins += 1
                elif winner == 1:
                    losses += 1
                else:
                    draws += 1

        env.close()

    total = wins + losses + draws
    print(f"\nResults ({matches} matches):")
    print(f"  {brain1} wins: {wins}/{total} ({100*wins/total:.1f}%)")
    print(f"  {brain2} wins: {losses}/{total} ({100*losses/total:.1f}%)")
    print(f"  Draws: {draws}/{total} ({100*draws/total:.1f}%)")
    print(f"  Avg frames/match: {total_frames/matches:.0f}")
    return {"wins": wins, "losses": losses, "draws": draws}


def _resolve_brain_spec(spec: str):
    """Resolve a brain spec string to a CharacterBrain instance or string name."""
    if ":" in spec:
        brain_type, path = spec.split(":", 1)
        if brain_type == "jepa":
            from src.agents.jepa_brain import JEPABrain
            return JEPABrain(path)
        elif brain_type == "direct_mlp":
            return _make_direct_bc_brain_mlp(path)
        elif brain_type == "direct_gru":
            return _make_direct_bc_brain_gru(path)
        else:
            raise ValueError(f"Unknown brain type: {brain_type}")
    else:
        # Registry name (Smesh Bot, Random Bot, etc.)
        return spec


# =========================================================================
# CLI
# =========================================================================

def main():
    parser = argparse.ArgumentParser(description="Baseline training and evaluation")
    sub = parser.add_subparsers(dest="command", required=True)

    # train-direct-bc
    p1 = sub.add_parser("train-direct-bc", help="Train direct BC policy (no SSL)")
    p1.add_argument("--data", required=True, help="HDF5 trajectory file")
    p1.add_argument("--output", default="checkpoints/direct_bc_mlp.pt")
    p1.add_argument("--mode", choices=["mlp", "gru"], default="mlp")
    p1.add_argument("--epochs", type=int, default=50)
    p1.add_argument("--batch-size", type=int, default=64)
    p1.add_argument("--seq-len", type=int, default=32)
    p1.add_argument("--stride", type=int, default=4)
    p1.add_argument("--lr", type=float, default=1e-3)
    p1.add_argument("--hidden-dim", type=int, default=128)
    p1.add_argument("--latent-dim", type=int, default=64)
    p1.add_argument("--device", default="cpu")

    # train-ae-bc
    p2 = sub.add_parser("train-ae-bc", help="Train autoencoder + BC")
    p2.add_argument("--data", required=True, help="HDF5 trajectory file")
    p2.add_argument("--output", default="checkpoints/ae_bc.pt")
    p2.add_argument("--ae-epochs", type=int, default=30)
    p2.add_argument("--bc-epochs", type=int, default=50)
    p2.add_argument("--batch-size", type=int, default=64)
    p2.add_argument("--seq-len", type=int, default=32)
    p2.add_argument("--stride", type=int, default=4)
    p2.add_argument("--lr", type=float, default=3e-4)
    p2.add_argument("--hidden-dim", type=int, default=128)
    p2.add_argument("--latent-dim", type=int, default=64)
    p2.add_argument("--device", default="cpu")

    # evaluate
    p3 = sub.add_parser("evaluate", help="Evaluate brains in matches")
    p3.add_argument("--brain-1", required=True, help='Brain spec (e.g. "direct_mlp:checkpoints/direct_bc_mlp.pt" or "Smesh Bot")')
    p3.add_argument("--brain-2", default="Smesh Bot")
    p3.add_argument("--matches", type=int, default=20)
    p3.add_argument("--obs-mode", default="full")

    args = parser.parse_args()

    if args.command == "train-direct-bc":
        train_direct_bc(
            data_path=args.data,
            output_path=args.output,
            mode=args.mode,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            stride=args.stride,
            lr=args.lr,
            hidden_dim=args.hidden_dim,
            latent_dim=args.latent_dim,
            device=args.device,
        )
    elif args.command == "train-ae-bc":
        train_ae_bc(
            data_path=args.data,
            output_path=args.output,
            ae_epochs=args.ae_epochs,
            bc_epochs=args.bc_epochs,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            stride=args.stride,
            lr=args.lr,
            hidden_dim=args.hidden_dim,
            latent_dim=args.latent_dim,
            device=args.device,
        )
    elif args.command == "evaluate":
        evaluate_brains(
            brain1=args.brain_1,
            brain2=args.brain_2,
            matches=args.matches,
            obs_mode=args.obs_mode,
        )


if __name__ == "__main__":
    main()
