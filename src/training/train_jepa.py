"""
Train JEPA world model on SmeshLite trajectory data.

Observations are normalized using stats from the HDF5 recording
(Layer 7). The training loop never needs the live env -- it's fully
offline.

Usage:
    python -m src.training.train_jepa \\
        --data data/smeshbot_vs_smeshbot.h5 \\
        --output checkpoints/jepa.pt \\
        --epochs 100
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.models.jepa import SmeshJEPA
from src.models.dataset import SmeshTrajectoryDataset


# ctx:annotate train_jepa
def train_jepa(
    data_path: str,
    output_path: str,
    epochs: int = 100,
    batch_size: int = 64,
    seq_len: int = 32,
    stride: int = 4,
    lr: float = 3e-4,
    latent_dim: int = 64,
    hidden_dim: int = 128,
    encoder_mode: str = "gru",
    history_len: int = 8,
    ema_momentum: float = 0.996,
    pred_weight: float = 1.0,
    vicreg_weight: float = 0.1,
    multi_step_weights: dict | None = None,
    aux_weight: float = 0.0,
    opponent_weight: float = 0.0,
    attention: bool = False,
    d_model: int = 64,
    n_heads: int = 4,
    n_attn_layers: int = 1,
    log_interval: int = 100,
    save_interval: int = 10,
    device: str = "cpu",
) -> SmeshJEPA:
    """
    Train a JEPA world model on recorded SmeshLite trajectories.

    Returns the trained model.
    """
    # Load dataset
    dataset = SmeshTrajectoryDataset(data_path, seq_len=seq_len, stride=stride)
    obs_dim = dataset.obs_dim
    obs_mean = dataset.obs_mean
    obs_std = dataset.obs_std

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # CPU-only, avoid shared memory overhead
        pin_memory=False,
    )

    print(f"Dataset: {len(dataset)} sequences, obs_dim={obs_dim}")
    print(f"Obs normalization: mean shape={obs_mean.shape if obs_mean is not None else None}")

    # Build model
    if attention:
        from src.models.attention_encoder import SmeshAttentionEncoder
        enc = SmeshAttentionEncoder(
            obs_dim=obs_dim,
            latent_dim=latent_dim,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_attn_layers,
            mlp_hidden=hidden_dim,
        )
        model = SmeshJEPA(
            obs_dim=obs_dim,
            action_dim=8,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            encoder=enc,
            ema_momentum=ema_momentum,
            pred_weight=pred_weight,
            vicreg_weight=vicreg_weight,
            multi_step_weights=multi_step_weights,
            aux_weight=aux_weight,
            opponent_weight=opponent_weight,
        ).to(device)
    else:
        model = SmeshJEPA(
            obs_dim=obs_dim,
            action_dim=8,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            encoder_mode=encoder_mode,
            history_len=history_len,
            ema_momentum=ema_momentum,
            pred_weight=pred_weight,
            vicreg_weight=vicreg_weight,
            multi_step_weights=multi_step_weights,
            aux_weight=aux_weight,
            opponent_weight=opponent_weight,
        ).to(device)

    params = model.count_parameters()
    print(f"Model parameters: {params}")

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=1e-4,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    global_step = 0
    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_pred = 0.0
        epoch_vicreg = 0.0
        n_batches = 0
        t0 = time.perf_counter()

        for batch in loader:
            obs_seq = batch["obs_seq"].to(device)       # (B, T, obs_dim)
            actions = batch["actions"].to(device)        # (B, T, action_dim)

            result = model(obs_seq, actions)
            loss = result["loss"]

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # EMA update target encoder
            model.update_target_encoder()

            epoch_loss += loss.item()
            epoch_pred += result["pred_loss"].item()
            epoch_vicreg += result["vicreg_loss"].item()
            epoch_aux = result.get("aux_loss", 0.0)
            if isinstance(epoch_aux, torch.Tensor):
                epoch_aux = epoch_aux.item()
            epoch_opp = result.get("opponent_loss", 0.0)
            if isinstance(epoch_opp, torch.Tensor):
                epoch_opp = epoch_opp.item()
            n_batches += 1
            global_step += 1

            if global_step % log_interval == 0:
                aux_str = f" aux={epoch_aux:.4f}" if aux_weight > 0 else ""
                opp_str = f" opp={epoch_opp:.4f}" if opponent_weight > 0 else ""
                print(
                    f"  step {global_step}: loss={loss.item():.4f} "
                    f"pred={result['pred_loss'].item():.4f} "
                    f"vicreg={result['vicreg_loss'].item():.4f}"
                    f"{aux_str}{opp_str} "
                    f"steps={result['pred_losses']}"
                )

        avg_loss = epoch_loss / max(n_batches, 1)
        avg_pred = epoch_pred / max(n_batches, 1)
        avg_vicreg = epoch_vicreg / max(n_batches, 1)
        elapsed = time.perf_counter() - t0

        print(
            f"Epoch {epoch}/{epochs} ({elapsed:.1f}s): "
            f"loss={avg_loss:.4f} pred={avg_pred:.4f} vicreg={avg_vicreg:.4f}"
        )

        # Save best + periodic checkpoints
        if avg_loss < best_loss:
            best_loss = avg_loss
            _save_checkpoint(model, obs_mean, obs_std, output_path, epoch, avg_loss)

        if epoch % save_interval == 0:
            cp_path = output_path.parent / f"{output_path.stem}_ep{epoch}.pt"
            _save_checkpoint(model, obs_mean, obs_std, cp_path, epoch, avg_loss)

    # Final save
    _save_checkpoint(model, obs_mean, obs_std, output_path, epochs, avg_loss)
    print(f"Training complete. Best loss: {best_loss:.4f}")
    return model


def _save_checkpoint(
    model: SmeshJEPA,
    obs_mean,
    obs_std,
    path: Path,
    epoch: int,
    loss: float,
) -> None:
    """Save model checkpoint with normalization stats."""
    checkpoint = {
        "epoch": epoch,
        "loss": loss,
        "model_state_dict": model.state_dict(),
        "encoder_state_dict": model.encoder.state_dict(),
        "predictor_state_dict": model.predictor.state_dict(),
        "encoder_config": {
            "obs_dim": model.encoder.obs_dim,
            "latent_dim": model.encoder.latent_dim,
            "mode": model.encoder.mode,
            "history_len": getattr(model.encoder, 'history_len', 1),
            "attention": model.encoder.mode == "attention",
            "d_model": getattr(model.encoder, 'd_model', None),
            "n_heads": getattr(model.encoder, 'n_heads', None),
            "n_attn_layers": getattr(model.encoder, 'n_attn_layers', None),
        },
        "action_dim": model.action_dim,
        "aux_weight": model.aux_weight,
        "opponent_weight": model.opponent_weight,
        "obs_mean": obs_mean,
        "obs_std": obs_std,
    }
    # Save optional heads
    if model.aux_head is not None:
        checkpoint["aux_head_state_dict"] = model.aux_head.state_dict()
    if model.opponent_head is not None:
        checkpoint["opponent_head_state_dict"] = model.opponent_head.state_dict()
    torch.save(checkpoint, path)
    print(f"  Saved checkpoint: {path}")


def main():
    parser = argparse.ArgumentParser(description="Train JEPA world model on SmeshLite data")
    parser.add_argument("--data", required=True, help="Path to HDF5 trajectory file")
    parser.add_argument("--output", default="checkpoints/jepa.pt", help="Output checkpoint path")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--encoder-mode", choices=["mlp", "gru"], default="gru")
    parser.add_argument("--attention", action="store_true",
                        help="Use attention-augmented encoder (cross-attention: self attends to opponent)")
    parser.add_argument("--d-model", type=int, default=64,
                        help="d_model for attention encoder (default: 64)")
    parser.add_argument("--n-heads", type=int, default=4,
                        help="Number of attention heads (default: 4)")
    parser.add_argument("--n-attn-layers", type=int, default=1,
                        help="Number of cross-attention layers (default: 1)")
    parser.add_argument("--history-len", type=int, default=8)
    parser.add_argument("--ema-momentum", type=float, default=0.996)
    parser.add_argument("--pred-weight", type=float, default=1.0)
    parser.add_argument("--vicreg-weight", type=float, default=0.1)
    parser.add_argument("--multi-step-weights", type=str, default=None,
                        help="JSON dict of step:weight, e.g. '{\"1\": 1.0, \"4\": 0.5, \"16\": 0.25}'")
    parser.add_argument("--aux-weight", type=float, default=0.0,
                        help="Weight for auxiliary action prediction loss (0=disabled, try 0.5-2.0)")
    parser.add_argument("--opponent-weight", type=float, default=0.0,
                        help="Weight for opponent (P1) action prediction loss (0=disabled, try 0.5-2.0)")
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--save-interval", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    # Parse multi_step_weights from JSON
    msw = None
    if args.multi_step_weights:
        import json
        msw = json.loads(args.multi_step_weights)
        msw = {int(k): float(v) for k, v in msw.items()}

    train_jepa(
        data_path=args.data,
        output_path=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        stride=args.stride,
        lr=args.lr,
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        encoder_mode=args.encoder_mode,
        history_len=args.history_len,
        ema_momentum=args.ema_momentum,
        pred_weight=args.pred_weight,
        vicreg_weight=args.vicreg_weight,
        multi_step_weights=msw,
        aux_weight=args.aux_weight,
        opponent_weight=args.opponent_weight,
        attention=args.attention,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_attn_layers=args.n_attn_layers,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        device=args.device,
    )


if __name__ == "__main__":
    main()
