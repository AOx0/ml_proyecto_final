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
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models.jepa import SmeshJEPA
from src.models.dataset import SmeshTrajectoryDataset


# ctx:annotate train_jepa
def _warm_start_c_td_model(
    source_checkpoint: str,
    model: SmeshJEPA,
    device: str = "cpu",
) -> dict:
    """Warm-start a C-JEPA+TD-JEPA model from an existing well-trained JEPA checkpoint.

    Copies all compatible weights (encoder, target_encoder, predictor backbone,
    aux_head). For the TD-JEPA predictor, copies the old net[0]'s latent+action
    columns and randomly initializes the new opp_latent columns. For C-JEPA,
    initializes split_head and merge_head as identity matrices so z passes
    through unchanged at the start of training.

    Returns dict with obs_mean/obs_std from the source checkpoint.
    """
    src = torch.load(source_checkpoint, map_location=device, weights_only=False)
    src_enc = src.get("encoder_state_dict", {})
    src_pred = src.get("predictor_state_dict", {})
    src_aux = src.get("aux_head_state_dict", {})
    src_obs_mean = src.get("obs_mean")
    src_obs_std = src.get("obs_std")

    # 1. Copy encoder weights (identical architecture)
    if src_enc:
        model.encoder.load_state_dict(src_enc, strict=True)
        print(f"  Warm-start: copied encoder ({len(src_enc)} tensors)")

    # 2. Copy target encoder (same architecture as encoder)
    model.target_encoder.net.load_state_dict(src_enc, strict=True)
    print(f"  Warm-start: copied target encoder")

    # 3. Predictor: copy compatible layers
    #    Standard predictor net[0]: (hidden, latent+action) = (128, 64+8) = (128, 72)
    #    TD-JEPA predictor net[0]: (hidden, latent+action+opp_latent) = (128, 64+8+32) = (128, 104)
    #    Strategy: copy first 72 columns from source, init remaining 32 randomly
    if src_pred and model.td_jepa:
        old_w = src_pred["net.0.weight"]  # (128, 72)
        old_b = src_pred["net.0.bias"]    # (128,)
        new_w = model.predictor.net[0].weight.data  # (128, 104)
        new_w[:, :old_w.shape[1]] = old_w
        model.predictor.net[0].bias.data.copy_(old_b)
        # Copy deeper layers (identical shape)
        model.predictor.net[2].weight.data.copy_(src_pred["net.2.weight"])
        model.predictor.net[2].bias.data.copy_(src_pred["net.2.bias"])
        model.predictor.net[4].weight.data.copy_(src_pred["net.4.weight"])
        model.predictor.net[4].bias.data.copy_(src_pred["net.4.bias"])
        print(f"  Warm-start: copied predictor backbone (first {old_w.shape[1]} of {new_w.shape[1]} input cols)")
    elif src_pred and not model.td_jepa:
        model.predictor.load_state_dict(src_pred, strict=True)
        print(f"  Warm-start: copied predictor (full)")

    # 4. C-JEPA: initialize split_head and merge_head as identity
    if model.c_jepa:
        nn.init.eye_(model.split_head.weight)
        nn.init.eye_(model.merge_head.weight)
        print(f"  Warm-start: initialized split_head & merge_head as identity matrices")

    # 5. Copy aux_head if present
    if src_aux and model.aux_head is not None:
        model.aux_head.load_state_dict(src_aux, strict=True)
        print(f"  Warm-start: copied aux_head")

    return {"obs_mean": src_obs_mean, "obs_std": src_obs_std}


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
    c_jepa: bool = False,
    c_jepa_mask_prob: float = 0.3,
    td_jepa: bool = False,
    warm_start_jepa: str | None = None,
    attention: bool = False,
    d_model: int = 64,
    n_heads: int = 4,
    n_attn_layers: int = 1,
    freeze_encoder: bool = False,
    encoder_lr: float | None = None,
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
            c_jepa=c_jepa,
            c_jepa_mask_prob=c_jepa_mask_prob,
            td_jepa=td_jepa,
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
            c_jepa=c_jepa,
            c_jepa_mask_prob=c_jepa_mask_prob,
            td_jepa=td_jepa,
        ).to(device)

    params = model.count_parameters()
    print(f"Model parameters: {params}")

    # Freeze encoder if requested (V-JEPA 2-AC paradigm: only train new components)
    if freeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad = False
        for p in model.target_encoder.net.parameters():
            p.requires_grad = False
        print("Froze encoder and target encoder")

    # Build optimizer with optional differential LR
    param_groups = []
    new_params = []  # C-JEPA/TD-JEPA new components
    existing_params = []  # predictor backbone + aux_head

    if freeze_encoder:
        # Only train new components + predictor + aux_head
        if model.c_jepa:
            new_params.extend(model.split_head.parameters())
            new_params.extend(model.merge_head.parameters())
            new_params.extend(model.opp_reconstruct.parameters())
        if model.td_jepa and hasattr(model.predictor, 'opp_encoder'):
            new_params.extend(model.predictor.opp_encoder.parameters())
            # Predictor existing layers
            existing_params.extend(model.predictor.net.parameters())
        if model.aux_head is not None:
            existing_params.extend(model.aux_head.parameters())

        new_lr = lr
        existing_lr = encoder_lr if encoder_lr is not None else lr * 0.1
        param_groups = []
        if new_params:
            param_groups.append({'params': new_params, 'lr': new_lr})
        if existing_params:
            param_groups.append({'params': existing_params, 'lr': existing_lr})
        if not param_groups:
            # Fallback: train everything not frozen
            param_groups = [{'params': filter(lambda p: p.requires_grad, model.parameters()), 'lr': lr}]
        optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
        print(f"Optimizer: new_params lr={new_lr}, existing_params lr={existing_lr}")
    else:
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr,
            weight_decay=1e-4,
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Warm-start from existing checkpoint if requested
    obs_mean = dataset.obs_mean
    obs_std = dataset.obs_std
    if warm_start_jepa is not None:
        ws_info = _warm_start_c_td_model(warm_start_jepa, model, device)
        if ws_info.get("obs_mean") is not None:
            obs_mean = ws_info["obs_mean"]
            obs_std = ws_info["obs_std"]
        print(f"Warm-started from {warm_start_jepa}")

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
            epoch_cjepa = result.get("c_jepa_loss", 0.0)
            if isinstance(epoch_cjepa, torch.Tensor):
                epoch_cjepa = epoch_cjepa.item()
            n_batches += 1
            global_step += 1

            if global_step % log_interval == 0:
                aux_str = f" aux={epoch_aux:.4f}" if aux_weight > 0 else ""
                opp_str = f" opp={epoch_opp:.4f}" if opponent_weight > 0 else ""
                c_jepa_str = f" cjepa={epoch_cjepa:.4f}" if c_jepa else ""
                print(
                    f"  step {global_step}: loss={loss.item():.4f} "
                    f"pred={result['pred_loss'].item():.4f} "
                    f"vicreg={result['vicreg_loss'].item():.4f}"
                    f"{aux_str}{opp_str}{c_jepa_str} "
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
        "c_jepa": model.c_jepa,
        "c_jepa_mask_prob": model.c_jepa_mask_prob,
        "td_jepa": model.td_jepa,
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
    parser.add_argument("--c-jepa", action="store_true",
                        help="Enable C-JEPA object-level latent masking (split z into z_self + z_opp, randomly mask z_opp)")
    parser.add_argument("--c-jepa-mask-prob", type=float, default=0.3,
                        help="Probability of masking z_opp each training step (default 0.3)")
    parser.add_argument("--td-jepa", action="store_true",
                        help="Enable TD-JEPA policy-conditioned predictor (conditions on opponent obs)")
    parser.add_argument("--warm-start-jepa", type=str, default=None,
                        help="Path to existing JEPA checkpoint for warm-starting C-JEPA+TD-JEPA model (copies encoder, target_encoder, aux_head, compatible predictor weights)")
    parser.add_argument("--freeze-encoder", action="store_true",
                        help="Freeze encoder and target encoder during training (V-JEPA 2-AC paradigm). Only train new C-JEPA/TD-JEPA components + predictor + aux_head.")
    parser.add_argument("--encoder-lr", type=float, default=None,
                        help="Learning rate for existing predictor + aux_head params when --freeze-encoder is used (default: lr * 0.1)")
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
        c_jepa=args.c_jepa,
        c_jepa_mask_prob=args.c_jepa_mask_prob,
        td_jepa=args.td_jepa,
        warm_start_jepa=args.warm_start_jepa,
        freeze_encoder=args.freeze_encoder,
        encoder_lr=args.encoder_lr,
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
