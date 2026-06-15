"""
JEPA (Joint-Embedding Predictive Architecture) for SmeshLite.

Components:
  - SmeshEncoder: obs sequence -> latent z (MLP or GRU)
  - SmeshTargetEncoder: EMA-updated target encoder (stop-gradient)
  - SmeshPredictor: (z_t, a_t) -> z_{t+1} predicted
  - VICRegLoss: variance-invariance-covariance regularization
  - SmeshJEPA: combined model for training

Architecture:
  obs_t (53 floats, normalized)
       |
    [Encoder (GRU/MLP)] -----> z_t (latent, 64 dim)
       |                           |
       |                    a_t (8 bits: 2 players x 4 buttons)
       |                           |
       |                           v
       |                    [Predictor] -----> z_{t+1}_pred
       |
       v
    [Target Encoder (EMA)] -----> z_{t+1} (stop-gradient)

  Loss = pred_weight * ||z_{t+1}_pred - sg(z_{t+1})||^2
       + vicreg_weight * VICReg(z_t)
       + sum_k multi_step_weights[k] * ||z_{t+k}_pred - sg(z_{t+k})||^2

CPU-only, ~50K params, trains in hours on Ryzen.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ctx:annotate SmeshEncoder
class SmeshEncoder(nn.Module):
    """
    Encode observation(s) into a latent vector.

    Modes:
      'mlp': single-frame encoder, obs -> z  (no history)
      'gru': recurrent encoder, (obs_1, ..., obs_K) -> z  (handles partial obs)
    """

    def __init__(
        self,
        obs_dim: int = 53,
        latent_dim: int = 64,
        hidden_dim: int = 128,
        mode: str = "gru",
        history_len: int = 8,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.latent_dim = latent_dim
        self.mode = mode
        self.history_len = history_len

        if mode == "mlp":
            self.net = nn.Sequential(
                nn.Linear(obs_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, latent_dim),
            )
        elif mode == "gru":
            self.gru = nn.GRU(
                input_size=obs_dim,
                hidden_size=hidden_dim,
                num_layers=1,
                batch_first=True,
            )
            self.proj = nn.Linear(hidden_dim, latent_dim)
        else:
            raise ValueError(f"mode must be 'mlp' or 'gru', got {mode!r}")

    def forward(self, obs: torch.Tensor, hidden: torch.Tensor | None = None,
               return_all: bool = False):
        """
        Args:
            obs: (B, obs_dim) for mlp, or (B, T, obs_dim) for gru.
                 If (B, obs_dim) in gru mode, treated as T=1.
            hidden: (1, B, hidden_dim) GRU state, or None.
            return_all: If True and GRU mode, return latents for every
                        timestep (B, T, latent_dim) instead of just the
                        last one. Used for sequence-level BC and episode-aware
                        A2C. Default False for backward compat.

        Returns:
            z: (B, latent_dim) or (B, T, latent_dim) if return_all
            new_hidden: (1, B, hidden_dim) or None (mlp mode)
        """
        if self.mode == "mlp":
            if return_all and obs.dim() == 3:
                # For MLP, all timesteps are independent anyway
                B, T, D = obs.shape
                z = self.net(obs.reshape(B * T, D))  # (B*T, latent)
                z = z.reshape(B, T, -1)  # (B, T, latent)
                return z, None
            return self.net(obs), None
        else:
            if obs.dim() == 2:
                obs = obs.unsqueeze(1)  # (B, 1, obs_dim)
            out, new_hidden = self.gru(obs, hidden)
            # return_all: return latents for every timestep (B, T, latent_dim)
            #             needed for sequence-level BC and episode-aware A2C
            # default:    return only last timestep (B, latent_dim)
            #             used for JEPA pretraining and single-frame inference
            if return_all:
                z = self.proj(out)  # (B, T, latent_dim)
            else:
                z = self.proj(out[:, -1, :])  # (B, latent_dim)
            return z, new_hidden


# ctx:annotate SmeshTargetEncoder
class SmeshTargetEncoder(nn.Module):
    """Target encoder with EMA updates. Same architecture as the online encoder.

    Supports both SmeshEncoder (MLP/GRU) and SmeshAttentionEncoder.
    """

    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        # Check encoder type
        from src.models.attention_encoder import SmeshAttentionEncoder
        if isinstance(encoder, SmeshAttentionEncoder):
            # Build fresh attention encoder with same architecture
            self.net = SmeshAttentionEncoder(
                obs_dim=encoder.obs_dim,
                latent_dim=encoder.latent_dim,
                d_model=encoder.d_model,
                n_heads=encoder.n_heads,
                n_layers=encoder.n_attn_layers,
                mlp_hidden=encoder.to_latent[0].out_features,
            )
            self._is_attention = True
        elif isinstance(encoder, SmeshEncoder):
            # Build a fresh encoder with same architecture
            hidden_dim = self._infer_hidden_dim(encoder)
            self.net = SmeshEncoder(
                obs_dim=encoder.obs_dim,
                latent_dim=encoder.latent_dim,
                hidden_dim=hidden_dim,
                mode=encoder.mode,
                history_len=encoder.history_len,
            )
            self._is_attention = False
        else:
            raise ValueError(f"Unsupported encoder type: {type(encoder)}")
        # Copy weights from online encoder
        self.net.load_state_dict(encoder.state_dict())
        # Freeze all parameters
        for p in self.net.parameters():
            p.requires_grad = False

    @staticmethod
    def _infer_hidden_dim(encoder: SmeshEncoder) -> int:
        """Derive hidden_dim from the encoder's actual parameters."""
        if encoder.mode == "mlp":
            return encoder.net[0].out_features
        else:
            return encoder.gru.hidden_size

    def forward(self, obs: torch.Tensor, hidden: torch.Tensor | None = None):
        return self.net(obs, hidden)

    @torch.no_grad()
    def update_ema(self, encoder: nn.Module, momentum: float = 0.996):
        """EMA update: target = momentum * target + (1 - momentum) * online."""
        for p_t, p_o in zip(self.net.parameters(), encoder.parameters()):
            p_t.data.mul_(momentum).add_(p_o.data, alpha=1.0 - momentum)


# ctx:annotate SmeshPredictor
class SmeshPredictor(nn.Module):
    """Predict next latent from current latent + actions (both players).

    Two modes:
      'standard': unconditional T(z, a) -> z'
      'td_jepa': policy-conditioned T(z, a, z_opp) -> z'
        where z_opp encodes opponent style/policy, enabling
        zero-shot opponent adaptation (TD-JEPA, Bagatella et al. 2026).
    """

    def __init__(
        self,
        latent_dim: int = 64,
        action_dim: int = 8,
        hidden_dim: int = 128,
        mode: str = "standard",
        opp_latent_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.opp_latent_dim = opp_latent_dim or latent_dim // 2

        if mode == "td_jepa":
            # TD-JEPA: policy-conditioned predictor
            # T(z_self, a, z_opp) -> z'_self
            # z_opp is a learned opponent embedding from the observation
            self.opp_encoder = nn.Sequential(
                nn.Linear(12, hidden_dim // 2),  # 12-dim opponent obs fields
                nn.GELU(),
                nn.Linear(hidden_dim // 2, self.opp_latent_dim),
            )
            self.net = nn.Sequential(
                nn.Linear(latent_dim + action_dim + self.opp_latent_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, latent_dim),
            )
        else:
            # Standard: T(z, a) -> z'
            self.net = nn.Sequential(
                nn.Linear(latent_dim + action_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, latent_dim),
            )

    def forward(self, z: torch.Tensor, action: torch.Tensor, opp_obs: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            z: (B, latent_dim) current latent
            action: (B, action_dim) action vector (both players)
            opp_obs: (B, 12) opponent observation fields (only for td_jepa mode)
        Returns:
            z_pred: (B, latent_dim) predicted next latent
        """
        if self.mode == "td_jepa" and opp_obs is not None:
            z_opp = self.opp_encoder(opp_obs)  # (B, opp_latent_dim)
            return self.net(torch.cat([z, action, z_opp], dim=-1))
        return self.net(torch.cat([z, action], dim=-1))


# ctx:annotate VICRegLoss
class VICRegLoss(nn.Module):
    """Variance-Invariance-Covariance regularization to prevent collapse.

    Loss = var_weight * max(0, threshold - std(z)) + cov_weight * off_diag_cov(z)^2

    This prevents representational collapse without needing negative pairs.
    """

    def __init__(
        self,
        var_weight: float = 25.0,
        cov_weight: float = 1.0,
        var_threshold: float = 1.0,
    ) -> None:
        super().__init__()
        self.var_weight = var_weight
        self.cov_weight = cov_weight
        self.var_threshold = var_threshold

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: (B, D) latent representations
        Returns:
            scalar loss
        """
        B, D = z.shape
        # Variance term: penalize dimensions with std < threshold
        std_z = torch.sqrt(z.var(dim=0) + 1e-4)
        var_loss = torch.mean(F.relu(self.var_threshold - std_z))
        # Covariance term: penalize off-diagonal correlations
        z_centered = z - z.mean(dim=0)
        cov_z = (z_centered.T @ z_centered) / (B - 1)
        diag_mask = torch.eye(D, device=z.device).bool()
        cov_loss = cov_z[~diag_mask].pow(2).sum() / D
        return self.var_weight * var_loss + self.cov_weight * cov_loss


# ctx:annotate AuxiliaryHead
class AuxiliaryHead(nn.Module):
    """Auxiliary regression/classification head on top of JEPA encoder.

    Trained jointly with the JEPA objective to prevent representation
    collapse and anchor the encoder to preserve task-relevant distinctions.

    Based on Yu et al. 2025 'No Unhealthy Representation Collapse' theorem:
    if an auxiliary head can perfectly predict some function of observations,
    then non-bisimilar observations cannot map to the same latent.

    For SmeshLite: predicts player 0's 4 binary actions (BCE loss).
    """

    def __init__(self, latent_dim: int = 64, aux_dim: int = 4, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, aux_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Returns (B, aux_dim) or (B, T, aux_dim) raw logits."""
        return self.net(z)


# ctx:annotate OpponentHead
class OpponentHead(nn.Module):
    """Predict opponent (P1) actions from latent state z.

    Enables opponent modeling for MPC planning: instead of assuming
    P1 does nothing (zeros), the planner can predict and condition on
    likely P1 responses. Inspired by COMBAT (Agarwal 2026) which shows
    opponent behavior emerges implicitly in world models conditioned
    on player actions only.

    For SmeshLite: predicts P1's 4 binary action buttons from z_t.
    BCE loss, trained jointly with the JEPA objective.
    """

    def __init__(self, latent_dim: int = 64, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),  # P1 has 4 binary buttons
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Returns (B, 4) or (B, T, 4) raw logits for P1 actions."""
        return self.net(z)


# ctx:annotate SmeshJEPA
class SmeshJEPA(nn.Module):
    """Full JEPA training model for SmeshLite.

    Multi-step prediction: the predictor rolls out K steps ahead,
    predicting z_{t+k} from z_t and the sequence of actions a_t..a_{t+k-1}.
    Each step-k prediction is weighted by multi_step_weights[k].

    Optional auxiliary head: predicts a function of observations (e.g.,
    actions) from the latent to anchor the representation and prevent
    collapse. Loss: L_total = L_pred + vicreg_w * L_vicreg + aux_w * L_aux.

    C-JEPA extension (Nam/LeCun, ICML 2026): split latent into z_self + z_opp,
    randomly mask z_opp during training to force counterfactual interaction
    reasoning. The predictor must infer opponent dynamics from z_self + actions.

    TD-JEPA extension (Bagatella et al., ICLR 2026): policy-conditioned predictor
    T(z, a, z_opp_policy) -> z' where z_opp_policy encodes opponent style.
    Enables zero-shot opponent adaptation via successor features.
    """

    def __init__(
        self,
        obs_dim: int = 53,
        action_dim: int = 8,       # 2 players * 4 buttons
        latent_dim: int = 64,
        hidden_dim: int = 128,
        encoder_mode: str = "gru",
        history_len: int = 8,
        ema_momentum: float = 0.996,
        pred_weight: float = 1.0,
        vicreg_weight: float = 0.1,
        multi_step_weights: dict | None = None,
        aux_weight: float = 0.0,      # weight for auxiliary loss (0 = disabled)
        aux_dim: int = 4,             # output dim of auxiliary head (P0 action buttons)
        opponent_weight: float = 0.0,  # weight for opponent prediction loss (0 = disabled)
        encoder: nn.Module | None = None,  # custom encoder (e.g. SmeshAttentionEncoder)
        # --- C-JEPA parameters ---
        c_jepa: bool = False,         # enable object-level latent masking
        c_jepa_mask_prob: float = 0.3, # probability of masking z_opp each training step
        # --- TD-JEPA parameters ---
        td_jepa: bool = False,         # enable policy-conditioned predictor
    ) -> None:
        super().__init__()
        if encoder is not None:
            self.encoder = encoder
        else:
            self.encoder = SmeshEncoder(obs_dim, latent_dim, hidden_dim, encoder_mode, history_len)
        self.target_encoder = SmeshTargetEncoder(self.encoder)

        # C-JEPA: split latent into z_self and z_opp
        self.c_jepa = c_jepa
        self.c_jepa_mask_prob = c_jepa_mask_prob
        if c_jepa:
            # Split latent_dim into self and opponent components
            self.z_self_dim = latent_dim // 2
            self.z_opp_dim = latent_dim - self.z_self_dim
            # Projection heads to split/merge latents
            self.split_head = nn.Linear(latent_dim, latent_dim, bias=False)
            self.merge_head = nn.Linear(latent_dim, latent_dim, bias=False)
            # C-JEPA reconstruction head: predict masked z_opp from z_self + actions
            self.opp_reconstruct = nn.Sequential(
                nn.Linear(self.z_self_dim + action_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, self.z_opp_dim),
            )
        else:
            self.z_self_dim = latent_dim
            self.z_opp_dim = 0

        # TD-JEPA: policy-conditioned predictor
        self.td_jepa = td_jepa
        predictor_mode = "td_jepa" if td_jepa else "standard"
        self.predictor = SmeshPredictor(latent_dim, action_dim, hidden_dim, mode=predictor_mode)

        self.vicreg = VICRegLoss()
        self.ema_momentum = ema_momentum
        self.pred_weight = pred_weight
        self.vicreg_weight = vicreg_weight
        # Multi-step prediction weights: {1: 1.0, 4: 0.5, 16: 0.25} by default
        self.multi_step_weights = multi_step_weights or {1: 1.0, 4: 0.5, 16: 0.25}
        self.action_dim = action_dim
        self.aux_weight = aux_weight

        # Auxiliary head (only active when aux_weight > 0)
        self.aux_head = AuxiliaryHead(latent_dim, aux_dim, hidden_dim // 2) if aux_weight > 0 else None

        # Opponent head (predicts P1 actions from z, for opponent modeling in MPC)
        self.opponent_weight = opponent_weight
        self.opponent_head = OpponentHead(latent_dim, hidden_dim // 2) if opponent_weight > 0 else None

    def forward(
        self,
        obs_seq: torch.Tensor,
        actions: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Compute all JEPA losses over a sequence.

        Args:
            obs_seq: (B, T, obs_dim) observation sequence, normalized
            actions: (B, T, action_dim) action sequence (both players)

        Returns:
            dict with keys:
                loss: total weighted loss (scalar)
                pred_loss: weighted prediction loss
                vicreg_loss: VICReg regularization
                pred_losses: dict mapping step-k to raw prediction loss
        """
        B, T, _ = obs_seq.shape
        max_k = max(self.multi_step_weights.keys())
        assert T > max_k, f"Sequence length {T} must exceed max prediction step {max_k}"

        # Encode all timesteps with target encoder (no grad)
        with torch.no_grad():
            target_z_list = []
            target_hidden = None
            for t in range(T):
                z_t, target_hidden = self.target_encoder(
                    obs_seq[:, t, :].unsqueeze(1), hidden=target_hidden
                )
                # Ensure z_t is 2D: (B, latent_dim)
                if z_t.dim() == 3:
                    z_t = z_t.squeeze(1)
                target_z_list.append(z_t)
            target_z_all = torch.stack(target_z_list, dim=1)  # (B, T, latent_dim)

        # Encode starting point with online encoder
        z_0, encoder_hidden = self.encoder(obs_seq[:, 0, :].unsqueeze(1))
        if z_0.dim() == 3:
            z_0 = z_0.squeeze(1)  # (B, latent_dim)

        # C-JEPA: split z_0 into z_self + z_opp, optionally mask z_opp
        if self.c_jepa:
            z_split = self.split_head(z_0)  # (B, latent_dim)
            z_self = z_split[:, :self.z_self_dim]
            z_opp = z_split[:, self.z_self_dim:]
            # Randomly mask z_opp during training
            mask = (torch.rand(z_0.shape[0], 1, device=z_0.device) < self.c_jepa_mask_prob).float()
            z_opp_masked = z_opp * (1.0 - mask)  # zero out z_opp when masked
            z_0_for_pred = self.merge_head(torch.cat([z_self, z_opp_masked], dim=-1))
            # C-JEPA reconstruction loss: predict z_opp from z_self + action
            if mask.sum() > 0:
                z_opp_recon = self.opp_reconstruct(torch.cat([z_self, actions[:, 0, :]], dim=-1))
                c_jepa_loss = F.mse_loss(z_opp_recon[mask.squeeze() > 0], z_opp[mask.squeeze() > 0])
            else:
                c_jepa_loss = torch.tensor(0.0, device=z_0.device)
        else:
            z_0_for_pred = z_0
            c_jepa_loss = torch.tensor(0.0, device=z_0.device)

        # Multi-step prediction rollout
        pred_losses = {}
        z_current = z_0_for_pred
        for k in range(1, max_k + 1):
            # TD-JEPA: pass opponent obs to predictor if available
            opp_obs = obs_seq[:, k - 1, 12:24] if self.td_jepa and obs_seq.shape[-1] >= 24 else None
            # C-JEPA: apply masking during rollout too
            if self.c_jepa and k > 1:
                z_split = self.split_head(z_current)
                z_self = z_split[:, :self.z_self_dim]
                z_opp = z_split[:, self.z_self_dim:]
                z_opp_masked = z_opp * (1.0 - mask)  # same mask as step 1
                z_current = self.merge_head(torch.cat([z_self, z_opp_masked], dim=-1))
            z_pred = self.predictor(z_current, actions[:, k - 1, :], opp_obs=opp_obs)
            # Target: stop-gradient z_{t+k} from target encoder
            target_k = target_z_all[:, k, :].detach()
            step_loss = F.mse_loss(z_pred, target_k)
            pred_losses[k] = step_loss
            # Continue rollout for next step
            z_current = z_pred  # no stop-gradient in rollout

        # Weight the multi-step losses
        weighted_pred_loss = sum(
            self.multi_step_weights.get(k, 0.0) * loss
            for k, loss in pred_losses.items()
        )

        # VICReg on the initial online encoding
        vicreg_loss = self.vicreg(z_0)

        # Auxiliary loss (optional): predict task-relevant signal from latent
        aux_loss = torch.tensor(0.0, device=obs_seq.device)
        opponent_loss = torch.tensor(0.0, device=obs_seq.device)
        need_online_encode = (self.aux_head is not None and self.aux_weight > 0) or \
                             (self.opponent_head is not None and self.opponent_weight > 0)
        online_z_all = None

        if need_online_encode:
            # Encode all timesteps with online encoder for aux/opponent prediction
            online_z_list = []
            online_hidden = None
            for t in range(T):
                z_t, online_hidden = self.encoder(
                    obs_seq[:, t, :].unsqueeze(1), hidden=online_hidden
                )
                if z_t.dim() == 3:
                    z_t = z_t.squeeze(1)
                online_z_list.append(z_t)
            online_z_all = torch.stack(online_z_list, dim=1)  # (B, T, latent_dim)

        if self.aux_head is not None and self.aux_weight > 0:
            aux_logits = self.aux_head(online_z_all)  # (B, T, aux_dim)
            # Target: player 0's 4 buttons from the action sequence
            aux_target = actions[:, :, :4]  # first 4 dims = P0 actions
            aux_loss = F.binary_cross_entropy_with_logits(aux_logits, aux_target)

        if self.opponent_head is not None and self.opponent_weight > 0:
            # Predict P1's 4 buttons from latent
            opp_logits = self.opponent_head(online_z_all)  # (B, T, 4)
            opp_target = actions[:, :, 4:8]  # last 4 dims = P1 actions
            opponent_loss = F.binary_cross_entropy_with_logits(opp_logits, opp_target)

        total_loss = (
            self.pred_weight * weighted_pred_loss
            + self.vicreg_weight * vicreg_loss
            + self.aux_weight * aux_loss
            + self.opponent_weight * opponent_loss
            + c_jepa_loss  # C-JEPA reconstruction loss (0 if not enabled)
        )

        return {
            "loss": total_loss,
            "pred_loss": weighted_pred_loss,
            "vicreg_loss": vicreg_loss,
            "aux_loss": aux_loss.item() if isinstance(aux_loss, torch.Tensor) and aux_loss.requires_grad else aux_loss,
            "opponent_loss": opponent_loss.item() if isinstance(opponent_loss, torch.Tensor) and opponent_loss.requires_grad else opponent_loss,
            "c_jepa_loss": c_jepa_loss.item() if isinstance(c_jepa_loss, torch.Tensor) and c_jepa_loss.requires_grad else c_jepa_loss,
            "pred_losses": {k: v.item() for k, v in pred_losses.items()},
        }

    @torch.no_grad()
    def update_target_encoder(self):
        """EMA update of target encoder from online encoder."""
        self.target_encoder.update_ema(self.encoder, self.ema_momentum)

    def encode(self, obs: torch.Tensor, hidden: torch.Tensor | None = None):
        """Convenience: encode a single observation (for inference)."""
        return self.encoder(obs, hidden)

    def predict(self, z: torch.Tensor, action: torch.Tensor):
        """Convenience: predict next latent (for inference)."""
        return self.predictor(z, action)

    def count_parameters(self) -> dict[str, int]:
        """Count trainable parameters per component."""
        counts = {
            "encoder": sum(p.numel() for p in self.encoder.parameters()),
            "predictor": sum(p.numel() for p in self.predictor.parameters()),
            "target_encoder": sum(p.numel() for p in self.target_encoder.parameters()),
        }
        if self.aux_head is not None:
            counts["aux_head"] = sum(p.numel() for p in self.aux_head.parameters())
        if self.opponent_head is not None:
            counts["opponent_head"] = sum(p.numel() for p in self.opponent_head.parameters())
        counts["total_trainable"] = sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )
        return counts
