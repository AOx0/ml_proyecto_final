"""
Attention-augmented encoder for SmeshLite.

Splits the 53-dim observation into self-features (41-dim: self state +
stage + sensors) and opponent-features (12-dim), then uses cross-attention
so the agent can learn to *observe* what the opponent is doing and adapt
its strategy accordingly.

Architecture:
  obs (53-dim)
    |
    +---> self_proj (41 -> d_model)  ---->  query
    +---> opp_proj  (12 -> d_model)  ---->  key, value
    |
    v
  Cross-Attention(query=self, kv=opp)
    |
    v
  attend_self = self_features + attended_opp_context
    |
    v
  [MLP] --> z (latent, 64 dim)

This allows the agent to learn opponent-specific strategies without
explicitly knowing which opponent it faces -- it discovers patterns
through attention.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SmeshAttentionEncoder(nn.Module):
    """
    Attention-augmented encoder that observes the opponent.

    Splits the 53-dim obs into self-features (41-dim) and opponent-features
    (12-dim), projects both to d_model, then uses cross-attention where
    self-features attend to opponent-features. The attended context is
    concatenated with self-features and passed through an MLP.

    This lets the agent learn to detect opponent behavior patterns
    (aggressive approach, passive, edge-recovery, etc.) and adapt its
    policy accordingly -- without needing to know which opponent it faces.
    """

    SELF_DIM = 12  # obs[0:12]  self character state
    OPP_DIM = 12   # obs[12:24] opponent character state
    STAGE_DIM = 5   # obs[24:29] stage bounds
    SENSOR_DIM = 24 # obs[29:53] platform sensors

    def __init__(
        self,
        obs_dim: int = 53,
        latent_dim: int = 64,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 1,
        mlp_hidden: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.latent_dim = latent_dim
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_attn_layers = n_layers
        self.mode = "attention"

        # Input dimensions
        self_in = self.SELF_DIM + self.STAGE_DIM + self.SENSOR_DIM  # 12+5+24=41
        opp_in = self.OPP_DIM  # 12

        # Project self and opponent features to d_model
        self.self_proj = nn.Linear(self_in, d_model)
        self.opp_proj = nn.Linear(opp_in, d_model)

        # Cross-attention layers: self attends to opponent
        self.attn_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 4,
                dropout=dropout,
                batch_first=True,
                norm_first=True,  # Pre-norm for stability
            )
            for _ in range(n_layers)
        ])

        # Layer norm for residual
        self.self_norm = nn.LayerNorm(d_model)

        # Combine attended self-features + original self-proj -> latent
        combined_dim = d_model * 2  # attended_self + self_proj (residual)
        self.to_latent = nn.Sequential(
            nn.Linear(combined_dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, latent_dim),
        )

    def forward(self, obs: torch.Tensor, hidden: torch.Tensor | None = None):
        """
        Forward pass.

        Args:
            obs: (B, 53) or (B, 1, 53) full observation
            hidden: unused (compatibility with SmeshEncoder interface)

        Returns:
            z: (B, latent_dim) latent representation
            hidden: None (no recurrence)
        """
        # Handle sequence input: (B, T, 53) -> use last frame
        if obs.dim() == 3:
            obs = obs[:, -1, :]  # (B, 53)

        # Split observation
        self_feat = torch.cat([
            obs[:, :self.SELF_DIM],          # self character (12)
            obs[:, self.SELF_DIM + self.OPP_DIM:],  # stage + sensors (5+24=29)
        ], dim=-1)  # (B, 41)

        opp_feat = obs[:, self.SELF_DIM:self.SELF_DIM + self.OPP_DIM]  # (B, 12)

        # Project to d_model
        self_tok = self.self_proj(self_feat)  # (B, d_model)
        opp_tok = self.opp_proj(opp_feat)    # (B, d_model)

        # Reshape for transformer: (B, 1, d_model) -- single token each
        self_seq = self_tok.unsqueeze(1)  # (B, 1, d_model)
        opp_seq = opp_tok.unsqueeze(1)    # (B, 1, d_model)

        # Cross-attention: self attends to opponent
        # Concatenate self + opponent as a 2-token sequence
        # Self is query, both are key/value
        combined_seq = torch.cat([self_seq, opp_seq], dim=1)  # (B, 2, d_model)

        for attn_layer in self.attn_layers:
            combined_seq = attn_layer(combined_seq)

        # Extract attended self token
        attended_self = combined_seq[:, 0, :]  # (B, d_model)

        # Residual connection with original self projection
        self_with_residual = self.self_norm(self_tok + attended_self)  # (B, d_model)

        # Combine attended + residual
        combined = torch.cat([self_with_residual, self_tok], dim=-1)  # (B, d_model*2)

        # Project to latent
        z = self.to_latent(combined)  # (B, latent_dim)

        return z, None  # No hidden state (compatibility)


class SmeshAttentionTargetEncoder(nn.Module):
    """EMA-updated target encoder for JEPA training with attention.

    Same architecture as SmeshAttentionEncoder but with stop-gradient.
    """

    def __init__(self, encoder: SmeshAttentionEncoder) -> None:
        super().__init__()
        self.encoder = encoder
        # Stop gradient on all parameters
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, obs: torch.Tensor, hidden: torch.Tensor | None = None):
        return self.encoder(obs, hidden)

    @torch.no_grad()
    def ema_update(self, source_encoder: SmeshAttentionEncoder, tau: float = 0.996):
        """EMA update target encoder from source encoder."""
        for p_src, p_tgt in zip(source_encoder.parameters(), self.parameters()):
            p_tgt.data.mul_(tau).add_(p_src.data, alpha=1.0 - tau)
