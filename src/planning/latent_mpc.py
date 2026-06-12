"""
Latent-space Model Predictive Control (MPC) using the JEPA predictor.

At each frame:
  1. Encode current obs -> z_t via JEPA encoder
  2. Sample N candidate action sequences (H steps, each 4-binary)
  3. Roll out each sequence in latent space via SmeshPredictor
  4. Score each rollout using a learned reward head (z -> r)
  5. Pick the first action of the best sequence (CEM refinement)
  6. Execute, observe new state, replan

Action space: MultiBinary(4) = 16 possible actions per step.
With H=5 and N=256 samples, CEM converges to good plans in ~3 iterations.

Architecture additions:
  - RewardHead: z -> scalar predicted reward (trained on DenseReward data)
  - LatentPlanner: CEM-based MPC over action sequences in latent space

Based on:
  - TD-MPC2 (Hansen 2023): latent dynamics + value function + MPPI planning
  - C-JEPA (Nam 2026): latent MPC for Push-T with 8x speedup
  - Value-Guided JEPA (Destrade/LeCun 2025): IQL-shaped representations for planning
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from smeshlite.core.brain import InputState


# ctx:annotate RewardHead
class RewardHead(nn.Module):
    """Predict scalar reward from latent state z.

    Trained jointly with JEPA or fine-tuned from offline reward data.
    """

    def __init__(self, latent_dim: int = 64, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: (B, latent_dim) -> (B,) predicted reward"""
        return self.net(z).squeeze(-1)


# ctx:annotate ValueHeadLatent
class ValueHeadLatent(nn.Module):
    """Predict state value from latent z (for terminal value in MPC).

    Used in TD-MPC2 style: short-horizon MPC + terminal value function.
    """

    def __init__(self, latent_dim: int = 64, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: (B, latent_dim) -> (B,) predicted value"""
        return self.net(z).squeeze(-1)


# ctx:annotate LatentPlanner
class LatentPlanner:
    """CEM-based MPC planner in JEPA latent space.

    At each call:
      1. Sample N candidate action sequences of length H
      2. Roll out each in latent space using the predictor
      3. Score using reward head (cumulative) + terminal value
      4. Refine via CEM: keep top K elites, refit distribution
      5. Return best first action

    For MultiBinary(4): 16 possible actions per step.
    CEM samples from independent Bernoulli per button per step.
    """

    ALL_ACTIONS = None  # precomputed (16, 4) all binary combos

    def __init__(
        self,
        encoder: nn.Module,
        predictor: nn.Module,
        reward_head: nn.Module,
        value_head: ValueHeadLatent | None = None,
        horizon: int = 5,
        n_samples: int = 256,
        n_elites: int = 32,
        n_iterations: int = 3,
        gamma: float = 0.99,
        device: str = "cpu",
    ) -> None:
        self.encoder = encoder
        self.predictor = predictor
        self.reward_head = reward_head
        self.value_head = value_head
        self.horizon = horizon
        self.n_samples = n_samples
        self.n_elites = n_elites
        self.n_iterations = n_iterations
        self.gamma = gamma
        self.device = device

        # Precompute all 16 possible binary actions (4,)
        if LatentPlanner.ALL_ACTIONS is None:
            actions = []
            for i in range(16):
                a = [(i >> j) & 1 for j in range(4)]
                actions.append(a)
            LatentPlanner.ALL_ACTIONS = torch.tensor(actions, dtype=torch.float32)

        # CEM state: Bernoulli probabilities per (step, button)
        self._probs = torch.ones(horizon, 4, device=device) * 0.5
        self._hidden = None  # GRU hidden state

    def reset(self):
        self._probs = torch.ones(self.horizon, 4, device=self.device) * 0.5
        self._hidden = None

    @torch.no_grad()
    def plan(self, obs: np.ndarray, obs_mean: np.ndarray | None = None, obs_std: np.ndarray | None = None) -> np.ndarray:
        """Plan best first action given current observation.

        Args:
            obs: (53,) raw observation
            obs_mean: (53,) normalization mean (optional)
            obs_std: (53,) normalization std (optional)

        Returns:
            action: (4,) binary action
        """
        # Normalize and encode
        obs_t = torch.from_numpy(obs).float().to(self.device)
        if obs_mean is not None:
            obs_t = (obs_t - torch.from_numpy(obs_mean).float().to(self.device)) / \
                    (torch.from_numpy(obs_std).float().to(self.device) + 1e-8)

        if self.encoder.mode == "gru":
            z, self._hidden = self.encoder(obs_t.unsqueeze(0).unsqueeze(0), self._hidden)
            z = z.squeeze(0).squeeze(0)  # (latent_dim,)
        else:
            z = self.encoder(obs_t.unsqueeze(0))[0].squeeze(0)  # (latent_dim,)

        # CEM iterations
        probs = self._probs.clone()  # (H, 4)
        all_actions = LatentPlanner.ALL_ACTIONS.to(self.device)  # (16, 4)

        for cem_iter in range(self.n_iterations):
            # Sample N action sequences from current Bernoulli distribution
            # For each step, sample from Bernoulli(probs[h])
            # Shape: (N, H, 4)
            sequences = torch.bernoulli(probs.unsqueeze(0).expand(self.n_samples, -1, -1))

            # Roll out each sequence in latent space
            # We need to expand z to (N, latent_dim) and roll each independently
            z_batch = z.unsqueeze(0).expand(self.n_samples, -1)  # (N, latent_dim)
            cumulative_reward = torch.zeros(self.n_samples, device=self.device)

            z_current = z_batch.clone()
            for h in range(self.horizon):
                # Predict reward at current latent
                r = self.reward_head(z_current)  # (N,)
                cumulative_reward += (self.gamma ** h) * r

                # Predict next latent given current z and action
                # For P0-only actions: we need to pad to action_dim=8
                # (P0 actions are the first 4 bits, P1 is opponent's -- we don't know it)
                # Option 1: use only P0 actions (4 bits) and train predictor on P0-only
                # Option 2: assume P1 does nothing (zeros for P1)
                # We use option 2 for simplicity: pad P1 with zeros
                action_h = sequences[:, h, :]  # (N, 4) P0 actions
                action_full = F.pad(action_h, (0, 4), value=0.0)  # (N, 8) P1=zeros
                z_current = self.predictor(z_current, action_full)

            # Terminal value
            if self.value_head is not None:
                cumulative_reward += (self.gamma ** self.horizon) * self.value_head(z_current)

            # Select elites (top K by cumulative reward)
            _, elite_idx = torch.topk(cumulative_reward, self.n_elites)
            elite_sequences = sequences[elite_idx]  # (K, H, 4)

            # Refit Bernoulli probabilities from elites
            probs = elite_sequences.mean(dim=0)  # (H, 4)
            # Clamp to avoid degenerate distributions
            probs = probs.clamp(0.05, 0.95)

        # Best first action: use the mean of the final elite distribution
        best_first = (probs[0] > 0.5).float()  # (4,) binary

        # Save distribution for next step (shift left by 1, new step at end = 0.5)
        self._probs = torch.cat([probs[1:], torch.ones(1, 4, device=self.device) * 0.5], dim=0)

        return best_first.cpu().numpy().astype(np.int8)


# ctx:annotate JEPAMPCBrain
class JEPAMPCBrain:
    """SmeshLite brain that uses latent MPC planning via JEPA world model.

    Replaces the BC policy head with a CEM planner that imagines future
    trajectories in latent space and picks the best action sequence.

    Architecture:
      obs -> encoder -> z_t
      z_t + [action_seq] -> predictor -> z_{t+1}, ..., z_{t+H}
      z_i -> reward_head -> r_i
      CEM selects action sequence maximizing sum(r_i) + V(z_{t+H})
    """

    def __init__(
        self,
        jepa_checkpoint: str,
        reward_checkpoint: str | None = None,
        horizon: int = 5,
        n_samples: int = 256,
        n_elites: int = 32,
        n_iterations: int = 3,
        gamma: float = 0.99,
        device: str = "cpu",
    ) -> None:
        import torch
        from src.models.jepa import SmeshEncoder, SmeshPredictor

        ckpt = torch.load(jepa_checkpoint, map_location=device, weights_only=False)
        cfg = ckpt["encoder_config"]

        # Build encoder
        enc_state = ckpt.get("encoder_state_dict", {})
        hidden_dim = 128
        if enc_state and cfg["mode"] == "mlp":
            w = enc_state.get("net.0.weight")
            if w is not None:
                hidden_dim = w.shape[0]

        self.encoder = SmeshEncoder(
            obs_dim=cfg["obs_dim"],
            latent_dim=cfg["latent_dim"],
            hidden_dim=hidden_dim,
            mode=cfg["mode"],
            history_len=cfg.get("history_len", 8),
        ).to(device)
        if enc_state:
            self.encoder.load_state_dict(enc_state)

        # Build predictor
        pred_state = ckpt.get("predictor_state_dict", {})
        self.predictor = SmeshPredictor(
            latent_dim=cfg["latent_dim"],
            action_dim=8,
            hidden_dim=128,
        ).to(device)
        if pred_state:
            self.predictor.load_state_dict(pred_state)

        # Load normalization stats
        self.obs_mean = ckpt.get("obs_mean")
        self.obs_std = ckpt.get("obs_std")

        # Build reward head
        self.reward_head = RewardHead(latent_dim=cfg["latent_dim"]).to(device)
        if reward_checkpoint is not None:
            r_ckpt = torch.load(reward_checkpoint, map_location=device, weights_only=False)
            self.reward_head.load_state_dict(r_ckpt.get("reward_head_state_dict", {}))

        # Build value head (optional)
        self.value_head = ValueHeadLatent(latent_dim=cfg["latent_dim"]).to(device)
        if reward_checkpoint is not None:
            r_ckpt = torch.load(reward_checkpoint, map_location=device, weights_only=False)
            v_state = r_ckpt.get("value_head_state_dict", {})
            if v_state:
                self.value_head.load_state_dict(v_state)
            else:
                self.value_head = None

        # Build planner
        self.planner = LatentPlanner(
            encoder=self.encoder,
            predictor=self.predictor,
            reward_head=self.reward_head,
            value_head=self.value_head,
            horizon=horizon,
            n_samples=n_samples,
            n_elites=n_elites,
            n_iterations=n_iterations,
            gamma=gamma,
            device=device,
        )

        self.device = device

    def reset_hidden(self):
        self.planner.reset()

    def think(self, ctx, out: InputState):
        """SmeshLite brain interface: ctx -> action."""
        from smeshlite.core.brain import brain_context_to_full_obs

        obs_list = brain_context_to_full_obs(ctx)
        obs_np = np.array(obs_list, dtype=np.float32)

        # Plan
        obs_mean = self.obs_mean if isinstance(self.obs_mean, np.ndarray) else self.obs_mean
        obs_std = self.obs_std if isinstance(self.obs_std, np.ndarray) else self.obs_std
        action = self.planner.plan(obs_np, obs_mean, obs_std)

        out.left = bool(action[0])
        out.right = bool(action[1])
        out.up = bool(action[2])
        out.attack = bool(action[3])
