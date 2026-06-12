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
    """MPC planner in JEPA latent space.

    Supports two planning modes:
      1. CEM (gradient-free): Cross-Entropy Method with Bernoulli sampling
      2. Gradient-based (Dream-MPC, Spieler 2026): backprop through
         the differentiable predictor to optimize action sequences.

    For gradient-based: uses continuous relaxation (sigmoid) during
    optimization, then rounds to binary at execution. Initializes from
    BC policy output if available, then gradient-descends on cumulative
    predicted reward.
    """

    ALL_ACTIONS = None  # precomputed (16, 4) all binary combos

    def __init__(
        self,
        encoder: nn.Module,
        predictor: nn.Module,
        reward_head: nn.Module,
        value_head: ValueHeadLatent | None = None,
        opponent_head: nn.Module | None = None,
        horizon: int = 5,
        n_samples: int = 256,
        n_elites: int = 32,
        n_iterations: int = 3,
        gamma: float = 0.99,
        device: str = "cpu",
        planning_mode: str = "cem",  # "cem" or "gradient"
        gradient_steps: int = 10,
        gradient_lr: float = 0.1,
    ) -> None:
        self.encoder = encoder
        self.predictor = predictor
        self.reward_head = reward_head
        self.value_head = value_head
        self.opponent_head = opponent_head
        self.horizon = horizon
        self.n_samples = n_samples
        self.n_elites = n_elites
        self.n_iterations = n_iterations
        self.gamma = gamma
        self.device = device
        self.planning_mode = planning_mode
        self.gradient_steps = gradient_steps
        self.gradient_lr = gradient_lr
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
        """Plan best first action given current observation."""
        if self.planning_mode == "gradient":
            return self._plan_gradient(obs, obs_mean, obs_std)
        else:
            return self._plan_cem(obs, obs_mean, obs_std)

    @torch.no_grad()
    def _plan_cem(self, obs: np.ndarray, obs_mean: np.ndarray | None = None, obs_std: np.ndarray | None = None) -> np.ndarray:
        """CEM-based MPC planning (gradient-free)."""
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
                # (P0 actions are the first 4 bits, P1 is opponent's)
                # With opponent head: predict P1 actions from z instead of using zeros
                action_h = sequences[:, h, :]  # (N, 4) P0 actions
                if self.opponent_head is not None:
                    # Predict P1 actions from current latent
                    p1_logits = self.opponent_head(z_current)  # (N, 4)
                    p1_probs = torch.sigmoid(p1_logits)  # (N, 4) probabilities
                    # Use deterministic P1 actions (argmax) so all N trajectories
                    # face the same opponent, making CEM comparison fair
                    p1_action = (p1_probs > 0.5).float()  # (N, 4) deterministic
                    action_full = torch.cat([action_h, p1_action], dim=-1)  # (N, 8)
                else:
                    # Fallback: assume P1 does nothing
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

    def _plan_gradient(self, obs: np.ndarray, obs_mean: np.ndarray | None = None, obs_std: np.ndarray | None = None) -> np.ndarray:
        """Gradient-based MPC planning (Dream-MPC, Spieler 2026).

        Uses continuous relaxation of binary actions, backpropagates
        through the predictor to optimize the action sequence.
        Much more sample-efficient than CEM for binary actions.
        """
        # We need gradient computation for planning - use enable_grad
        # in case we're inside a no_grad context from the caller
        with torch.enable_grad():
            return self._plan_gradient_inner(obs, obs_mean, obs_std)

    def _plan_gradient_inner(self, obs: np.ndarray, obs_mean: np.ndarray | None = None, obs_std: np.ndarray | None = None) -> np.ndarray:
        # Normalize and encode
        obs_t = torch.from_numpy(obs).float().to(self.device)
        if obs_mean is not None:
            obs_t = (obs_t - torch.from_numpy(obs_mean).float().to(self.device)) / \
                    (torch.from_numpy(obs_std).float().to(self.device) + 1e-8)

        # Encode (no grad needed for encoder -- we optimize action logits only)
        with torch.no_grad():
            if self.encoder.mode == "gru":
                z, self._hidden = self.encoder(obs_t.unsqueeze(0).unsqueeze(0), self._hidden)
                z = z.squeeze(0).squeeze(0)  # (latent_dim,)
            else:
                z = self.encoder(obs_t.unsqueeze(0))[0].squeeze(0)  # (latent_dim,)

        # Initialize action sequence from previous CEM distribution (warm start)
        # Use continuous params: logits that get passed through sigmoid
        action_logits = torch.logit(self._probs.clamp(0.05, 0.95))  # (H, 4)
        action_logits = action_logits.detach().clone().requires_grad_(True)

        # Ensure predictor and reward head allow gradient flow
        self.predictor.train()
        self.reward_head.train()
        if self.opponent_head is not None:
            self.opponent_head.train()

        optimizer = torch.optim.SGD([action_logits], lr=self.gradient_lr)

        for grad_step in range(self.gradient_steps):
            optimizer.zero_grad()

            # Convert logits to continuous actions via sigmoid
            action_probs = torch.sigmoid(action_logits)  # (H, 4) in (0, 1)

            # Roll out in latent space - z is detached (no encoder grad needed)
            # but the predictor/reward chain must retain grad for action_logits
            z_current = z.unsqueeze(0).clone()  # (1, latent_dim) - leaf, no grad
            cumulative_reward = torch.tensor(0.0, device=self.device)

            for h in range(self.horizon):
                # Predict reward at current latent
                r = self.reward_head(z_current).squeeze()  # scalar
                cumulative_reward = cumulative_reward + (self.gamma ** h) * r

                # Build full action: P0 continuous + P1 prediction
                action_h = action_probs[h:h+1, :]  # (1, 4) continuous
                if self.opponent_head is not None:
                    p1_probs = torch.sigmoid(self.opponent_head(z_current))  # (1, 4)
                    action_full = torch.cat([action_h, p1_probs], dim=-1)  # (1, 8)
                else:
                    action_full = F.pad(action_h, (0, 4), value=0.0)  # (1, 8)

                z_current = self.predictor(z_current, action_full)

            # Terminal value
            if self.value_head is not None:
                self.value_head.train()
                cumulative_reward = cumulative_reward + (self.gamma ** self.horizon) * self.value_head(z_current).squeeze()

            # Maximize cumulative reward = minimize negative reward
            loss = -cumulative_reward
            loss.backward()
            optimizer.step()

        # Put models back in eval mode
        self.predictor.eval()
        self.reward_head.eval()
        if self.opponent_head is not None:
            self.opponent_head.eval()

        # Extract best first action (round to binary)
        best_probs = torch.sigmoid(action_logits[0])  # (4,)
        best_first = (best_probs > 0.5).float()  # (4,) binary

        # Save distribution for next step warm start
        new_probs = torch.sigmoid(action_logits).detach()
        self._probs = torch.cat([new_probs[1:], torch.ones(1, 4, device=self.device) * 0.5], dim=0)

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
        planning_mode: str = "cem",
        gradient_steps: int = 10,
        gradient_lr: float = 0.1,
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

        # Build opponent head (optional, for opponent modeling in MPC)
        self.opponent_head = None
        opp_state = ckpt.get("opponent_head_state_dict", {})
        if opp_state:
            from src.models.jepa import OpponentHead
            # Derive hidden_dim from state dict
            opp_hidden = 32  # default
            w0 = opp_state.get("net.0.weight")
            if w0 is not None:
                opp_hidden = w0.shape[0]
            self.opponent_head = OpponentHead(
                latent_dim=cfg["latent_dim"],
                hidden_dim=opp_hidden,
            ).to(device)
            self.opponent_head.load_state_dict(opp_state)
            self.opponent_head.eval()
            print(f"  Loaded opponent head from {jepa_checkpoint} (hidden_dim={opp_hidden})")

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
            opponent_head=self.opponent_head,
            horizon=horizon,
            n_samples=n_samples,
            n_elites=n_elites,
            n_iterations=n_iterations,
            gamma=gamma,
            device=device,
            planning_mode=planning_mode,
            gradient_steps=gradient_steps,
            gradient_lr=gradient_lr,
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
