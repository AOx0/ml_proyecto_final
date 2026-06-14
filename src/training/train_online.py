"""
Online RL fine-tuning loop: BC policy plays against opponent, improves via policy gradient.

Starts from a BC-initialized policy and closes the feedback loop:
  1. Deploy policy as player 0 in SmeshLite
  2. Collect episodes against opponent (e.g. Smesh Bot)
  3. Compute returns and advantages
  4. Update policy with REINFORCE or simple actor-critic
  5. Evaluate win rate
  6. Repeat

Two algorithms:
  - "reinforce": REINFORCE with running-mean baseline (simplest)
  - "a2c": Actor-Critic with a learned value head (more stable)

Usage:
    # REINFORCE fine-tuning from BC checkpoint
    python -m src.training.train_online \\
        --bc-checkpoint checkpoints/direct_bc_mlp.pt \\
        --opponent "Smesh Bot" \\
        --algorithm reinforce \\
        --iterations 50

    # A2C fine-tuning
    python -m src.training.train_online \\
        --bc-checkpoint checkpoints/direct_bc_mlp.pt \\
        --opponent "Smesh Bot" \\
        --algorithm a2c \\
        --iterations 50

    # Train from scratch (no BC init)
    python -m src.training.train_online \\
        --opponent "Random Bot" \\
        --algorithm reinforce \\
        --iterations 100
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli

from smeshlite.env import SmeshLiteEnv
from smeshlite.core.brain import CharacterBrain
from src.baselines import DirectBCPolicyMLP, DirectBCPolicyGRU
from src.wrappers import NormalizeObs, DenseReward, RewardConfig


def _make_opponent_brains(
    opponents: str | list[str | CharacterBrain],
    qtable_checkpoint: str | None = None,
) -> list[tuple[str, CharacterBrain | str]]:
    """Resolve opponent specs to (name, brain_or_string) pairs.

    If a name starts with 'QTable', automatically create a QTableBot
    with the provided checkpoint path.
    """
    if isinstance(opponents, str):
        opponents = [opponents]

    result = []
    for opp in opponents:
        if isinstance(opp, CharacterBrain):
            name = getattr(opp, 'BRAIN_NAME', opp.__class__.__name__)
            result.append((name, opp))
        elif isinstance(opp, str) and opp.startswith('QTable'):
            # Auto-create QTableBot with checkpoint based on name
            from agents.qtable_bot import QTableBot
            name_lower = opp.lower()
            if 'smesh' in name_lower:
                ckpt = 'vendor/smeshlite/agents/checkpoints/qtable_bot.json'
            elif 'roundrobin' in name_lower or name_lower.endswith('rr'):
                ckpt = 'vendor/smeshlite/agents/checkpoints/qtable_bot_roundrobin.json'
            else:
                ckpt = qtable_checkpoint or 'vendor/smeshlite/agents/checkpoints/qtable_bot_roundrobin.json'
            bot = QTableBot(q_table_path=ckpt, epsilon=0.0, alpha=0.0)
            result.append((opp, bot))
        else:
            result.append((opp, opp))  # string name for brain registry
    return result


# =========================================================================
# Episode buffer
# =========================================================================

# ctx:annotate EpisodeBuffer
class EpisodeBuffer:
    """Stores a single episode trajectory for policy gradient."""

    def __init__(self):
        self.obs: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []  # binary (4,)
        self.log_probs: list[torch.Tensor] = []
        self.rewards: list[float] = []
        self.values: list[torch.Tensor] = []  # for A2C
        self.masks: list[np.ndarray] = []  # action masks (4,)

    def push(self, obs, action, log_prob, reward, value=None, mask=None):
        self.obs.append(obs)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        if value is not None:
            self.values.append(value)
        if mask is not None:
            self.masks.append(mask)

    def __len__(self):
        return len(self.obs)

    def compute_returns(self, gamma: float = 0.99) -> torch.Tensor:
        """Compute discounted returns G_t = sum_{k=t}^{T} gamma^{k-t} * r_k."""
        T = len(self.rewards)
        returns = np.zeros(T, dtype=np.float32)
        G = 0.0
        for t in reversed(range(T)):
            G = self.rewards[t] + gamma * G
            returns[t] = G
        return torch.from_numpy(returns)

    def compute_advantages(self, gamma: float = 0.99, lam: float = 0.95) -> torch.Tensor:
        """Compute GAE advantages (requires values)."""
        T = len(self.rewards)
        if not self.values or len(self.values) != T:
            # Fall back to returns as advantages if values don't match
            return self.compute_returns(gamma=gamma)
        advantages = np.zeros(T, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(T)):
            next_value = 0.0  # terminal value
            delta = self.rewards[t] + gamma * next_value - self.values[t].item()
            last_gae = delta + gamma * lam * last_gae
            advantages[t] = last_gae
        return torch.from_numpy(advantages)


# =========================================================================
# Policy wrapper with sampling
# =========================================================================

# ctx:annotate PolicyWrapper
class PolicyWrapper:
    """Wraps a policy model for action sampling and log-prob computation."""

    def __init__(self, model: nn.Module, mode: str = "mlp", device: str = "cpu"):
        self.model = model
        self.mode = mode
        self.device = device
        self._gru_hidden = None

    def select_action(self, obs: np.ndarray, explore: bool = True):
        """
        Select action given observation.

        Args:
            obs: (obs_dim,) numpy array
            explore: If True, sample from Bernoulli; if False, use argmax

        Returns:
            action: (4,) binary numpy array
            log_prob: scalar tensor (sum of log probs per button)
            value: scalar tensor (if value head available, else None)
        """
        obs_t = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)

        with torch.set_grad_enabled(explore):
            if self.mode == "jepa":
                # JEPAOnlinePolicy: forward(obs) -> (B, 4) logits
                logits = self.model(obs_t)[0]  # (4,)
            elif self.mode == "mlp":
                logits = self.model(obs_t)[0]  # (4,)
            else:
                logits, self._gru_hidden = self.model(obs_t.unsqueeze(0), self._gru_hidden)
                logits = logits[0, 0]  # (4,)

        probs = torch.sigmoid(logits)

        if explore:
            dist = Bernoulli(probs)
            action = dist.sample()  # (4,) binary
            log_prob = dist.log_prob(action).sum()
        else:
            action = (probs > 0.5).float()
            # log_prob for evaluation not needed, return 0
            log_prob = torch.tensor(0.0, device=self.device)

        value = None
        if hasattr(self.model, 'value_head') and self.model.value_head is not None:
            with torch.no_grad():
                value = self.model.value_head(obs_t)[0]

        return action.cpu().numpy().astype(np.int8), log_prob, value

    def reset_hidden(self):
        self._gru_hidden = None


# =========================================================================
# Value head (for A2C)
# =========================================================================

# ctx:annotate ValueHead
class ValueHead(nn.Module):
    """Simple value head: obs -> scalar state value."""

    def __init__(self, obs_dim: int = 53, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


# ctx:annotate ResidualHead
class ResidualHead(nn.Module):
    """Lightweight residual policy correction (ResFiT, Ankile 2025).

    Freezes the BC base policy and learns a small per-step residual
    that gets added to the BC action logits. Only ~500 parameters,
    preventing the policy from deviating far from BC behavior.

    final_logits = bc_logits + alpha * residual(z)
    where alpha controls the maximum magnitude of corrections.
    """

    def __init__(self, latent_dim: int = 64, hidden_dim: int = 32, n_actions: int = 4, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_actions),
            nn.Tanh(),  # bounded in [-1, 1], so residual magnitude <= alpha
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Returns (B, n_actions) residual corrections bounded by alpha."""
        return self.alpha * self.net(z)


# =========================================================================
# Composable policy + value model
# =========================================================================


class JEPAOnlinePolicy(nn.Module):
    """Flat policy interface for online RL: obs -> (4,) logits."""
    def __init__(self, encoder, policy_head, residual_head=None):
        super().__init__()
        self.encoder = encoder
        self.policy_head = policy_head
        self.residual_head = residual_head
        self._hidden = None

    def forward(self, obs):
        """obs: (B, obs_dim) -> logits (B, 4)"""
        if obs.dim() == 2:
            if self.encoder.mode == "gru":
                z, self._hidden = self.encoder(obs.unsqueeze(1), self._hidden)
            else:
                z, _ = self.encoder(obs)
        else:
            z, _ = self.encoder(obs)
        base_logits = self.policy_head(z)
        if self.residual_head is not None:
            base_logits = base_logits + self.residual_head(z)
        return base_logits

    def reset_hidden(self):
        self._hidden = None


# ctx:annotate PolicyValueModel
class PolicyValueModel(nn.Module):
    """Policy + value heads sharing an encoder or raw obs input."""

    def __init__(self, policy: nn.Module, value_head: ValueHead | None = None):
        super().__init__()
        self.policy = policy
        self.value_head = value_head

    def forward(self, obs: torch.Tensor):
        logits = self.policy(obs)
        value = self.value_head(obs) if self.value_head is not None else None
        return logits, value


# =========================================================================
# Training functions
# =========================================================================

def _make_env_for_opponent(
    opponent: str | CharacterBrain,
    dense_reward: bool = True,
    fighting_features: bool = False,
    reward_config: RewardConfig | None = None,
) -> gym.Env:
    """Create a SmeshLiteEnv with a specific opponent brain."""
    env = SmeshLiteEnv(
        obs_mode="full",
        action_mode="single",
        render_mode="none",
        opponent_brain=opponent,
    )
    if fighting_features:
        from src.wrappers import FightingFeatures
        env = FightingFeatures(env)
    if dense_reward:
        env = DenseReward(env, cfg=reward_config)
    return env


def collect_episodes(
    env: gym.Env,
    policy: PolicyWrapper,
    n_episodes: int = 10,
    obs_normalizer: NormalizeObs | None = None,
    explore: bool = True,
    gamma: float = 0.99,
    opponent_envs: list[gym.Env] | None = None,
) -> list[EpisodeBuffer]:
    """Collect episodes by running the policy in the environment.

    When opponent_envs is provided (one env per opponent), episodes cycle
    through the envs so the agent faces all opponents during collection.
    """
    episodes = []
    n_envs = len(opponent_envs) if opponent_envs else 1

    for ep_idx in range(n_episodes):
        # Cycle through opponent envs
        if opponent_envs:
            env = opponent_envs[ep_idx % n_envs]

        buf = EpisodeBuffer()
        obs, info = env.reset()
        policy.reset_hidden()

        done = False
        while not done:
            # Normalize obs if we have a normalizer
            if obs_normalizer is not None:
                norm_obs = obs_normalizer.normalize(obs)
            else:
                norm_obs = obs

            action, log_prob, value = policy.select_action(norm_obs, explore=explore)
            # env expects (4,) for single mode
            step_action = action.astype(np.int8)

            obs_next, reward, terminated, truncated, info = env.step(step_action)

            # Get action mask from info
            masks = info.get("action_masks", [[True]*4]*2)
            p0_mask = np.array(masks[0], dtype=np.float32) if len(masks) > 0 else np.ones(4)

            buf.push(norm_obs.copy(), action, log_prob, reward, value, p0_mask)

            obs = obs_next
            done = terminated or truncated

        episodes.append(buf)

    return episodes


def train_reinforce(
    policy: PolicyWrapper,
    optimizer: torch.optim.Optimizer,
    episodes: list[EpisodeBuffer],
    gamma: float = 0.99,
    clip_grad: float = 1.0,
    device: str = "cpu",
) -> dict[str, float]:
    """REINFORCE update with running-mean baseline.

    Recomputes log probs from current policy to avoid stale gradients.
    """
    all_obs = []
    all_actions = []
    all_returns = []
    total_reward = 0.0
    total_steps = 0

    for ep in episodes:
        returns = ep.compute_returns(gamma=gamma)
        for t in range(len(ep)):
            all_obs.append(ep.obs[t])
            all_actions.append(ep.actions[t])
            all_returns.append(returns[t].item())
        total_reward += sum(ep.rewards)
        total_steps += len(ep)

    if total_steps == 0:
        return {"loss": 0, "mean_return": 0, "total_reward": 0, "total_steps": 0}

    obs_t = torch.from_numpy(np.array(all_obs)).float().to(device)  # (T, obs_dim)
    actions_t = torch.from_numpy(np.array(all_actions)).float().to(device)  # (T, 4)
    returns_t = torch.tensor(all_returns, dtype=torch.float32, device=device)  # (T,)
    baseline = returns_t.mean()
    advantages = returns_t - baseline

    # Recompute log probs from current policy
    logits = policy.model(obs_t)  # (T, 4)
    probs = torch.sigmoid(logits)
    dist = torch.distributions.Bernoulli(probs)
    log_probs = dist.log_prob(actions_t).sum(dim=-1)  # (T,)

    loss = -(log_probs * advantages).mean()

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.model.parameters(), clip_grad)
    optimizer.step()

    return {
        "loss": loss.item(),
        "mean_return": baseline.item(),
        "total_reward": total_reward,
        "total_steps": total_steps,
    }


def train_a2c(
    policy_wrapper: PolicyWrapper,
    model: PolicyValueModel,
    optimizer: torch.optim.Optimizer,
    episodes: list[EpisodeBuffer],
    gamma: float = 0.99,
    lam: float = 0.95,
    value_coef: float = 0.5,
    entropy_coef: float = 0.01,
    clip_grad: float = 1.0,
    device: str = "cpu",
) -> dict[str, float]:
    """Actor-Critic update with GAE advantages.

    Recomputes policy and value from stored observations (avoids stale
    computation graphs from the collection phase).
    """
    total_policy_loss = 0.0
    total_value_loss = 0.0
    total_entropy = 0.0
    total_reward = 0.0
    total_steps = 0
    n_updates = 0

    # Combine all episode data
    all_obs = []
    all_returns = []
    all_actions = []
    all_masks = []

    for ep in episodes:
        if len(ep) == 0:
            continue
        returns = ep.compute_returns(gamma=gamma)
        for t in range(len(ep)):
            all_obs.append(ep.obs[t])
            all_returns.append(returns[t].item())
            all_actions.append(ep.actions[t])
            if ep.masks:
                all_masks.append(ep.masks[t])
        total_reward += sum(ep.rewards)
        total_steps += len(ep)

    if total_steps == 0:
        return {"policy_loss": 0, "value_loss": 0, "entropy": 0, "total_reward": 0, "total_steps": 0}

    # Batch recomputation
    obs_t = torch.from_numpy(np.array(all_obs)).float().to(device)  # (T, obs_dim)
    actions_t = torch.from_numpy(np.array(all_actions)).float().to(device)  # (T, 4)
    returns_t = torch.tensor(all_returns, dtype=torch.float32, device=device)  # (T,)

    # Forward pass
    logits = model.policy(obs_t)  # (T, 4)
    value = model.value_head(obs_t) if model.value_head is not None else torch.zeros(total_steps, device=device)

    # Bernoulli log probs
    probs = torch.sigmoid(logits)
    dist = torch.distributions.Bernoulli(probs)
    log_probs = dist.log_prob(actions_t).sum(dim=-1)  # (T,)
    entropy = dist.entropy().sum(dim=-1).mean()  # scalar

    # Advantages = returns - value baseline
    advantages = returns_t - value.detach()
    if advantages.std() > 1e-6:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    # Losses
    policy_loss = -(log_probs * advantages).mean()
    value_loss = F.mse_loss(value, returns_t)
    total_loss = policy_loss + value_coef * value_loss - entropy_coef * entropy

    optimizer.zero_grad()
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
    optimizer.step()

    return {
        "policy_loss": policy_loss.item(),
        "value_loss": value_loss.item(),
        "entropy": entropy.item(),
        "total_reward": total_reward,
        "total_steps": total_steps,
    }


def evaluate_winrate(
    env: gym.Env,
    policy: PolicyWrapper,
    n_matches: int = 10,
    obs_normalizer: NormalizeObs | None = None,
    opponent_envs: list[tuple[str, gym.Env]] | None = None,
) -> dict[str, int | float | dict]:
    """Evaluate the policy by playing matches and counting wins.

    When opponent_envs is provided (list of (name, env) pairs), matches cycle
    through opponents and per-opponent stats are also returned.
    """
    wins = 0
    losses = 0
    draws = 0
    total_frames = 0

    # Per-opponent tracking
    per_opp: dict[str, dict[str, int]] = {}

    n_envs = len(opponent_envs) if opponent_envs else 1

    for m_idx in range(n_matches):
        # Cycle through opponent envs
        if opponent_envs:
            opp_name, env = opponent_envs[m_idx % n_envs]
            if opp_name not in per_opp:
                per_opp[opp_name] = {"wins": 0, "losses": 0, "draws": 0}
        else:
            opp_name = None

        obs, info = env.reset()
        policy.reset_hidden()
        done = False

        while not done:
            if obs_normalizer is not None:
                norm_obs = obs_normalizer.normalize(obs)
            else:
                norm_obs = obs

            action, _, _ = policy.select_action(norm_obs, explore=False)
            obs, reward, terminated, truncated, info = env.step(action.astype(np.int8))
            total_frames += 1
            done = terminated or truncated

        winner = info.get("winner")
        if winner == 0:
            wins += 1
            if opp_name:
                per_opp[opp_name]["wins"] += 1
        elif winner == 1:
            losses += 1
            if opp_name:
                per_opp[opp_name]["losses"] += 1
        else:
            draws += 1
            if opp_name:
                per_opp[opp_name]["draws"] += 1

    total = wins + losses + draws
    result = {
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": wins / max(total, 1),
        "avg_frames": total_frames / max(n_matches, 1),
    }
    if per_opp:
        result["per_opponent"] = {
            name: {"win_rate": s["wins"] / max(s["wins"] + s["losses"] + s["draws"], 1), **s}
            for name, s in per_opp.items()
        }
    return result


# =========================================================================
# Main training loop
# =========================================================================

# ctx:annotate train_online
def train_online(
    bc_checkpoint: str | None = None,
    jepa_checkpoint: str | None = None,
    a2c_checkpoint: str | None = None,
    opponent: str = "Smesh Bot",
    opponents: list[str] | None = None,
    qtable_checkpoint: str | None = None,
    eval_opponents: list[str] | None = None,
    fighting_features: bool = False,
    reward_config: RewardConfig | None = None,
    algorithm: str = "reinforce",
    policy_mode: str = "mlp",
    iterations: int = 50,
    episodes_per_iter: int = 10,
    eval_interval: int = 5,
    eval_matches: int = 5,
    gamma: float = 0.99,
    lam: float = 0.95,
    lr: float = 1e-4,
    value_coef: float = 0.5,
    entropy_coef: float = 0.01,
    hidden_dim: int = 128,
    latent_dim: int = 64,
    dense_reward: bool = True,
    output_dir: str = "checkpoints/online",
    device: str = "cpu",
    # --- New parameters ---
    curriculum_opponent: str | None = None,
    curriculum_switch_iter: int = 10,
    encoder_lr: float | None = None,
    unfreeze_encoder: bool = False,
    residual: bool = False,
    residual_alpha: float = 1.0,
    self_play: bool = False,
):
    """Online RL fine-tuning loop with BC initialization."""
    import gymnasium as gym

    value_head = None  # Will be set by A2C checkpoint or created later
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Resolve opponents
    if opponents is None:
        opponents = [opponent]
    opp_brains = _make_opponent_brains(opponents, qtable_checkpoint)
    opp_names = [name for name, _ in opp_brains]
    print(f"Opponents: {opp_names}")

    # Create one env per opponent for round-robin collection
    train_envs = []
    for opp_name, opp_spec in opp_brains:
        env = _make_env_for_opponent(opp_spec, dense_reward=dense_reward, fighting_features=fighting_features, reward_config=reward_config)
        train_envs.append(env)
    # Primary env for legacy single-opponent calls
    env = train_envs[0]

    # Create eval envs
    eval_opp_names = eval_opponents if eval_opponents else opp_names
    eval_brains = _make_opponent_brains(eval_opp_names, qtable_checkpoint)
    eval_envs = [(name, _make_env_for_opponent(spec, dense_reward=dense_reward, fighting_features=fighting_features, reward_config=reward_config)) for name, spec in eval_brains]

    obs_dim = 62 if fighting_features else 53  # full mode + 9 fighting features

    # Build or load policy
    obs_mean = None
    obs_std = None

    if jepa_checkpoint:
        # Load JEPA+BC policy (encoder + policy head)
        from src.training.train_policy import load_jepa_encoder, PolicyHead, JEPABCPolicy
        from src.models.jepa import SmeshEncoder
        from src.models.attention_encoder import SmeshAttentionEncoder

        jckpt = torch.load(jepa_checkpoint, map_location=device, weights_only=False)
        obs_mean = jckpt.get("obs_mean")
        obs_std = jckpt.get("obs_std")
        cfg = jckpt["encoder_config"]

        # Build encoder
        enc_state = jckpt.get("encoder_state_dict", {})
        use_attention = cfg.get("attention", False)

        if use_attention:
            d_model = cfg.get("d_model", 64)
            n_heads = cfg.get("n_heads", 4)
            n_layers = cfg.get("n_attn_layers", 1)
            mlp_hidden = 128
            if enc_state:
                w = enc_state.get("to_latent.0.weight")
                if w is not None:
                    mlp_hidden = w.shape[0]
            encoder = SmeshAttentionEncoder(
                obs_dim=cfg["obs_dim"],
                latent_dim=cfg["latent_dim"],
                d_model=d_model,
                n_heads=n_heads,
                n_layers=n_layers,
                mlp_hidden=mlp_hidden,
            ).to(device)
        else:
            hidden_dim_enc = 128
            if enc_state:
                if cfg["mode"] == "mlp":
                    w = enc_state.get("net.0.weight")
                    if w is not None:
                        hidden_dim_enc = w.shape[0]
                else:
                    w = enc_state.get("gru.weight_ih_l0")
                    if w is not None:
                        hidden_dim_enc = w.shape[0] // 3

            encoder = SmeshEncoder(
                obs_dim=cfg["obs_dim"],
                latent_dim=cfg["latent_dim"],
                hidden_dim=hidden_dim_enc,
                mode=cfg["mode"],
                history_len=cfg["history_len"],
            ).to(device)

        if enc_state:
            encoder.load_state_dict(enc_state)

        # Build policy head
        policy_head = PolicyHead(latent_dim=cfg["latent_dim"]).to(device)
        policy_state = jckpt.get("policy_state_dict", {})
        if policy_state:
            policy_head.load_state_dict(policy_state)

        # JEPABCPolicy wrapper that exposes forward(obs) -> logits
        # For online RL, we need a flat model that takes obs and returns (4,) logits
        # JEPAOnlinePolicy is defined at module level

        # Add residual head if requested (ResFiT)
        residual_head = None
        if residual:
            residual_head = ResidualHead(
                latent_dim=cfg["latent_dim"],
                hidden_dim=32,
                n_actions=4,
                alpha=residual_alpha,
            ).to(device)
            n_res_params = sum(p.numel() for p in residual_head.parameters())
            print(f"Added ResidualHead: {n_res_params} params, alpha={residual_alpha}")

        model = JEPAOnlinePolicy(encoder, policy_head, residual_head)
        # Always use "jepa" mode for PolicyWrapper so it uses the flat interface
        policy_mode = "jepa"
        print(f"Loaded JEPA+BC checkpoint: {jepa_checkpoint}")
        print(f"  encoder: mode={cfg['mode']}, latent_dim={cfg['latent_dim']}")
        print(f"  obs_mean: {'loaded' if obs_mean is not None else 'none'}")

    elif a2c_checkpoint:
        # Warm-start from a previous A2C run (encoder + policy_head + value_head)
        from src.models.jepa import SmeshEncoder
        from src.models.attention_encoder import SmeshAttentionEncoder
        from src.training.train_policy import PolicyHead

        ackpt = torch.load(a2c_checkpoint, map_location=device, weights_only=False)
        obs_mean = ackpt.get("obs_mean")
        obs_std = ackpt.get("obs_std")

        # Rebuild encoder from saved state dict
        enc_state = {k.replace("encoder.", ""): v for k, v in ackpt["model_state_dict"].items() if k.startswith("encoder.")}

        # Detect encoder type from state dict keys
        is_attention = any(k.startswith("self_proj") or k.startswith("opp_proj") or k.startswith("attn_layers") for k in enc_state)

        if is_attention:
            d_model = enc_state.get("self_proj.weight").shape[0]
            n_layers = sum(1 for k in enc_state if k.startswith("attn_layers.")) // 6  # rough count
            mlp_hidden = enc_state.get("to_latent.0.weight").shape[0] if "to_latent.0.weight" in enc_state else 128
            n_heads = 4  # default
            if enc_state and any(k.startswith("attn_layers.0.") for k in enc_state):
                # Try to get nhead from the attention layer
                n_heads = 4  # TransformerEncoderLayer doesn't expose nhead easily
            encoder = SmeshAttentionEncoder(
                obs_dim=53, latent_dim=64, d_model=d_model,
                n_heads=n_heads, n_layers=max(n_layers, 1), mlp_hidden=mlp_hidden,
            ).to(device)
        else:
            hidden_dim_enc = 128
            if enc_state:
                w = enc_state.get("net.0.weight")
                if w is not None:
                    hidden_dim_enc = w.shape[0]
            encoder = SmeshEncoder(
                obs_dim=53, latent_dim=64, hidden_dim=hidden_dim_enc, mode="mlp",
            ).to(device)

        if enc_state:
            encoder.load_state_dict(enc_state)

        # Rebuild policy head
        policy_state = {k.replace("policy_head.", ""): v for k, v in ackpt["model_state_dict"].items() if k.startswith("policy_head.")}
        policy_head = PolicyHead(latent_dim=64).to(device)
        if policy_state:
            policy_head.load_state_dict(policy_state)

        model = JEPAOnlinePolicy(encoder, policy_head, None)
        policy_mode = "jepa"

        # Also load value head if present
        if "value_head_state_dict" in ackpt:
            value_head = ValueHead(obs_dim=obs_dim, hidden_dim=64).to(device)
            value_head.load_state_dict(ackpt["value_head_state_dict"])
            print(f"Loaded A2C checkpoint with value head")
        else:
            value_head = ValueHead(obs_dim=obs_dim, hidden_dim=64).to(device) if algorithm == "a2c" else None
            print(f"Loaded A2C checkpoint (new value head)")

        print(f"Warm-started from A2C checkpoint: {a2c_checkpoint}")

    elif policy_mode == "mlp":
        if bc_checkpoint:
            ckpt = torch.load(bc_checkpoint, map_location=device, weights_only=False)
            model = DirectBCPolicyMLP(obs_dim=ckpt.get("obs_dim", obs_dim), hidden_dim=ckpt.get("hidden_dim", hidden_dim))
            model.load_state_dict(ckpt["model_state_dict"])
            obs_mean = ckpt.get("obs_mean")
            obs_std = ckpt.get("obs_std")
            print(f"Loaded BC checkpoint: {bc_checkpoint}")
        else:
            model = DirectBCPolicyMLP(obs_dim=obs_dim, hidden_dim=hidden_dim)
            print("Training from scratch (no BC init)")
    else:
        if bc_checkpoint:
            ckpt = torch.load(bc_checkpoint, map_location=device, weights_only=False)
            model = DirectBCPolicyGRU(
                obs_dim=ckpt.get("obs_dim", obs_dim),
                hidden_dim=ckpt.get("hidden_dim", hidden_dim),
                latent_dim=ckpt.get("latent_dim", latent_dim),
            )
            model.load_state_dict(ckpt["model_state_dict"])
            obs_mean = ckpt.get("obs_mean")
            obs_std = ckpt.get("obs_std")
            print(f"Loaded BC checkpoint: {bc_checkpoint}")
        else:
            model = DirectBCPolicyGRU(obs_dim=obs_dim, hidden_dim=hidden_dim, latent_dim=latent_dim)
            print("Training from scratch (no BC init)")

    model = model.to(device)

    # Add value head for A2C (skip if already loaded from A2C checkpoint)
    if value_head is None:
        value_head = None
        if algorithm == "a2c":
            value_head = ValueHead(obs_dim=obs_dim, hidden_dim=64).to(device)
            print("Added value head for A2C")
    else:
        value_head = value_head.to(device)
        print("Using value head from A2C checkpoint")

    # Build composite model for optimizer
    model_with_value = PolicyValueModel(model, value_head)

    # Optimizer with optional differential LR for encoder during A2C
    is_jepa_model = jepa_checkpoint is not None or a2c_checkpoint is not None

    # When using residual mode, freeze BC base and only train residual + value
    if residual and is_jepa_model:
        # Freeze encoder and policy head (BC base)
        for p in model.encoder.parameters():
            p.requires_grad = False
        for p in model.policy_head.parameters():
            p.requires_grad = False
        # Only residual head and value head are trainable
        trainable_params = list(model.residual_head.parameters())
        if value_head is not None:
            trainable_params += list(value_head.parameters())
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
        n_bc = sum(p.numel() for p in model.policy_head.parameters()) + sum(p.numel() for p in model.encoder.parameters())
        n_res = sum(p.numel() for p in model.residual_head.parameters())
        print(f"Residual mode: {n_bc:,} BC params frozen, {n_res:,} residual params trainable")
    elif is_jepa_model and unfreeze_encoder and algorithm == "a2c":
        enc_lr = encoder_lr if encoder_lr is not None else lr * 0.1
        encoder_params = list(model.encoder.parameters())
        policy_params = list(model.policy_head.parameters())
        other_params = []
        if value_head is not None:
            other_params = list(value_head.parameters())
        param_groups = [
            {"params": encoder_params, "lr": enc_lr, "name": "encoder"},
            {"params": policy_params, "lr": lr, "name": "policy_head"},
        ]
        if other_params:
            param_groups.append({"params": other_params, "lr": lr, "name": "value_head"})
        optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
        # Unfreeze encoder
        for p in model.encoder.parameters():
            p.requires_grad = True
        enc_trainable = sum(p.numel() for p in encoder_params if p.requires_grad)
        print(f"Unfrozen encoder for joint A2C: {enc_trainable:,} trainable encoder params, lr={enc_lr}")
    else:
        all_params = list(model.parameters())
        if value_head is not None:
            all_params += list(value_head.parameters())
        optimizer = torch.optim.AdamW(all_params, lr=lr, weight_decay=1e-4)

    # Build obs normalizer
    obs_normalizer = None
    if obs_mean is not None and obs_std is not None:
        obs_normalizer = NormalizeObs.__new__(NormalizeObs)
        obs_normalizer._mean = torch.from_numpy(obs_mean).float() if isinstance(obs_mean, np.ndarray) else torch.from_numpy(obs_mean).float()
        obs_normalizer._std = torch.from_numpy(obs_std).float() if isinstance(obs_std, np.ndarray) else torch.from_numpy(obs_std).float()
        obs_normalizer._count = 1  # frozen
        obs_normalizer._frozen = True
        print(f"Using obs normalization from BC checkpoint")
        # Patch normalize method
        obs_normalizer.normalize = lambda o: (o - obs_normalizer._mean.numpy()) / (obs_normalizer._std.numpy() + 1e-8)

    policy_wrapper = PolicyWrapper(model, mode=policy_mode, device=device)

    # Curriculum is superseded by multi-opponent mode but still supported
    # when a single opponent is used
    current_opponent = opponent
    curriculum_switched = False
    curriculum_active = curriculum_opponent is not None and len(opp_brains) == 1
    if curriculum_active:
        if curriculum_opponent != opponent:
            current_opponent = curriculum_opponent
            print(f"\nCurriculum: starting vs {current_opponent!r}, switching to {opponent!r} at iter {curriculum_switch_iter}")
        else:
            print(f"\nCurriculum: opponent switch at iter {curriculum_switch_iter}, but target == start opponent, no switch needed")
            curriculum_active = False

    print(f"\nStarting online training:")
    print(f"  algorithm={algorithm}, opponents={opp_names}, policy={policy_mode}")
    print(f"  iterations={iterations}, episodes_per_iter={episodes_per_iter}")
    total_params = sum(p.numel() for p in model.parameters())
    if value_head is not None:
        total_params += sum(p.numel() for p in value_head.parameters())
    print(f"  params={total_params:,}")

    best_win_rate = 0.0
    t_start = time.time()
    self_play_brain = None  # Self-play opponent brain
    self_play_env = None

    for it in range(1, iterations + 1):
        it_start = time.time()

        # Self-play: update opponent brain every 5 iterations
        if self_play and it % 5 == 1:
            from smeshlite.core.brain import CharacterBrain, BrainContext, InputState, brain_context_to_full_obs
            model.eval()
            sp_obs_mean = obs_mean.copy() if obs_mean is not None else None
            sp_obs_std = obs_std.copy() if obs_std is not None else None

            class SelfPlayBrain(CharacterBrain):
                BRAIN_NAME = "Self-Play Clone"
                def __init__(sp_self, enc, pol, mean, std, dev):
                    sp_self._enc = enc
                    sp_self._pol = pol
                    sp_self._mean = torch.from_numpy(mean).float() if mean is not None else None
                    sp_self._std = torch.from_numpy(std).float() if std is not None else None
                    sp_self._dev = dev
                    sp_self._hidden = None
                def think(sp_self, context, out):
                    out.clear()
                    obs_np = np.array(brain_context_to_full_obs(context), dtype=np.float32)
                    t = torch.from_numpy(obs_np).unsqueeze(0)
                    if sp_self._mean is not None:
                        t = (t - sp_self._mean) / (sp_self._std + 1e-8)
                    with torch.no_grad():
                        z, sp_self._hidden = sp_self._enc(t, sp_self._hidden)
                        logits = sp_self._pol(z).squeeze(0)
                    out.left = bool(logits[0] > 0); out.right = bool(logits[1] > 0)
                    out.up = bool(logits[2] > 0); out.attack = bool(logits[3] > 0)

            self_play_brain = SelfPlayBrain(
                model.encoder, model.policy_head,
                sp_obs_mean, sp_obs_std, device
            )
            if self_play_env is not None:
                self_play_env.close()
            self_play_env = _make_env_for_opponent(
                self_play_brain, dense_reward=dense_reward,
                fighting_features=fighting_features, reward_config=reward_config
            )
            # Add self-play env to training rotation if not already
            sp_name = "Self-Play"
            if not any(n == sp_name for n, _ in opp_brains) and self_play_env not in train_envs:
                opp_brains.append((sp_name, self_play_brain))
                opp_names.append(sp_name)
                train_envs.append(self_play_env)
                print(f"  *** Self-play: added agent clone as training opponent ***")

        # Curriculum: switch opponent at specified iteration (single-opponent mode only)
        if curriculum_active and not curriculum_switched and it >= curriculum_switch_iter:
            old_opp = current_opponent
            current_opponent = opponent
            curriculum_switched = True
            train_envs[0].close()
            train_envs[0] = _make_env_for_opponent(current_opponent, dense_reward=dense_reward, fighting_features=fighting_features, reward_config=reward_config)
            eval_envs = [(current_opponent, _make_env_for_opponent(current_opponent, dense_reward=dense_reward, fighting_features=fighting_features, reward_config=reward_config))]
            print(f"\n  *** Curriculum switch at iter {it}: {old_opp!r} -> {current_opponent!r} ***")

        # Collect episodes (round-robin across opponents)
        model.train()
        if value_head is not None:
            value_head.train()
        if hasattr(model, 'reset_hidden'):
            model.reset_hidden()

        episodes = collect_episodes(
            env, policy_wrapper,
            n_episodes=episodes_per_iter,
            obs_normalizer=obs_normalizer,
            explore=True,
            gamma=gamma,
            opponent_envs=train_envs if len(train_envs) > 1 else None,
        )

        # Update policy
        if algorithm == "reinforce":
            stats = train_reinforce(policy_wrapper, optimizer, episodes, gamma=gamma)
        else:
            stats = train_a2c(
                policy_wrapper, model_with_value, optimizer, episodes,
                gamma=gamma, lam=lam, value_coef=value_coef, entropy_coef=entropy_coef,
            )

        collect_time = time.time() - it_start

        # Evaluate
        if it % eval_interval == 0 or it == iterations:
            model.eval()
            if value_head is not None:
                value_head.eval()

            eval_stats = evaluate_winrate(
                env, policy_wrapper,
                n_matches=eval_matches,
                obs_normalizer=obs_normalizer,
                opponent_envs=eval_envs if len(eval_envs) > 1 else None,
            )
            win_rate = eval_stats["win_rate"]

            improved = ""
            if win_rate > best_win_rate:
                best_win_rate = win_rate
                improved = " *best*"

                # Save checkpoint
                ckpt_data = {
                    "model_state_dict": model.state_dict(),
                    "obs_dim": obs_dim,
                    "hidden_dim": hidden_dim,
                    "latent_dim": latent_dim,
                    "mode": policy_mode,
                    "iteration": it,
                    "win_rate": win_rate,
                    "algorithm": algorithm,
                    "opponent": ",".join(opp_names),
                    "jepa_checkpoint": jepa_checkpoint,
                    "unfreeze_encoder": unfreeze_encoder,
                    "encoder_lr": encoder_lr,
                    "residual": residual,
                }
                if obs_mean is not None:
                    ckpt_data["obs_mean"] = obs_mean
                    ckpt_data["obs_std"] = obs_std
                if value_head is not None:
                    ckpt_data["value_head_state_dict"] = value_head.state_dict()
                if residual and hasattr(model, 'residual_head') and model.residual_head is not None:
                    ckpt_data["residual_head_state_dict"] = model.residual_head.state_dict()

                torch.save(ckpt_data, output_dir / "best.pt")

            elapsed = time.time() - t_start
            per_opp_str = ""
            if "per_opponent" in eval_stats:
                per_opp_str = "  " + "  ".join(
                    f"{name}:{s['win_rate']:.0%}" for name, s in eval_stats["per_opponent"].items()
                )
            print(
                f"  Iter {it}/{iterations} ({collect_time:.1f}s): "
                f"loss={stats.get('loss', stats.get('policy_loss', 0)):.4f}  "
                f"reward={stats['total_reward']:.1f}  "
                f"steps={stats['total_steps']}  "
                f"win_rate={win_rate:.0%}{improved}{per_opp_str}  "
                f"total={elapsed:.0f}s"
            )
        else:
            elapsed = time.time() - t_start
            print(
                f"  Iter {it}/{iterations} ({collect_time:.1f}s): "
                f"loss={stats.get('loss', stats.get('policy_loss', 0)):.4f}  "
                f"reward={stats['total_reward']:.1f}  "
                f"steps={stats['total_steps']}  "
                f"total={elapsed:.0f}s"
            )

    # Final evaluation
    model.eval()
    if value_head is not None:
        value_head.eval()
    final_stats = evaluate_winrate(
        env, policy_wrapper,
        n_matches=20,
        obs_normalizer=obs_normalizer,
        opponent_envs=eval_envs if len(eval_envs) > 1 else None,
    )

    # Save final checkpoint
    ckpt_data = {
        "model_state_dict": model.state_dict(),
        "obs_dim": obs_dim,
        "hidden_dim": hidden_dim,
        "latent_dim": latent_dim,
        "mode": policy_mode,
        "iteration": iterations,
        "win_rate": final_stats["win_rate"],
        "algorithm": algorithm,
        "opponent": ",".join(opp_names),
        "jepa_checkpoint": jepa_checkpoint,
        "unfreeze_encoder": unfreeze_encoder,
        "encoder_lr": encoder_lr,
        "residual": residual,
    }
    if obs_mean is not None:
        ckpt_data["obs_mean"] = obs_mean
        ckpt_data["obs_std"] = obs_std
    if value_head is not None:
        ckpt_data["value_head_state_dict"] = value_head.state_dict()
    if residual and hasattr(model, 'residual_head') and model.residual_head is not None:
        ckpt_data["residual_head_state_dict"] = model.residual_head.state_dict()
    torch.save(ckpt_data, output_dir / "final.pt")

    print(f"\nTraining complete!")
    print(f"  Final: {final_stats['wins']}/{final_stats['wins']+final_stats['losses']+final_stats['draws']} wins "
          f"({final_stats['win_rate']:.0%} win rate)")
    if "per_opponent" in final_stats:
        for name, s in final_stats["per_opponent"].items():
            print(f"    vs {name}: {s['win_rate']:.0%}")
    print(f"  Best win rate: {best_win_rate:.0%}")
    print(f"  Checkpoints: {output_dir}")

    for e in train_envs:
        e.close()
    for _, e in eval_envs:
        e.close()
    return model


# =========================================================================
# CLI
# =========================================================================

def main():
    parser = argparse.ArgumentParser(description="Online RL fine-tuning from BC policy")
    parser.add_argument("--bc-checkpoint", type=str, default=None,
                        help="BC checkpoint to initialize from (optional)")
    parser.add_argument("--jepa-checkpoint", type=str, default=None,
                        help="JEPA+BC checkpoint to initialize from (optional, overrides --bc-checkpoint)")
    parser.add_argument("--a2c-checkpoint", type=str, default=None,
                        help="A2C checkpoint to warm-start from (loads encoder+policy+value, overrides --jepa-checkpoint)")
    parser.add_argument("--opponent", type=str, default="Smesh Bot",
                        help="Opponent brain name (default: Smesh Bot)")
    parser.add_argument("--opponents", type=str, default=None,
                        help="Comma-separated list of opponent brain names for round-robin training (overrides --opponent). "
                             "Use 'QTable-Smesh' or 'QTable-RR' for pre-trained QTableBot opponents.")
    parser.add_argument("--qtable-checkpoint", type=str, default=None,
                        help="Checkpoint path for QTableBot opponents (default: vendor/smeshlite/agents/checkpoints/qtable_bot_roundrobin.json)")
    parser.add_argument("--eval-opponents", type=str, default=None,
                        help="Comma-separated opponent names for evaluation (default: same as --opponents)")
    parser.add_argument("--algorithm", choices=["reinforce", "a2c"], default="reinforce",
                        help="RL algorithm (default: reinforce)")
    parser.add_argument("--policy-mode", choices=["mlp", "gru"], default="mlp",
                        help="Policy architecture (default: mlp)")
    parser.add_argument("--iterations", type=int, default=50,
                        help="Number of training iterations (default: 50)")
    parser.add_argument("--episodes-per-iter", type=int, default=10,
                        help="Episodes to collect per iteration (default: 10)")
    parser.add_argument("--eval-interval", type=int, default=5,
                        help="Evaluate every N iterations (default: 5)")
    parser.add_argument("--eval-matches", type=int, default=5,
                        help="Matches per evaluation (default: 5)")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lam", type=float, default=0.95,
                        help="GAE lambda for A2C (default: 0.95)")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--no-dense-reward", action="store_true",
                        help="Disable DenseReward wrapper (use sparse env reward)")
    parser.add_argument("--output-dir", default="checkpoints/online")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--curriculum-opponent", type=str, default=None,
                        help="Start training vs this opponent, then switch to --opponent at --curriculum-switch-iter")
    parser.add_argument("--curriculum-switch-iter", type=int, default=10,
                        help="Iteration at which to switch from curriculum opponent to target opponent (default: 10)")
    parser.add_argument("--unfreeze-encoder", action="store_true",
                        help="Unfreeze JEPA encoder during online RL (backprop through encoder)")
    parser.add_argument("--encoder-lr", type=float, default=None,
                        help="Separate LR for encoder when --unfreeze-encoder (default: lr*0.1)")
    parser.add_argument("--residual", action="store_true",
                        help="Use ResFiT residual policy (freeze BC base, train lightweight residual)")
    parser.add_argument("--residual-alpha", type=float, default=1.0,
                        help="Max magnitude of residual corrections (default: 1.0)")
    parser.add_argument("--self-play", action="store_true",
                        help="Add the agent's own current policy as a training opponent (self-play). Updated every 5 iterations.")
    parser.add_argument("--fighting-features", action="store_true",
                        help="Append QTableBot-style derived features (dx, dy, dx_facing, dvx, dvy, opp_threat, self_hitstun, edge_left, edge_right) to obs. Obs goes from 53 to 62.")
    parser.add_argument("--time-penalty", type=float, default=0.0,
                        help="Per-frame time penalty (anti-stall, default 0.0)")
    parser.add_argument("--urgency", type=float, default=0.0,
                        help="Growing urgency penalty: urgency * (frame/time_limit) per frame (default 0.0)")
    parser.add_argument("--no-damage-penalty", type=float, default=0.0,
                        help="Penalty if agent deals 0 cumulative damage at episode end (default 0.0)")
    parser.add_argument("--proximity", type=float, default=0.0,
                        help="Proximity reward: being close to opponent (default 0.0)")
    parser.add_argument("--attack-reward", type=float, default=0.0,
                        help="Reward for pressing the attack button (default 0.0)")
    parser.add_argument("--offstage-penalty", type=float, default=0.0,
                        help="Per-frame penalty when agent is off-stage (|x|>340 or y>200, default 0.0)")
    parser.add_argument("--aerial-attack", type=float, default=0.0,
                        help="Reward for attacking while airborne (aerial pressure, default 0.0)")
    args = parser.parse_args()

    train_online(
        bc_checkpoint=args.bc_checkpoint,
        jepa_checkpoint=args.jepa_checkpoint,
        a2c_checkpoint=args.a2c_checkpoint,
        opponent=args.opponent,
        opponents=[s.strip() for s in args.opponents.split(',')] if args.opponents else None,
        qtable_checkpoint=args.qtable_checkpoint,
        eval_opponents=[s.strip() for s in args.eval_opponents.split(',')] if args.eval_opponents else None,
        algorithm=args.algorithm,
        policy_mode=args.policy_mode,
        iterations=args.iterations,
        episodes_per_iter=args.episodes_per_iter,
        eval_interval=args.eval_interval,
        eval_matches=args.eval_matches,
        gamma=args.gamma,
        lam=args.lam,
        lr=args.lr,
        value_coef=args.value_coef,
        entropy_coef=args.entropy_coef,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        dense_reward=not args.no_dense_reward,
        output_dir=args.output_dir,
        device=args.device,
        curriculum_opponent=args.curriculum_opponent,
        curriculum_switch_iter=args.curriculum_switch_iter,
        unfreeze_encoder=args.unfreeze_encoder,
        encoder_lr=args.encoder_lr,
        residual=args.residual,
        residual_alpha=args.residual_alpha,
        self_play=args.self_play,
        fighting_features=args.fighting_features,
        reward_config=RewardConfig(
            damage_dealt_scale=0.1,
            damage_received_scale=-0.05,
            ko_reward=1.0,
            death_penalty=-1.0,
            approach_reward=True,
            approach_scale=0.002,
            time_penalty_scale=args.time_penalty,
            urgency_scale=args.urgency,
            no_damage_penalty=args.no_damage_penalty,
            proximity_scale=args.proximity,
            attack_scale=args.attack_reward,
            offstage_penalty=args.offstage_penalty,
            aerial_attack_scale=args.aerial_attack,
        ) if any([args.time_penalty, args.urgency, args.no_damage_penalty, args.proximity, args.attack_reward, args.offstage_penalty, args.aerial_attack]) else None,
    )


if __name__ == "__main__":
    main()
