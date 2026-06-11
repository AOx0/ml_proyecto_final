"""
JEPABrain -- deploy a trained JEPA + policy model as a CharacterBrain.

When using JEPABrain with the live env, observations must be normalized
using the same stats the model was trained with. The brain loads these
from the checkpoint file.

Usage in SmeshLite::

    from smeshlite import SmeshLiteEnv
    from agents.jepa_brain import JEPABrain

    brain = JEPABrain("checkpoints/policy.pt")
    env = SmeshLiteEnv(opponent_brain=brain)
    obs, _ = env.reset()
    ...

Or via brain registry (if placed in /agents)::

    env = SmeshLiteEnv(opponent_brain="JEPA Agent")
"""
from __future__ import annotations

import numpy as np
import torch

from smeshlite.core.brain import CharacterBrain, BrainContext, InputState, brain_context_to_full_obs


class JEPABrain(CharacterBrain):
    """
    ML agent that uses a trained JEPA encoder + policy head.

    The brain normalizes observations using the stored mean/std from
    the training checkpoint, encodes them with the JEPA encoder (GRU),
    and uses the policy head to select actions (4 independent buttons).
    """

    BRAIN_NAME = "JEPA Agent"

    def __init__(
        self,
        checkpoint_path: str,
        device: str = "cpu",
        threshold: float = 0.0,
    ) -> None:
        """
        Args:
            checkpoint_path: path to a policy checkpoint (.pt file)
            device: torch device (default: cpu)
            threshold: logit threshold for action selection (0.0 = 50% probability)
        """
        self._device = device
        self._threshold = threshold

        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

        # Load normalization stats
        obs_mean = ckpt.get("obs_mean")
        obs_std = ckpt.get("obs_std")
        if obs_mean is not None and obs_std is not None:
            self._obs_mean = torch.from_numpy(obs_mean).float().to(device) if isinstance(obs_mean, np.ndarray) else obs_mean.float().to(device)
            self._obs_std = torch.from_numpy(obs_std).float().to(device) if isinstance(obs_std, np.ndarray) else obs_std.float().to(device)
        else:
            self._obs_mean = None
            self._obs_std = None

        # Build encoder
        from src.models.jepa import SmeshEncoder
        from src.training.train_policy import PolicyHead, JEPABCPolicy

        cfg = ckpt["encoder_config"]
        # Derive hidden_dim from the checkpoint's encoder state dict
        enc_state = ckpt.get("encoder_state_dict", {})
        hidden_dim = self._infer_hidden_dim_from_state(cfg["mode"], enc_state)

        self._encoder = SmeshEncoder(
            obs_dim=cfg["obs_dim"],
            latent_dim=cfg["latent_dim"],
            hidden_dim=hidden_dim,
            mode=cfg["mode"],
            history_len=cfg["history_len"],
        ).to(device)
        if enc_state:
            self._encoder.load_state_dict(enc_state)
        self._encoder.eval()

        # Build policy head
        self._policy = PolicyHead(latent_dim=cfg["latent_dim"]).to(device)
        policy_state = ckpt.get("policy_state_dict", {})
        if policy_state:
            self._policy.load_state_dict(policy_state)
        self._policy.eval()

        # GRU hidden state (for recurrent encoding across frames)
        self._hidden: torch.Tensor | None = None

    def reset_hidden(self) -> None:
        """Clear the GRU hidden state (call between episodes)."""
        self._hidden = None

    @staticmethod
    def _infer_hidden_dim_from_state(mode: str, state_dict: dict) -> int:
        """Derive hidden_dim from the first layer's output features."""
        if not state_dict:
            return 128  # fallback default
        if mode == "mlp":
            # net.0.weight shape: (hidden_dim, obs_dim)
            w = state_dict.get("net.0.weight")
            if w is not None:
                return w.shape[0]
        else:
            # gru.weight_ih_l0 shape: (3*hidden_dim, obs_dim)
            w = state_dict.get("gru.weight_ih_l0")
            if w is not None:
                return w.shape[0] // 3
        return 128  # fallback

    def think(self, context: BrainContext, out: InputState) -> None:
        """Encode obs, run policy head, write actions to out."""
        out.clear()

        # Build full obs vector from brain context
        obs_list = brain_context_to_full_obs(context)
        obs_np = np.array(obs_list, dtype=np.float32)

        # Normalize
        if self._obs_mean is not None:
            obs_tensor = torch.from_numpy(obs_np).unsqueeze(0).to(self._device)
            obs_tensor = (obs_tensor - self._obs_mean) / self._obs_std
        else:
            obs_tensor = torch.from_numpy(obs_np).unsqueeze(0).to(self._device)

        # Encode
        with torch.no_grad():
            z, self._hidden = self._encoder(obs_tensor, self._hidden)

            # Policy head
            logits = self._policy(z)  # (1, 4)
            logits = logits.squeeze(0)  # (4,)

        # Apply threshold to get binary actions
        out.left = bool(logits[0] > self._threshold)
        out.right = bool(logits[1] > self._threshold)
        out.up = bool(logits[2] > self._threshold)
        out.attack = bool(logits[3] > self._threshold)
