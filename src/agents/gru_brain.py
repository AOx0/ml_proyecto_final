"""GRU-based inference brain. No opponent ID, no inference biases.

The GRU hidden state carries temporal context across frames,
letting the agent track opponent habits and adapt without being
told who it's fighting. It figures that out from behavior.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from smeshlite.core.brain import CharacterBrain, BrainContext, InputState, brain_context_to_full_obs


# ctx:annotate GRUBrain
class GRUBrain(CharacterBrain):
    """GRU agent brain. No inference biases. Adapts to any opponent via hidden state."""

    BRAIN_NAME = "GRU Agent"

    def __init__(
        self,
        checkpoint_path: str,
        device: str = "cpu",
        threshold: float = 0.0,
        context_frames: int = 32,
    ) -> None:
        """GRU agent brain.

        Args:
            checkpoint_path: path to checkpoint
            device: torch device
            threshold: logit threshold for actions
            context_frames: reset GRU hidden every this many frames so
                the hidden state stays in the same regime as training
                (which used seq_len=32). Set to 0 for infinite context.
        """
        self._device = device
        self._threshold = threshold
        self._hidden = None
        self._context_frames = context_frames
        self._frame_count = 0
        self._frame_stack = 0
        self._frame_buffer = None
        self._base_obs_dim = 53  # will be updated from checkpoint

        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

        # Load normalization stats
        obs_mean = ckpt.get("obs_mean")
        obs_std = ckpt.get("obs_std")
        if obs_mean is not None and obs_std is not None:
            self._obs_mean = (
                torch.from_numpy(obs_mean).float().to(device)
                if isinstance(obs_mean, np.ndarray) else obs_mean.float().to(device)
            )
            self._obs_std = (
                torch.from_numpy(obs_std).float().to(device)
                if isinstance(obs_std, np.ndarray) else obs_std.float().to(device)
            )
        else:
            self._obs_mean = None
            self._obs_std = None

        # Detect checkpoint format:
        #   A2C format: model_state_dict (JEPAOnlinePolicy), encoder_config
        #   BC format: encoder_state_dict, policy_head_state_dict, obs_dim, etc.
        from src.models.jepa import SmeshEncoder
        from src.training.train_policy import PolicyHead

        has_model_state = "model_state_dict" in ckpt
        has_encoder_state = "encoder_state_dict" in ckpt

        if has_model_state:
            # A2C checkpoint: model_state_dict contains encoder + policy_head
            model_state = ckpt["model_state_dict"]
            enc_state = {k.replace("encoder.", ""): v
                        for k, v in model_state.items() if k.startswith("encoder.")}
            pol_state = {k.replace("policy_head.", ""): v
                        for k, v in model_state.items() if k.startswith("policy_head.")}

            # Get arch params from checkpoint or infer from weights
            obs_dim = ckpt.get("obs_dim", 53)
            latent_dim = ckpt.get("latent_dim", 64)
            encoder_mode = ckpt.get("encoder_mode", None)

            # Infer encoder_mode and hidden_dim from state dict if not stored
            if encoder_mode is None:
                encoder_mode = "gru" if any("gru." in k for k in enc_state) else "mlp"

            # Infer hidden_dim from GRU weights
            w = enc_state.get("gru.weight_ih_l0")
            if w is not None:
                hidden_dim = w.shape[0] // 3
            else:
                w_mlp = enc_state.get("net.0.weight")
                hidden_dim = w_mlp.shape[0] if w_mlp is not None else 128

            self._encoder = SmeshEncoder(obs_dim, latent_dim, hidden_dim, mode=encoder_mode).to(device)
            if enc_state:
                self._encoder.load_state_dict(enc_state)
            self._encoder.eval()

            self._policy = PolicyHead(latent_dim).to(device)
            if pol_state:
                self._policy.load_state_dict(pol_state)
            self._policy.eval()

            self._obs_dim = obs_dim

        elif has_encoder_state:
            # BC/JEPA checkpoint: separate encoder + policy head state dicts
            obs_dim = ckpt.get("obs_dim", 53)
            latent_dim = ckpt.get("latent_dim", 64)
            hidden_dim = ckpt.get("hidden_dim", 128)
            encoder_mode = ckpt.get("encoder_mode", "gru")

            self._encoder = SmeshEncoder(obs_dim, latent_dim, hidden_dim, mode=encoder_mode).to(device)
            enc_state = ckpt.get("encoder_state_dict", {})
            if enc_state:
                self._encoder.load_state_dict(enc_state)
            self._encoder.eval()

            self._policy = PolicyHead(latent_dim).to(device)
            policy_state = ckpt.get("policy_head_state_dict", {})
            if policy_state:
                self._policy.load_state_dict(policy_state)
            self._policy.eval()

            self._obs_dim = obs_dim
        else:
            raise ValueError(f"Checkpoint has neither model_state_dict nor encoder_state_dict: {list(ckpt.keys())}")

        # Frame stacking support
        self._frame_stack = ckpt.get('frame_stack', 0)
        self._base_obs_dim = ckpt.get('base_obs_dim', self._obs_dim)
        if self._frame_stack > 0:
            from collections import deque
            self._frame_buffer = deque(maxlen=self._frame_stack)
            self._obs_dim = self._base_obs_dim  # input obs is base dim

        # Normalization: skip if checkpoint says normalize=False
        self._skip_normalize = ckpt.get('normalize', True) is False
        if self._skip_normalize:
            self._obs_mean = None
            self._obs_std = None

    def think(self, context: BrainContext, out: InputState) -> None:
        out.clear()

        # Reset hidden state every context_frames to match training regime
        self._frame_count += 1
        if self._context_frames > 0 and self._frame_count > self._context_frames:
            self._hidden = None
            self._frame_count = 1

        obs_list = brain_context_to_full_obs(context)
        obs_np = np.array(obs_list, dtype=np.float32)

        # Apply frame stacking
        if self._frame_stack > 0:
            self._frame_buffer.append(obs_np)
            while len(self._frame_buffer) < self._frame_stack:
                self._frame_buffer.appendleft(obs_np.copy())
            obs_np = np.concatenate(list(self._frame_buffer), axis=0)

        obs_tensor = torch.from_numpy(obs_np).unsqueeze(0).float()

        if not self._skip_normalize and self._obs_mean is not None:
            obs_tensor = (obs_tensor - self._obs_mean) / (self._obs_std + 1e-8)

        with torch.no_grad():
            z, self._hidden = self._encoder(obs_tensor, self._hidden)
            logits = self._policy(z).squeeze(0)

        actions = (logits > self._threshold).float()
        out.left = bool(actions[0])
        out.right = bool(actions[1])
        out.up = bool(actions[2])
        out.attack = bool(actions[3])

    def reset_hidden(self):
        """Reset GRU hidden state and frame buffer. Call at episode start."""
        self._hidden = None
        self._frame_count = 0
        if self._frame_buffer is not None:
            self._frame_buffer.clear()
