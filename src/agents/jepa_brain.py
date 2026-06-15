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

from collections import deque

import numpy as np
import torch

from smeshlite.core.brain import CharacterBrain, BrainContext, InputState, brain_context_to_full_obs


# ctx:annotate JEPABrain
class JEPABrain(CharacterBrain):
    """
    ML agent that uses a trained JEPA encoder + policy head.

    The brain normalizes observations using the stored mean/std from
    the training checkpoint, encodes them with the JEPA encoder (GRU),
    and uses the policy head to select actions (4 independent buttons).

    Supports frame stacking: when frame_stack > 1, the brain stacks
    the last K observations into a single input. This provides
    temporal context for non-recurrent (MLP) encoders that lack
    internal state. For GRU encoders, frame stacking adds velocity
    and acceleration cues on top of the recurrent hidden state.
    """

    BRAIN_NAME = "JEPA Agent"

    def __init__(
        self,
        checkpoint_path: str,
        device: str = "cpu",
        threshold: float = 0.0,
        frame_stack: int = 1,
    ) -> None:
        """
        Args:
            checkpoint_path: path to a policy checkpoint (.pt file)
            device: torch device (default: cpu)
            threshold: logit threshold for action selection (0.0 = 50% probability)
            frame_stack: number of frames to stack (1 = no stacking, 4 = stack last 4)
        """
        self._device = device
        self._threshold = threshold
        self._frame_stack = frame_stack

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
        from src.models.attention_encoder import SmeshAttentionEncoder
        from src.training.train_policy import PolicyHead, JEPABCPolicy

        cfg = ckpt["encoder_config"]
        enc_state = ckpt.get("encoder_state_dict", {})
        use_attention = cfg.get("attention", False)

        if use_attention:
            d_model = cfg.get("d_model", 64)
            n_heads = cfg.get("n_heads", 4)
            n_layers = cfg.get("n_attn_layers", 1)
            mlp_hidden = self._infer_attn_mlp_hidden(enc_state)

            self._encoder = SmeshAttentionEncoder(
                obs_dim=cfg["obs_dim"],
                latent_dim=cfg["latent_dim"],
                d_model=d_model,
                n_heads=n_heads,
                n_layers=n_layers,
                mlp_hidden=mlp_hidden,
            ).to(device)
            if enc_state:
                self._encoder.load_state_dict(enc_state)
        else:
            hidden_dim = self._infer_hidden_dim_from_state(cfg["mode"], enc_state)
            effective_obs_dim = cfg["obs_dim"] * frame_stack

            self._encoder = SmeshEncoder(
                obs_dim=effective_obs_dim,
                latent_dim=cfg["latent_dim"],
                hidden_dim=hidden_dim,
                mode=cfg["mode"],
                history_len=cfg["history_len"],
            ).to(device)
            if enc_state:
                if frame_stack > 1 and cfg["mode"] == "mlp":
                    old_w = enc_state.get("net.0.weight")
                    old_b = enc_state.get("net.0.bias")
                    if old_w is not None:
                        new_w = torch.cat([old_w] * frame_stack, dim=1) / frame_stack
                        enc_state["net.0.weight"] = new_w
                elif frame_stack > 1 and cfg["mode"] == "gru":
                    old_w = enc_state.get("gru.weight_ih_l0")
                    if old_w is not None:
                        new_w = torch.cat([old_w] * frame_stack, dim=1) / frame_stack
                        enc_state["gru.weight_ih_l0"] = new_w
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

        # Frame buffer for stacking
        self._base_obs_dim = cfg["obs_dim"]
        self._frame_buffer: deque[np.ndarray] | None = None
        if frame_stack > 1:
            from collections import deque
            self._frame_buffer = deque(maxlen=frame_stack)

    def reset_hidden(self) -> None:
        """Clear the GRU hidden state and frame buffer (call between episodes)."""
        self._hidden = None
        if self._frame_buffer is not None:
            self._frame_buffer.clear()

    @staticmethod
    def _infer_hidden_dim_from_state(mode: str, state_dict: dict) -> int:
        """Derive hidden_dim from the first layer's output features."""
        if not state_dict:
            return 128  # fallback default
        if mode == "mlp":
            w = state_dict.get("net.0.weight")
            if w is not None:
                return w.shape[0]
        else:
            w = state_dict.get("gru.weight_ih_l0")
            if w is not None:
                return w.shape[0] // 3
        return 128

    @staticmethod
    def _infer_attn_mlp_hidden(state_dict: dict) -> int:
        """Derive mlp_hidden from attention encoder state dict."""
        if not state_dict:
            return 128
        w = state_dict.get("to_latent.0.weight")
        if w is not None:
            return w.shape[0]
        return 128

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

        # Frame stacking
        if self._frame_buffer is not None:
            # Buffer stores normalized numpy arrays
            self._frame_buffer.append(obs_tensor.squeeze(0).cpu().numpy())
            if len(self._frame_buffer) < self._frame_stack:
                # Pad with duplicates of current frame
                while len(self._frame_buffer) < self._frame_stack:
                    self._frame_buffer.appendleft(obs_tensor.squeeze(0).cpu().numpy())
            stacked = np.concatenate(list(self._frame_buffer), axis=0)
            obs_tensor = torch.from_numpy(stacked).unsqueeze(0).to(self._device)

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

        # Inference bias: anti-chase during edge-guard KO
        if obs_np.shape[0] >= 24:
            self_x = obs_np[0]
            self_y = obs_np[1]
            self_air = obs_np[9]
            opp_x = obs_np[12]
            opp_y = obs_np[13]
            opp_dmg = obs_np[16]

            opp_offstage = abs(opp_x) > 400 or opp_y > 280
            self_grounded_near_edge = (abs(self_x) > 200 and abs(self_x) < 340
                                       and self_y < 80 and self_air < 0.5)
            opp_ko_range = opp_dmg > 120

            if opp_offstage and self_grounded_near_edge and opp_ko_range:
                out.up = False  # don't jump off to chase
                if self_x >= 0:
                    out.right = True
                else:
                    out.left = True
                out.attack = True

            # Approach bias for passive opponents
            dx = opp_x - self_x
            dist = abs(dx)
            if dist > 150.0 and not out.attack:
                if dx > 0:
                    out.right = True
                else:
                    out.left = True
            elif dist < 80.0 and not out.attack:
                out.attack = True
