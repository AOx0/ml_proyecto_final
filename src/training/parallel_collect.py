"""Parallel episode collection for SmeshLite A2C training.

Uses multiprocessing.Pool to collect episodes across multiple CPU cores.
Each worker creates its own env and model copy from a serialized state dict.
"""
from __future__ import annotations

import numpy as np
import torch

from smeshlite.env import SmeshLiteEnv
from smeshlite.core.brain import CharacterBrain
from src.wrappers import DenseReward, RewardConfig


# ctx:annotate _worker_collect_episode
def _worker_collect_episode(work_item):
    """Collect a single episode in a subprocess. Must be top-level for pickling."""
    opp_name, ep_idx, model_state, reward_config_dict, obs_mean, obs_std, explore = work_item

    try:
        # Rebuild reward config from dict
        rcfg = RewardConfig(**reward_config_dict) if reward_config_dict else RewardConfig()

        # Create env
        env = SmeshLiteEnv(
            obs_mode="full", action_mode="single",
            render_mode="none", opponent_brain=opp_name,
        )
        env = DenseReward(env, cfg=rcfg)

        # Rebuild model from state dict
        from src.models.jepa import SmeshEncoder
        from src.training.train_policy import PolicyHead
        from src.training.train_online import JEPAOnlinePolicy, PolicyWrapper

        enc_state = {k.replace('encoder.', ''): v for k, v in model_state.items() if k.startswith('encoder.')}
        w0 = enc_state.get('net.0.weight')
        hidden_dim = w0.shape[0] if w0 is not None else 128
        enc = SmeshEncoder(53, 64, hidden_dim, 'mlp')
        enc_state_t = {k: torch.from_numpy(v) for k, v in enc_state.items()}
        enc.load_state_dict(enc_state_t)

        pol_state = {k.replace('policy_head.', ''): v for k, v in model_state.items() if k.startswith('policy_head.')}
        pol = PolicyHead(64)
        pol_state_t = {k: torch.from_numpy(v) for k, v in pol_state.items()}
        pol.load_state_dict(pol_state_t)

        model = JEPAOnlinePolicy(enc, pol, None)
        model.eval()
        pw = PolicyWrapper(model, mode='jepa', device='cpu')

        # Collect episode
        obs, info = env.reset()
        model.reset_hidden()

        data = {'obs': [], 'actions': [], 'log_probs': [], 'rewards': [], 'values': [], 'masks': []}
        done = False
        while not done:
            # Normalize
            if obs_mean is not None:
                norm_obs = (obs - obs_mean) / (obs_std + 1e-8)
            else:
                norm_obs = obs

            action, log_prob, value = pw.select_action(norm_obs, explore=explore)
            step_action = action.astype(np.int8)
            obs_next, reward, terminated, truncated, info = env.step(step_action)
            masks = info.get('action_masks', [[True]*4]*2)
            p0_mask = np.array(masks[0], dtype=np.float32) if len(masks) > 0 else np.ones(4)

            data['obs'].append(np.array(norm_obs, dtype=np.float32))
            data['actions'].append(action)
            # Detach tensors so they can be pickled across processes
            data['log_probs'].append(log_prob.detach().item() if isinstance(log_prob, torch.Tensor) else log_prob)
            data['rewards'].append(float(reward))
            data['values'].append(value.detach().item() if isinstance(value, torch.Tensor) else value)
            data['masks'].append(p0_mask)

            obs = obs_next
            done = terminated or truncated

        env.close()
        return data

    except Exception as e:
        import traceback
        traceback.print_exc()
        return None
