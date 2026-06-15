"""Evaluate various agents against all opponents for the comparison table."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "vendor", "smeshlite"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
import numpy as np
import torch

from smeshlite.core.match import Match, MatchConfig
from smeshlite.core.brain import CharacterBrain, BrainContext, InputState, brain_context_to_full_obs


class UnifiedBrain(CharacterBrain):
    """Brain that auto-detects checkpoint format (BC, JEPA+BC, A2C)."""
    BRAIN_NAME = "UnifiedBrain"

    def __init__(self, ckpt_path: str, device: str = "cpu"):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        obs_mean = ckpt["obs_mean"]
        obs_std = ckpt["obs_std"]
        self._obs_mean = torch.from_numpy(obs_mean).float() if isinstance(obs_mean, np.ndarray) else obs_mean.float()
        self._obs_std = torch.from_numpy(obs_std).float() if isinstance(obs_std, np.ndarray) else obs_std.float()
        self._hidden = None

        if "encoder_config" in ckpt:
            # JEPA+BC format (jepa_aux_bc_frozen.pt)
            from src.models.jepa import SmeshEncoder
            from src.training.train_policy import PolicyHead
            cfg = ckpt["encoder_config"]
            hidden_dim = self._infer_hidden(cfg["mode"], ckpt.get("encoder_state_dict", {}))
            self._encoder = SmeshEncoder(cfg["obs_dim"], cfg["latent_dim"], hidden_dim, mode=cfg["mode"])
            if ckpt.get("encoder_state_dict"):
                self._encoder.load_state_dict(ckpt["encoder_state_dict"])
            self._encoder.eval()
            self._policy = PolicyHead(cfg["latent_dim"])
            if ckpt.get("policy_state_dict"):
                self._policy.load_state_dict(ckpt["policy_state_dict"])
            self._policy.eval()
            self._mode = "jepa"
            self._latent_dim = cfg["latent_dim"]
        elif "model_state_dict" in ckpt and ckpt.get("mode") == "jepa":
            # A2C format (best_all_opp.pt)
            from src.models.jepa import SmeshEncoder
            from src.training.train_policy import PolicyHead
            enc_state = {k.replace("encoder.", ""): v for k, v in ckpt["model_state_dict"].items() if k.startswith("encoder.")}
            hidden_dim = self._infer_hidden("mlp", enc_state)
            self._encoder = SmeshEncoder(ckpt["obs_dim"], ckpt["latent_dim"], hidden_dim, mode="mlp")
            if enc_state:
                self._encoder.load_state_dict(enc_state)
            self._encoder.eval()
            pol_state = {k.replace("policy_head.", ""): v for k, v in ckpt["model_state_dict"].items() if k.startswith("policy_head.")}
            self._policy = PolicyHead(ckpt["latent_dim"])
            if pol_state:
                self._policy.load_state_dict(pol_state)
            self._policy.eval()
            self._mode = "jepa"
            self._latent_dim = ckpt["latent_dim"]
        elif "model_state_dict" in ckpt and ckpt.get("mode") in ("mlp", None):
            # Direct BC MLP format (direct_bc_mlp.pt)
            from src.baselines import DirectBCPolicyMLP
            self._model = DirectBCPolicyMLP(obs_dim=53, n_actions=4, hidden_dim=128)
            self._model.load_state_dict(ckpt["model_state_dict"])
            self._model.eval()
            self._mode = "direct_mlp"
            self._latent_dim = 64
        else:
            raise ValueError(f"Unknown checkpoint format: {list(ckpt.keys())}")

    @staticmethod
    def _infer_hidden(mode, state_dict):
        if mode == "gru":
            w = state_dict.get("gru.weight_ih_l0")
            return w.shape[0] // 3 if w is not None else 128
        else:
            w = state_dict.get("net.0.weight")
            return w.shape[0] if w is not None else 128

    def think(self, context: BrainContext, out: InputState) -> None:
        out.clear()
        obs_list = brain_context_to_full_obs(context)
        obs_np = np.array(obs_list, dtype=np.float32)
        obs_t = (torch.from_numpy(obs_np).unsqueeze(0) - self._obs_mean) / (self._obs_std + 1e-8)

        with torch.no_grad():
            if self._mode == "jepa":
                z, self._hidden = self._encoder(obs_t, self._hidden)
                logits = self._policy(z).squeeze(0)
            elif self._mode == "direct_mlp":
                logits = self._model(obs_t).squeeze(0)

        out.left = bool(logits[0] > 0)
        out.right = bool(logits[1] > 0)
        out.up = bool(logits[2] > 0)
        out.attack = bool(logits[3] > 0)


def make_builtin(spec):
    if spec == "smesh":
        from agents.smesh_bot import SmeshBot
        return SmeshBot()
    elif spec == "qtable_rr":
        from agents.qtable_bot import QTableBot
        return QTableBot(q_table_path="vendor/smeshlite/agents/checkpoints/qtable_bot_roundrobin.json", epsilon=0.0, alpha=0.0)
    elif spec == "qtable_smesh":
        from agents.qtable_bot import QTableBot
        return QTableBot(q_table_path="vendor/smeshlite/agents/checkpoints/qtable_bot.json", epsilon=0.0, alpha=0.0)
    elif spec == "random":
        from agents.random_bot import RandomBot
        return RandomBot()
    elif spec == "chaser":
        from agents.chaser_bot import ChaserBot
        return ChaserBot()
    raise ValueError(f"Unknown: {spec}")


def run_match(p0, p1, stocks=3, time_limit=7200):
    config = MatchConfig(stocks=stocks, time_limit=time_limit)
    match = Match(config)
    match.reset(n_players=2)
    match.characters[0].set_brain(p0)
    match.characters[1].set_brain(p1)
    for b in (p0, p1):
        if hasattr(b, "new_episode"): b.new_episode()
        if hasattr(b, "_hidden"): b._hidden = None
    for _ in range(time_limit + 200):
        match.tick()
        if match.done:
            return match.winner
    return -1


def evaluate(p0, p1, n=50, stocks=3):
    w = l = d = 0
    for _ in range(n):
        r = run_match(p0, p1, stocks=stocks)
        if r == 0: w += 1
        elif r == 1: l += 1
        else: d += 1
    t = w + l + d
    return w, l, d, w / t * 100 if t else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=50)
    args = ap.parse_args()

    N = args.matches

    # All matchups needed for the comparison table
    # Format: (p0_spec, p0_name, p1_spec, p1_name, stocks)
    matchups = [
        # --- 1-stock ---
        ("smesh", "Smesh Bot", "random", "Random Bot", 1),
        ("smesh", "Smesh Bot", "chaser", "Chaser Bot", 1),
        ("smesh", "Smesh Bot", "qtable_rr", "QTable-RR", 1),
        ("smesh", "Smesh Bot", "qtable_smesh", "QTable-Smesh", 1),
        ("qtable_rr", "QTable-RR", "random", "Random Bot", 1),
        ("qtable_rr", "QTable-RR", "chaser", "Chaser Bot", 1),
        ("qtable_rr", "QTable-RR", "smesh", "Smesh Bot", 1),
        ("qtable_rr", "QTable-RR", "qtable_smesh", "QTable-Smesh", 1),
        ("qtable_smesh", "QTable-Smesh", "random", "Random Bot", 1),
        ("qtable_smesh", "QTable-Smesh", "chaser", "Chaser Bot", 1),
        ("qtable_smesh", "QTable-Smesh", "smesh", "Smesh Bot", 1),
        # ML agents 1-stock
        ("ckpt:checkpoints/direct_bc_mlp.pt", "Direct BC (MLP)", "qtable_rr", "QTable-RR", 1),
        ("ckpt:checkpoints/direct_bc_mlp.pt", "Direct BC (MLP)", "qtable_smesh", "QTable-Smesh", 1),
        ("ckpt:checkpoints/jepa_aux_bc_frozen.pt", "JEPA+Aux+BC", "qtable_rr", "QTable-RR", 1),
        ("ckpt:checkpoints/jepa_aux_bc_frozen.pt", "JEPA+Aux+BC", "qtable_smesh", "QTable-Smesh", 1),
        ("ckpt:checkpoints/best_all_opp.pt", "Curriculum+BC_reg", "random", "Random Bot", 1),
        ("ckpt:checkpoints/best_all_opp.pt", "Curriculum+BC_reg", "chaser", "Chaser Bot", 1),
        ("ckpt:checkpoints/best_all_opp.pt", "Curriculum+BC_reg", "smesh", "Smesh Bot", 1),
        ("ckpt:checkpoints/best_all_opp.pt", "Curriculum+BC_reg", "qtable_rr", "QTable-RR", 1),
        ("ckpt:checkpoints/best_all_opp.pt", "Curriculum+BC_reg", "qtable_smesh", "QTable-Smesh", 1),
        # --- 3-stock ---
        ("smesh", "Smesh Bot", "random", "Random Bot", 3),
        ("smesh", "Smesh Bot", "chaser", "Chaser Bot", 3),
        ("smesh", "Smesh Bot", "qtable_rr", "QTable-RR", 3),
        ("smesh", "Smesh Bot", "qtable_smesh", "QTable-Smesh", 3),
        ("qtable_rr", "QTable-RR", "random", "Random Bot", 3),
        ("qtable_rr", "QTable-RR", "chaser", "Chaser Bot", 3),
        ("qtable_rr", "QTable-RR", "smesh", "Smesh Bot", 3),
        ("qtable_smesh", "QTable-Smesh", "random", "Random Bot", 3),
        ("qtable_smesh", "QTable-Smesh", "chaser", "Chaser Bot", 3),
        ("qtable_smesh", "QTable-Smesh", "smesh", "Smesh Bot", 3),
        # ML agents 3-stock
        ("ckpt:checkpoints/direct_bc_mlp.pt", "Direct BC (MLP)", "qtable_rr", "QTable-RR", 3),
        ("ckpt:checkpoints/direct_bc_mlp.pt", "Direct BC (MLP)", "qtable_smesh", "QTable-Smesh", 3),
        ("ckpt:checkpoints/jepa_aux_bc_frozen.pt", "JEPA+Aux+BC", "qtable_rr", "QTable-RR", 3),
        ("ckpt:checkpoints/jepa_aux_bc_frozen.pt", "JEPA+Aux+BC", "qtable_smesh", "QTable-Smesh", 3),
        ("ckpt:checkpoints/best_all_opp.pt", "Curriculum+BC_reg", "random", "Random Bot", 3),
        ("ckpt:checkpoints/best_all_opp.pt", "Curriculum+BC_reg", "chaser", "Chaser Bot", 3),
        ("ckpt:checkpoints/best_all_opp.pt", "Curriculum+BC_reg", "smesh", "Smesh Bot", 3),
        ("ckpt:checkpoints/best_all_opp.pt", "Curriculum+BC_reg", "qtable_rr", "QTable-RR", 3),
        ("ckpt:checkpoints/best_all_opp.pt", "Curriculum+BC_reg", "qtable_smesh", "QTable-Smesh", 3),
    ]

    print(f"\n{'Agent (P0)':<25} {'Opponent (P1)':<15} {'Stk':>3} {'W':>4} {'L':>4} {'D':>4} {'WR%':>6}")
    print("=" * 75)

    for p0_spec, p0_name, p1_spec, p1_name, stocks in matchups:
        if p0_spec.startswith("ckpt:"):
            p0 = UnifiedBrain(p0_spec[5:])
        else:
            p0 = make_builtin(p0_spec)
        p1 = make_builtin(p1_spec)
        w, l, d, wr = evaluate(p0, p1, n=N, stocks=stocks)
        print(f"{p0_name:<25} {p1_name:<15} {stocks:>3} {w:>4} {l:>4} {d:>4} {wr:>5.0f}%")


if __name__ == "__main__":
    main()
