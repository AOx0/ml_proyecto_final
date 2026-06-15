"""Targeted evaluation of A2C warm-start checkpoints."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "vendor", "smeshlite"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np, torch
from smeshlite.core.match import Match, MatchConfig
from smeshlite.core.brain import CharacterBrain, BrainContext, InputState, brain_context_to_full_obs

class A2CBrainEval(CharacterBrain):
    BRAIN_NAME = "A2C"
    def __init__(self, ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        om = ckpt.get("obs_mean", ckpt.get("obs_mean"))
        os_ = ckpt.get("obs_std", ckpt.get("obs_std"))
        self._obs_mean = torch.from_numpy(om).float() if isinstance(om, np.ndarray) else om.float()
        self._obs_std = torch.from_numpy(os_).float() if isinstance(os_, np.ndarray) else os_.float()
        self._hidden = None

        from src.models.jepa import SmeshEncoder
        from src.training.train_policy import PolicyHead
        enc_state = {k.replace("encoder.", ""): v for k, v in ckpt["model_state_dict"].items() if k.startswith("encoder.")}
        w = enc_state.get("net.0.weight")
        hd = w.shape[0] if w is not None else 128
        self._encoder = SmeshEncoder(53, 64, hd, mode="mlp")
        if enc_state: self._encoder.load_state_dict(enc_state)
        self._encoder.eval()
        pol_state = {k.replace("policy_head.", ""): v for k, v in ckpt["model_state_dict"].items() if k.startswith("policy_head.")}
        self._policy = PolicyHead(64)
        if pol_state: self._policy.load_state_dict(pol_state)
        self._policy.eval()

    def think(self, ctx, out):
        out.clear()
        obs = np.array(brain_context_to_full_obs(ctx), dtype=np.float32)
        t = (torch.from_numpy(obs).unsqueeze(0) - self._obs_mean) / (self._obs_std + 1e-8)
        with torch.no_grad():
            z, self._hidden = self._encoder(t, self._hidden)
            logits = self._policy(z).squeeze(0)
        out.left = bool(logits[0] > 0)
        out.right = bool(logits[1] > 0)
        out.up = bool(logits[2] > 0)
        out.attack = bool(logits[3] > 0)

def make_builtin(spec):
    if spec == "smesh":
        from agents.smesh_bot import SmeshBot; return SmeshBot()
    elif spec == "qtable_rr":
        from agents.qtable_bot import QTableBot; return QTableBot(q_table_path="vendor/smeshlite/agents/checkpoints/qtable_bot_roundrobin.json", epsilon=0.0, alpha=0.0)
    elif spec == "qtable_smesh":
        from agents.qtable_bot import QTableBot; return QTableBot(q_table_path="vendor/smeshlite/agents/checkpoints/qtable_bot.json", epsilon=0.0, alpha=0.0)
    elif spec == "random":
        from agents.random_bot import RandomBot; return RandomBot()
    elif spec == "chaser":
        from agents.chaser_bot import ChaserBot; return ChaserBot()

def run_match(p0, p1, stocks=3):
    c = MatchConfig(stocks=stocks, time_limit=7200)
    m = Match(c); m.reset(n_players=2)
    m.characters[0].set_brain(p0); m.characters[1].set_brain(p1)
    for b in (p0, p1):
        if hasattr(b, "new_episode"): b.new_episode()
        if hasattr(b, "_hidden"): b._hidden = None
    for _ in range(7400):
        m.tick()
        if m.done: return m.winner
    return -1

def eval_n(p0, p1, n=30, stocks=3):
    w=l=d=0
    for _ in range(n):
        r = run_match(p0, p1, stocks)
        if r==0: w+=1
        elif r==1: l+=1
        else: d+=1
    t=w+l+d
    return w, t, w/t*100 if t else 0

# Key warm-start checkpoints to evaluate
agents = {
    "A2C (Smesh-only 30iter)": "checkpoints/online_a2c_smesh/best.pt",
    "A2C (aerial warm-start)": "checkpoints/online_a2c_aerial/best.pt",
    "A2C (aerial+qsmesh)": "checkpoints/online_a2c_aerial_qsmesh/best.pt",
    "A2C (all5, 50-match)": "checkpoints/aerial_all5_50/best.pt",
    "A2C (all5, iter-best)": "checkpoints/aerial_all5_iter/best.pt",
    "A2C (bc_reg, Smesh+QTable-Smesh)": "checkpoints/aerial_bc_reg/best.pt",
}

opponents = {
    "Random": "random", "Chaser": "chaser", "Smesh": "smesh",
    "QTable-RR": "qtable_rr", "QTable-Smesh": "qtable_smesh",
}

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--matches", type=int, default=30)
ap.add_argument("--stocks", type=int, default=3)
ap.add_argument("--1stock", action="store_true")
args = ap.parse_args()
stocks = 1 if args.__dict__.get("1stock", False) else args.stocks
N = args.matches

print(f"\n{'Agent':<35} {'Opp':<12} {'Stk':>3} {'W/T':>6} {'WR%':>6}")
print("=" * 70)

for aname, apath in agents.items():
    try:
        brain = A2CBrainEval(apath)
    except Exception as e:
        print(f"{aname:<35} ERROR: {e}")
        continue
    for oname, ospec in opponents.items():
        opp = make_builtin(ospec)
        w, t, wr = eval_n(brain, opp, n=N, stocks=stocks)
        print(f"{aname:<35} {oname:<12} {stocks:>3} {w:>4}/{t:<4} {wr:>5.0f}%")
