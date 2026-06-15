"""Collect per-match stock data and generate dominance chart for 3-stock matches."""
import sys, os, json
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


def run_match_record(p0, p1, stocks=3):
    """Run a match, return (winner_id, p0_stocks_remaining, p1_stocks_remaining)."""
    c = MatchConfig(stocks=stocks, time_limit=7200)
    m = Match(c); m.reset(n_players=2)
    m.characters[0].set_brain(p0); m.characters[1].set_brain(p1)
    for b in (p0, p1):
        if hasattr(b, "new_episode"): b.new_episode()
        if hasattr(b, "_hidden"): b._hidden = None
    for _ in range(7400):
        m.tick()
        if m.done:
            return m.winner, m.characters[0].stocks, m.characters[1].stocks
    # Timeout
    best = max(m.characters, key=lambda c: (c.stocks, -c.damage_pct))
    return best.id, m.characters[0].stocks, m.characters[1].stocks


def collect(agent, opponent, agent_name, opp_name, n=50, stocks=3):
    """Collect per-match data."""
    results = []
    for i in range(n):
        winner, p0_stocks, p1_stocks = run_match_record(agent, opponent, stocks)
        results.append({
            "match": i,
            "winner": winner,  # 0=agent, 1=opponent, None=draw
            "p0_stocks": p0_stocks,
            "p1_stocks": p1_stocks,
        })
    return results


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=50)
    ap.add_argument("--output", type=str, default="reporte/imgs/stock_data.json")
    args = ap.parse_args()

    # Define agents
    agents_spec = {
        "Smesh Bot": ("builtin", "smesh"),
        "QTable-RR": ("builtin", "qtable_rr"),
        "Direct BC": ("ckpt", "checkpoints/direct_bc_mlp.pt"),
        "JEPA+BC": ("ckpt", "checkpoints/jepa_aux_bc_frozen.pt"),
        "A2C aerial": ("ckpt", "checkpoints/online_a2c_aerial/best.pt"),
        "A2C all5": ("ckpt", "checkpoints/aerial_all5_50/best.pt"),
        "A2C + BC_reg": ("ckpt", "checkpoints/aerial_bc_reg/best.pt"),
        "Curric+BC_reg": ("ckpt", "checkpoints/best_all_opp.pt"),
    }

    opponents_spec = {
        "Random": "random",
        "Chaser": "chaser",
        "Smesh": "smesh",
        "QT-RR": "qtable_rr",
        "QT-Smesh": "qtable_smesh",
    }

    # Build brains
    agent_brains = {}
    for name, (kind, spec) in agents_spec.items():
        if kind == "builtin":
            agent_brains[name] = make_builtin(spec)
        else:
            try:
                agent_brains[name] = A2CBrainEval(spec)
            except Exception as e:
                print(f"SKIP {name}: {e}")

    opp_brains = {name: make_builtin(spec) for name, spec in opponents_spec.items()}

    # Collect
    all_data = {}
    for aname, abrain in agent_brains.items():
        all_data[aname] = {}
        for oname, obrain in opp_brains.items():
            # Skip mirror
            if aname == oname or (aname == "Smesh Bot" and oname == "Smesh"):
                continue
            print(f"  {aname} vs {oname}...", end="", flush=True)
            results = collect(abrain, obrain, aname, oname, n=args.matches, stocks=3)
            wins = sum(1 for r in results if r["winner"] == 0)
            losses = sum(1 for r in results if r["winner"] == 1)
            draws = sum(1 for r in results if r["winner"] not in (0, 1))
            # Stocks remaining when agent wins
            win_stocks = [r["p0_stocks"] for r in results if r["winner"] == 0]
            avg_stocks = np.mean(win_stocks) if win_stocks else 0
            # Stock distribution
            s3 = sum(1 for s in win_stocks if s == 3)
            s2 = sum(1 for s in win_stocks if s == 2)
            s1 = sum(1 for s in win_stocks if s == 1)
            wr = wins / len(results) * 100
            all_data[aname][oname] = {
                "wins": wins, "losses": losses, "draws": draws,
                "win_rate": wr,
                "avg_stocks_remaining": round(avg_stocks, 2),
                "stock_3": s3, "stock_2": s2, "stock_1": s1,
            }
            print(f" W={wins} L={losses} D={draws} WR={wr:.0f}% avg_stk={avg_stocks:.1f} (3s:{s3} 2s:{s2} 1s:{s1})")

    # Save
    with open(args.output, "w") as f:
        json.dump(all_data, f, indent=2)
    print(f"\nSaved to {args.output}")

    # Generate plot
    generate_plot(all_data, args.output.replace(".json", ".png"))


def generate_plot(data, output_path):
    """Generate a stacked bar chart showing win composition by remaining stocks."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    agents = list(data.keys())
    opponents = ["Random", "Chaser", "Smesh", "QT-RR", "QT-Smesh"]

    # Aggregate across opponents per agent
    agg = {}
    for a in agents:
        total_wins = 0
        s3 = s2 = s1 = losses = 0
        for o in opponents:
            if o not in data[a]:
                continue
            d = data[a][o]
            total_wins += d["wins"]
            s3 += d["stock_3"]
            s2 += d["stock_2"]
            s1 += d["stock_1"]
            losses += d["losses"]
        total = total_wins + losses
        agg[a] = {
            "wins_3s": s3,
            "wins_2s": s2,
            "wins_1s": s1,
            "losses": losses,
            "total": total,
            "win_rate": total_wins / total * 100 if total else 0,
            "dominance": s3 / total_wins * 100 if total_wins else 0,
        }

    # Also per-opponent breakdown for key agents
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [1.2, 1]})

    # Left: Overall stacked bar (aggregated across all opponents)
    ax = axes[0]
    names = list(agg.keys())
    y_pos = np.arange(len(names))

    losses_v = [agg[n]["losses"] for n in names]
    w1_v = [agg[n]["wins_1s"] for n in names]
    w2_v = [agg[n]["wins_2s"] for n in names]
    w3_v = [agg[n]["wins_3s"] for n in names]
    totals = [agg[n]["total"] for n in names]

    # Normalize to percentages
    p_loss = [l/t*100 if t else 0 for l, t in zip(losses_v, totals)]
    p_w1 = [w/t*100 if t else 0 for w, t in zip(w1_v, totals)]
    p_w2 = [w/t*100 if t else 0 for w, t in zip(w2_v, totals)]
    p_w3 = [w/t*100 if t else 0 for w, t in zip(w3_v, totals)]

    ax.barh(y_pos, p_loss, color='#e74c3c', label='Loss')
    ax.barh(y_pos, p_w1, left=p_loss, color='#f39c12', label='Win (1 stock left)')
    ax.barh(y_pos, p_w2, left=[a+b for a, b in zip(p_loss, p_w1)], color='#3498db', label='Win (2 stocks left)')
    ax.barh(y_pos, p_w3, left=[a+b+c for a, b, c in zip(p_loss, p_w1, p_w2)], color='#2ecc71', label='Win (3 stocks left)')

    # Add win rate labels
    for i, n in enumerate(names):
        wr = agg[n]["win_rate"]
        dom = agg[n]["dominance"]
        ax.text(102, i, f"{wr:.0f}% (dom {dom:.0f}%)", va="center", fontsize=9)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=10)
    ax.set_xlabel("% of matches")
    ax.set_title("3-Stock Match Composition\n(aggregated across all opponents)", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlim(0, 135)
    ax.invert_yaxis()

    # Right: Per-opponent heatmap for win rate and avg remaining stocks
    ax2 = axes[1]
    agents_order = ["Smesh Bot", "QTable-RR", "Direct BC", "JEPA+BC",
                     "A2C aerial", "A2C all5", "A2C + BC_reg", "Curric+BC_reg"]
    opp_order = ["Random", "Chaser", "Smesh", "QT-RR", "QT-Smesh"]

    # Build win rate matrix
    wr_matrix = np.zeros((len(agents_order), len(opp_order)))
    dom_matrix = np.zeros((len(agents_order), len(opp_order)))

    for i, a in enumerate(agents_order):
        for j, o in enumerate(opp_order):
            if a in data and o in data[a]:
                d = data[a][o]
                wr_matrix[i, j] = d["win_rate"]
                w = d["wins"]
                dom_matrix[i, j] = (d["stock_3"] / w * 100) if w > 0 else 0

    # Plot as scatter: x = win rate, y = dominance %, size = matches
    colors_map = plt.cm.RdYlGn
    for i, a in enumerate(agents_order):
        for j, o in enumerate(opp_order):
            wr = wr_matrix[i, j]
            dom = dom_matrix[i, j]
            if a in data and o in data[a]:
                color = colors_map(wr / 100)
                ax2.scatter(wr, dom, c=[color], s=100, edgecolors='gray', linewidth=0.5, zorder=3)
                # Label
                if wr > 0:
                    ax2.annotate(f"{a[:8]}\nvs {o[:4]}", (wr, dom),
                               fontsize=5.5, ha="center", va="bottom",
                               xytext=(0, 4), textcoords="offset points")

    ax2.set_xlabel("Win Rate %", fontsize=11)
    ax2.set_ylabel("Dominance % (wins with 3 stocks / all wins)", fontsize=10)
    ax2.set_title("Win Rate vs Dominance\n(3-stock matches, per opponent)", fontsize=12, fontweight="bold")
    ax2.set_xlim(-5, 105)
    ax2.set_ylim(-5, 115)
    ax2.axhline(y=50, color='gray', linestyle='--', alpha=0.3, label='50% dominance')
    ax2.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"Plot saved to {output_path}")


if __name__ == "__main__":
    main()
