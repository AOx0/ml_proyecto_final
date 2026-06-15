#!/usr/bin/env python3
"""V2 Data Collection: Generate diverse training data with episode quality filtering.

Collects data from multiple expert sources, scores each episode on quality
metrics, and only keeps episodes above a quality threshold.

Usage:
  PYTHONPATH=vendor/smeshlite:. .venv/bin/python scripts/collect_v2_data.py \
      --total-episodes 500 --quality-threshold 0.45 --output data/v2_mixed.h5
"""
from __future__ import annotations

import argparse
import sys
import os
import time
from collections import defaultdict

import numpy as np
import h5py

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "vendor", "smeshlite"))

from smeshlite.env import SmeshLiteEnv
from smeshlite.core.brain import InputState
from smeshlite.core.brain_registry import discover_brains
from src.wrappers.relative_obs import ContinuousOffstageWrapper


# ---------------------------------------------------------------------------
# Episode quality scoring
# ---------------------------------------------------------------------------

def score_episode(obs: np.ndarray, acts: np.ndarray, window: int = 32) -> dict:
    """Score an episode on quality metrics. Returns 0-1 composite + components."""
    p0 = acts[:, :4] if acts.shape[1] >= 4 else acts
    ep_len = len(obs)

    atk_rate = p0[:, 3].mean()
    atk_score = min(1.0, atk_rate / 0.25)

    charging = (obs[:, 6] == 6).mean()
    self_hitstun = (obs[:, 6] == 7).mean()
    opp_hitstun = (obs[:, 18] == 7).mean()
    combat = charging + self_hitstun + opp_hitstun
    combat_score = min(1.0, combat / 0.10)

    entropies = []
    for start in range(0, len(p0) - window + 1, window):
        seg = p0[start:start + window]
        _, counts = np.unique(seg, axis=0, return_counts=True)
        probs = counts / counts.sum()
        entropy = -np.sum(probs * np.log2(probs + 1e-10))
        entropies.append(entropy)
    avg_entropy = np.mean(entropies) if entropies else 0
    entropy_score = min(1.0, avg_entropy / 3.0)

    max_run = 1
    current_run = 1
    for i in range(1, len(p0)):
        if (p0[i] == p0[i - 1]).all():
            current_run += 1
            max_run = max(max_run, current_run)
        else:
            current_run = 1
    stall_score = 1.0 - min(1.0, max_run / max(1, ep_len * 0.5))

    opp_stocks_end = obs[-1, 17]
    opp_stocks_start = obs[0, 17]
    outcome_score = 1.0 if opp_stocks_end < opp_stocks_start else 0.3

    composite = (
        atk_score * 0.25 + combat_score * 0.25 +
        entropy_score * 0.20 + stall_score * 0.15 + outcome_score * 0.15
    )

    return {
        "composite": composite,
        "atk_rate": atk_rate,
        "combat_density": combat,
        "avg_entropy": avg_entropy,
        "max_run": max_run,
        "outcome": outcome_score,
    }


# ---------------------------------------------------------------------------
# Episode collection (low-level)
# ---------------------------------------------------------------------------

def run_episode_raw(
    p0_brain, opp_brain_cls, stocks: int = 3,
    scenario: str | None = None,
    continuous_offstage: bool = False,
    max_frames: int = 3600,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict] | None:
    """Run one episode and return (obs, actions, rewards, dones, info) or None if too short."""
    env = SmeshLiteEnv(obs_mode="full", action_mode="single", stocks=stocks)
    if continuous_offstage:
        env = ContinuousOffstageWrapper(env, reposition_interval=300)

    reset_kwargs = {}
    if scenario:
        reset_kwargs["options"] = {"scenario": scenario}

    obs, info = env.reset(**reset_kwargs)
    
    # Set brains
    env.unwrapped.match.characters[0].set_brain(p0_brain)
    if opp_brain_cls is not None:
        env.unwrapped.match.characters[1].set_brain(opp_brain_cls())

    obs_list = []
    acts_list = []
    rewards_list = []
    dones_list = []

    for step in range(max_frames):
        # Record current state
        obs_list.append(obs.copy())

        # Get P0 action from brain
        char0 = env.unwrapped.match.characters[0]
        opponents = [c for c in env.unwrapped.match.characters if c.id != 0]
        ctx = char0._build_context(opponents, env.unwrapped.match.stage)
        out = InputState()
        p0_brain.think(ctx, out)
        action = np.array([int(out.left), int(out.right), int(out.up), int(out.attack)], dtype=np.int8)

        # Record applied actions (P0 + P1)
        applied = np.zeros(8, dtype=np.float32)
        applied[0] = float(out.left); applied[1] = float(out.right)
        applied[2] = float(out.up); applied[3] = float(out.attack)
        p1 = env.unwrapped.match.characters[1]._input
        applied[4] = float(p1.left); applied[5] = float(p1.right)
        applied[6] = float(p1.up); applied[7] = float(p1.attack)
        acts_list.append(applied)

        obs, reward, terminated, truncated, info = env.step(action)
        rewards_list.append(reward)
        dones_list.append(terminated or truncated)

        if terminated or truncated:
            break

    env.close()

    if len(obs_list) < 32:
        return None

    return (
        np.array(obs_list, dtype=np.float32),
        np.array(acts_list, dtype=np.float32),
        np.array(rewards_list, dtype=np.float32),
        np.array(dones_list, dtype=np.bool_),
        info,
    )


# ---------------------------------------------------------------------------
# Source collection
# ---------------------------------------------------------------------------

def collect_source(
    source_name: str,
    p0_brain_cls,
    opp_brain_name: str,
    n_episodes: int,
    stocks: int = 3,
    scenario: str | None = None,
    continuous_offstage: bool = False,
    quality_threshold: float = 0.0,
    max_frames: int = 3600,
) -> list[dict]:
    """Collect episodes from one data source, filtering by quality."""
    print(f"\n--- Collecting: {source_name} ({n_episodes} episodes) ---")
    
    brains = discover_brains()
    opp_cls = brains[opp_brain_name].cls if opp_brain_name in brains else None
    
    collected = []
    attempted = 0
    filtered = 0
    
    while len(collected) < n_episodes and attempted < n_episodes * 10:
        attempted += 1
        
        # Fresh brain per episode
        p0 = p0_brain_cls()
        
        result = run_episode_raw(
            p0_brain=p0, opp_brain_cls=opp_cls,
            stocks=stocks, scenario=scenario,
            continuous_offstage=continuous_offstage,
            max_frames=max_frames,
        )
        
        if result is None:
            continue
        
        obs_arr, acts_arr, rewards_arr, dones_arr, info = result
        
        score = score_episode(obs_arr, acts_arr)
        
        if score["composite"] >= quality_threshold:
            collected.append({
                "obs": obs_arr,
                "actions": acts_arr,
                "rewards": rewards_arr,
                "dones": dones_arr,
                "quality": score,
                "info": info,
                "source": source_name,
            })
        else:
            filtered += 1
        
        if attempted % 10 == 0:
            print(f"  Attempted {attempted}, collected {len(collected)}/{n_episodes}, "
                  f"filtered {filtered}, latest quality={score['composite']:.3f}")
    
    if collected:
        qualities = [c["quality"]["composite"] for c in collected]
        print(f"  Collected {len(collected)}/{n_episodes} episodes "
              f"(filtered {filtered}), avg quality={np.mean(qualities):.3f}")
    else:
        print(f"  FAILED: 0 episodes collected after {attempted} attempts")
    
    return collected


# ---------------------------------------------------------------------------
# HDF5 writing
# ---------------------------------------------------------------------------

def write_v2_hdf5(episodes: list[dict], output_path: str):
    """Write collected episodes into a single HDF5 file with quality metadata."""
    total_frames = sum(len(ep["obs"]) for ep in episodes)
    obs_dim = episodes[0]["obs"].shape[1]
    
    print(f"\n--- Writing {len(episodes)} episodes ({total_frames} frames) to {output_path} ---")
    
    all_obs = np.concatenate([ep["obs"] for ep in episodes], axis=0)
    obs_mean = all_obs.mean(axis=0)
    obs_std = all_obs.std(axis=0) + 1e-8
    
    with h5py.File(output_path, "w") as f:
        obs_dset = f.create_dataset("obs", shape=(total_frames, obs_dim), dtype=np.float32)
        next_obs_dset = f.create_dataset("next_obs", shape=(total_frames, obs_dim), dtype=np.float32)
        acts_dset = f.create_dataset("actions", shape=(total_frames, 8), dtype=np.float32)
        rewards_dset = f.create_dataset("rewards", shape=(total_frames,), dtype=np.float32)
        terminated_dset = f.create_dataset("terminated", shape=(total_frames,), dtype=np.bool_)
        
        ep_lengths = []
        ep_qualities = []
        ep_sources = []
        
        offset = 0
        for ep in episodes:
            n = len(ep["obs"])
            obs_dset[offset:offset + n] = ep["obs"]
            if n > 1:
                next_obs_dset[offset:offset + n - 1] = ep["obs"][1:]
                next_obs_dset[offset + n - 1] = ep["obs"][-1]
            else:
                next_obs_dset[offset:offset + n] = ep["obs"]
            
            acts_dset[offset:offset + n] = ep["actions"]
            rewards_dset[offset:offset + n] = ep["rewards"]
            terminated_dset[offset:offset + n] = ep["dones"]
            
            ep_lengths.append(n)
            ep_qualities.append(ep["quality"]["composite"])
            ep_sources.append(ep["source"])
            offset += n
        
        f.create_dataset("episode_lengths", data=np.array(ep_lengths, dtype=np.int64))
        f.create_dataset("episode_qualities", data=np.array(ep_qualities, dtype=np.float32))
        
        dt = h5py.special_dtype(vlen=str)
        sources_dset = f.create_dataset("episode_sources", (len(ep_sources),), dtype=dt)
        for i, s in enumerate(ep_sources):
            sources_dset[i] = s
        
        meta = f.create_group("meta")
        meta.create_dataset("obs_mean", data=obs_mean)
        meta.create_dataset("obs_std", data=obs_std)
        
        source_stats = defaultdict(lambda: {"frames": 0, "episodes": 0, "quality": []})
        for ep in episodes:
            src = ep["source"]
            source_stats[src]["frames"] += len(ep["obs"])
            source_stats[src]["episodes"] += 1
            source_stats[src]["quality"].append(ep["quality"]["composite"])
        
        print(f"  Source breakdown:")
        for src, stats in sorted(source_stats.items()):
            avg_q = np.mean(stats["quality"]) if stats["quality"] else 0
            print(f"    {src}: {stats['episodes']} eps, {stats['frames']} frames, quality={avg_q:.3f}")
        
        print(f"  Total: {total_frames} frames, {len(episodes)} episodes")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="V2 data collection with quality filtering")
    parser.add_argument("--output", "-o", default="data/v2_mixed.h5")
    parser.add_argument("--quality-threshold", type=float, default=0.65,
                        help="Minimum episode quality (0-1). Higher = pickier, need more attempts.")
    parser.add_argument("--stocks", type=int, default=3)
    parser.add_argument("--max-frames", type=int, default=3600,
                        help="Max frames per episode")
    
    parser.add_argument("--smesh-episodes", type=int, default=80,
                        help="Target kept episodes from SmeshBot vs SmeshBot")
    parser.add_argument("--edgeguard-episodes", type=int, default=60,
                        help="Target kept episodes from EdgeGuardBot (scenario start)")
    parser.add_argument("--edgeguard-offstage-episodes", type=int, default=40,
                        help="Target kept episodes from EdgeGuardBot + continuous offstage")
    parser.add_argument("--v1agent-episodes", type=int, default=50,
                        help="Target kept episodes from V1 best agent")
    parser.add_argument("--qtable-episodes", type=int, default=40,
                        help="Target kept episodes from QTableBot")
    
    args = parser.parse_args()
    
    brains = discover_brains()
    all_episodes = []
    t0 = time.time()
    
    # Source 1: SmeshBot vs SmeshBot
    if args.smesh_episodes > 0 and "Smesh Bot" in brains:
        eps = collect_source(
            source_name="smeshbot_vs_smeshbot",
            p0_brain_cls=brains["Smesh Bot"].cls,
            opp_brain_name="Smesh Bot",
            n_episodes=args.smesh_episodes,
            stocks=args.stocks,
            quality_threshold=args.quality_threshold,
            max_frames=args.max_frames,
        )
        all_episodes.extend(eps)
    
    # Source 2: EdgeGuardBot vs SmeshBot (scenario)
    if args.edgeguard_episodes > 0 and "Edge Guard" in brains:
        eps = collect_source(
            source_name="edgeguard_scenario",
            p0_brain_cls=brains["Edge Guard"].cls,
            opp_brain_name="Smesh Bot",
            n_episodes=args.edgeguard_episodes,
            stocks=args.stocks,
            scenario="edge_guard_pressure",
            quality_threshold=args.quality_threshold,
            max_frames=args.max_frames,
        )
        all_episodes.extend(eps)
    
    # Source 3: EdgeGuardBot + continuous offstage
    if args.edgeguard_offstage_episodes > 0 and "Edge Guard" in brains:
        eps = collect_source(
            source_name="edgeguard_offstage",
            p0_brain_cls=brains["Edge Guard"].cls,
            opp_brain_name="Smesh Bot",
            n_episodes=args.edgeguard_offstage_episodes,
            stocks=args.stocks,
            continuous_offstage=True,
            quality_threshold=args.quality_threshold,
            max_frames=args.max_frames,
        )
        all_episodes.extend(eps)
    
    # Source 4: V1 Best Agent vs SmeshBot
    if args.v1agent_episodes > 0:
        try:
            from src.play import make_a2c_brain
            v1_brain = make_a2c_brain("checkpoints/best_all_opp.pt")
            # make_a2c_brain returns a brain instance, not a class
            # We need a factory function
            def v1_factory():
                return make_a2c_brain("checkpoints/best_all_opp.pt")
            
            eps = collect_source(
                source_name="v1_best_vs_smeshbot",
                p0_brain_cls=v1_factory,
                opp_brain_name="Smesh Bot",
                n_episodes=args.v1agent_episodes,
                stocks=args.stocks,
                quality_threshold=args.quality_threshold,
                max_frames=args.max_frames,
            )
            all_episodes.extend(eps)
        except Exception as e:
            print(f"  Skipping V1 agent: {e}")
    
    # Source 5: QTableBot trace
    if args.qtable_episodes > 0 and "Q-Table Bot" in brains:
        qtable_cls = brains["Q-Table Bot"].cls
        eps = collect_source(
            source_name="qtablebot_vs_smeshbot",
            p0_brain_cls=qtable_cls,
            opp_brain_name="Smesh Bot",
            n_episodes=args.qtable_episodes,
            stocks=args.stocks,
            quality_threshold=args.quality_threshold,
            max_frames=args.max_frames,
        )
        all_episodes.extend(eps)
    
    # Write
    if all_episodes:
        write_v2_hdf5(all_episodes, args.output)
        
        qualities = [ep["quality"]["composite"] for ep in all_episodes]
        elapsed = time.time() - t0
        print(f"\n=== Summary ===")
        print(f"  Episodes: {len(qualities)}")
        print(f"  Quality: mean={np.mean(qualities):.3f}, "
              f"P10={np.percentile(qualities,10):.3f}, P50={np.percentile(qualities,50):.3f}")
        print(f"  Total time: {elapsed:.0f}s")
        print(f"  Output: {args.output}")
    else:
        print("No episodes collected!")


if __name__ == "__main__":
    main()
