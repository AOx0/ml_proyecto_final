"""
Batch collection using raw Match engine (no Gymnasium wrapper).

Bypasses the Gymnasium env overhead for maximum throughput in offline
data generation. Uses Match.tick() directly with manual observation
construction and reward computation.

Performance comparison (benchmarked 2026-06-14):
  - Gym-based collection:  ~12K steps/sec (full pipeline)
  - Batch collection:     ~50-77K steps/sec (this module)
  - Raw Match.tick():      ~200K steps/sec (pure simulation)

Supports multiprocessing via --workers N for further parallelism.

Usage:
    # Single-threaded, 100K steps
    python -m src.training.batch_collect --steps 100000 --output data/batch_test.h5

    # Multi-process, 500K steps, 4 workers
    python -m src.training.batch_collect --steps 500000 --workers 4 --output data/batch_parallel.h5

    # With expert brain for BC data
    python -m src.training.batch_collect --steps 200000 --expert "Smesh Bot" --output data/expert_batch.h5

    # With random start states
    python -m src.training.batch_collect --steps 200000 --random-start --output data/random_start.h5
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np

from smeshlite.core.match import Match, MatchConfig
from smeshlite.core.brain import (
    CharacterBrain, ExternalBrain, InputState,
    brain_context_to_full_obs, full_obs_size,
)
from smeshlite.core.brain_registry import discover_brains
from smeshlite.data.stage_data import DEFAULT_STAGE


def _compute_dense_reward(
    prev_chars: list[dict],
    cur_chars: list[dict],
    dmg_dealt_scale: float = 0.1,
    dmg_received_scale: float = -0.05,
    ko_reward: float = 1.0,
    death_penalty: float = -1.0,
) -> float:
    """Compute dense reward from P0's perspective using char state dicts."""
    r = 0.0
    for j in range(1, len(cur_chars)):
        dmg_dealt = max(0, cur_chars[j]["damage_pct"] - prev_chars[j]["damage_pct"])
        r += dmg_dealt_scale * dmg_dealt
        if cur_chars[j]["stocks"] < prev_chars[j]["stocks"]:
            r += ko_reward

    dmg_received = max(0, cur_chars[0]["damage_pct"] - prev_chars[0]["damage_pct"])
    r += dmg_received_scale * dmg_received
    if cur_chars[0]["stocks"] < prev_chars[0]["stocks"]:
        r += death_penalty

    return r


def _randomize_start_state(match: Match, config: dict | None = None) -> None:
    """Randomize match starting positions for training diversity.

    Args:
        match: The Match instance (must have characters already reset)
        config: Optional dict with randomization parameters:
            x_range: max abs(x) for position (default: 300)
            max_damage: max damage_pct (default: 150)
            airborne_prob: probability of airborne start (default: 0.3)
    """
    if config is None:
        config = {}

    x_range = config.get("x_range", 300.0)
    max_damage = config.get("max_damage", 150.0)
    airborne_prob = config.get("airborne_prob", 0.3)

    state = match.get_state()

    for char_state in state["characters"]:
        # Randomize position on main platform
        char_state["x"] = random.uniform(-x_range, x_range)

        # Airborne or grounded
        if random.random() < airborne_prob:
            char_state["y"] = random.uniform(30.0, 180.0)
            char_state["in_air"] = True
            char_state["action"] = 3  # AERIAL
            char_state["action_frame"] = 0
        else:
            char_state["y"] = 68.1  # on main platform
            char_state["in_air"] = False
            char_state["action"] = 0  # NONE

        # Randomize damage (beta distribution biased toward low)
        char_state["damage_pct"] = float(
            np.random.beta(2.0, 5.0) * max_damage
        )

        # Face opponent
        if len(state["characters"]) > 1:
            opp_idx = 1 - char_state["player_id"]
            if opp_idx < len(state["characters"]):
                opp_x = state["characters"][opp_idx]["x"]
                char_state["facing"] = 1.0 if opp_x > char_state["x"] else -1.0

    state["frame"] = 1
    state["done"] = False
    state["winner"] = None
    match.set_state(state)


# ctx:annotate batch_collect_episode
def batch_collect_episode(
    match: Match,
    opponent_brain: CharacterBrain | None = None,
    expert_brain: CharacterBrain | None = None,
    max_steps: int = 7200,
    obs_mode: str = "full",
    max_sensors: int = 8,
    reward_cfg: dict | None = None,
    random_start: bool = False,
    random_start_cfg: dict | None = None,
) -> dict:
    """Collect one episode using raw Match engine.

    Returns dict with arrays: obs, next_obs, actions, rewards, terminated, episode_length.
    """
    match.reset(n_players=2)

    # Assign brains
    p0_brain = ExternalBrain()  # env-controlled
    p1_brain = ExternalBrain()  # env-controlled (or opponent)

    match.characters[0].set_brain(p0_brain)
    if opponent_brain is not None:
        match.characters[1].set_brain(opponent_brain)
    else:
        match.characters[1].set_brain(p1_brain)

    # Randomize start if requested
    if random_start:
        _randomize_start_state(match, random_start_cfg)

    # Settle one tick
    match.tick()

    obs_size = full_obs_size(2, max_sensors) if obs_mode == "full" else 22

    episode_data = {
        "obs": [],
        "next_obs": [],
        "actions": [],
        "rewards": [],
        "terminated": [],
    }

    step = 0
    prev_chars = None

    while step < max_steps and not match.done:
        # Get current character states for reward computation
        cur_chars = [c.get_state() for c in match.characters]

        # Build observation
        if obs_mode == "full":
            char = match.characters[0]
            opponents = [c for c in match.characters if c.id != 0]
            ctx = char._build_context(opponents, match.stage)
            obs = np.array(brain_context_to_full_obs(ctx, max_sensors), dtype=np.float32)
        else:
            obs = np.array(match.get_obs(perspective=0), dtype=np.float32)

        # Compute reward
        reward = 0.0
        if prev_chars is not None and reward_cfg is not None:
            reward = _compute_dense_reward(prev_chars, cur_chars, **reward_cfg)
        elif prev_chars is not None:
            reward = _compute_dense_reward(prev_chars, cur_chars)

        # Select actions
        if expert_brain is not None:
            # Expert drives P0
            ctx = match.characters[0]._build_context(
                [c for c in match.characters if c.id != 0],
                match.stage
            )
            out = InputState()
            expert_brain.think(ctx, out)
            p0_action = np.array([int(out.left), int(out.right), int(out.up), int(out.attack)], dtype=np.int8)
        else:
            # Random for P0
            p0_action = np.random.randint(0, 2, size=4).astype(np.int8)

        # P1 action: random if no opponent brain, otherwise brain decides
        if opponent_brain is None:
            p1_action = np.random.randint(0, 2, size=4).astype(np.int8)
            p1_brain.pending = InputState(
                left=bool(p1_action[0]), right=bool(p1_action[1]),
                up=bool(p1_action[2]), attack=bool(p1_action[3]),
            )

        p0_brain.pending = InputState(
            left=bool(p0_action[0]), right=bool(p0_action[1]),
            up=bool(p0_action[2]), attack=bool(p0_action[3]),
        )

        # Step
        match.tick()

        # Build next observation
        if obs_mode == "full":
            char = match.characters[0]
            opponents = [c for c in match.characters if c.id != 0]
            ctx = char._build_context(opponents, match.stage)
            next_obs = np.array(brain_context_to_full_obs(ctx, max_sensors), dtype=np.float32)
        else:
            next_obs = np.array(match.get_obs(perspective=0), dtype=np.float32)

        # Record transition
        if prev_chars is not None:
            episode_data["obs"].append(obs)
            episode_data["next_obs"].append(next_obs)
            episode_data["actions"].append(p0_action)
            episode_data["rewards"].append(reward)
            episode_data["terminated"].append(match.done)

        prev_chars = cur_chars
        step += 1

    # Convert to arrays
    for key in episode_data:
        if episode_data[key]:
            episode_data[key] = np.array(episode_data[key])
        else:
            episode_data[key] = np.array([])

    episode_data["episode_length"] = step

    return episode_data


# ctx:annotate batch_collect
def batch_collect(
    output: str | Path = "data/batch_trajectories.h5",
    steps: int = 100_000,
    opponent: str | None = "Random Bot",
    expert: str | None = None,
    obs_mode: str = "full",
    max_sensors: int = 8,
    random_start: bool = False,
    random_start_cfg: dict | None = None,
    workers: int = 1,
    reward_cfg: dict | None = None,
    buffer_size: int = 50_000,
) -> Path:
    """Run batch collection and write to HDF5.

    Uses raw Match engine for maximum throughput.
    Falls back to sequential mode if workers=1.
    """
    import random as _random

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    # Resolve brains
    brains = discover_brains()
    opp_brain = None
    if opponent and opponent != "None":
        if opponent in brains:
            opp_brain = brains[opponent].cls()
        else:
            print(f"Warning: unknown opponent brain '{opponent}', using random")

    expert_brain = None
    if expert and expert != "None":
        if expert in brains:
            expert_brain = brains[expert].cls()
        else:
            raise ValueError(f"Unknown expert brain: {expert!r}")

    match = Match(MatchConfig())

    print(f"Batch collecting {steps:,} steps -> {output}")
    print(f"  opponent={opponent!r}, expert={expert!r}, obs_mode={obs_mode!r}")
    print(f"  random_start={random_start}, workers={workers}")

    if workers > 1:
        return _batch_collect_parallel(
            output=output,
            steps=steps,
            opp_brain=opp_brain,
            opponent_name=opponent,
            expert_brain=expert_brain,
            expert_name=expert,
            obs_mode=obs_mode,
            max_sensors=max_sensors,
            random_start=random_start,
            random_start_cfg=random_start_cfg,
            workers=workers,
            reward_cfg=reward_cfg,
            buffer_size=buffer_size,
        )

    # Sequential collection
    t_start = time.time()
    all_obs = []
    all_next_obs = []
    all_actions = []
    all_rewards = []
    all_terminated = []
    episode_lengths = []
    total_steps = 0
    episode_count = 0

    # Welford stats
    obs_count = 0
    obs_mean = None
    obs_m2 = None

    while total_steps < steps:
        ep_data = batch_collect_episode(
            match=match,
            opponent_brain=opp_brain,
            expert_brain=expert_brain,
            obs_mode=obs_mode,
            max_sensors=max_sensors,
            reward_cfg=reward_cfg,
            random_start=random_start,
            random_start_cfg=random_start_cfg,
        )

        ep_len = ep_data["episode_length"]
        episode_lengths.append(ep_len)
        total_steps += ep_len
        episode_count += 1

        if len(ep_data["obs"]) > 0:
            all_obs.append(ep_data["obs"])
            all_next_obs.append(ep_data["next_obs"])
            all_actions.append(ep_data["actions"])
            all_rewards.append(ep_data["rewards"])
            all_terminated.append(ep_data["terminated"])

            # Update Welford stats
            for obs in ep_data["obs"]:
                obs_f = obs.astype(np.float64)
                obs_count += 1
                if obs_mean is None:
                    obs_mean = obs_f.copy()
                    obs_m2 = np.zeros_like(obs_f)
                else:
                    delta = obs_f - obs_mean
                    obs_mean += delta / obs_count
                    delta2 = obs_f - obs_mean
                    obs_m2 += delta * delta2

        if episode_count % 10 == 0:
            elapsed = time.time() - t_start
            sps = total_steps / elapsed if elapsed > 0 else 0
            print(
                f"  step {total_steps:>9,}/{steps:,}  "
                f"episodes={episode_count}  "
                f"sps={sps:.0f}  "
                f"elapsed={elapsed:.1f}s"
            )

    # Write to HDF5
    import h5py

    all_obs = np.concatenate(all_obs, axis=0) if all_obs else np.array([])
    all_next_obs = np.concatenate(all_next_obs, axis=0) if all_next_obs else np.array([])
    all_actions = np.concatenate(all_actions, axis=0) if all_actions else np.array([])
    all_rewards = np.concatenate(all_rewards, axis=0) if all_rewards else np.array([])
    all_terminated = np.concatenate(all_terminated, axis=0) if all_terminated else np.array([])
    episode_lengths = np.array(episode_lengths, dtype=np.int64)

    with h5py.File(output, "w") as f:
        meta = f.create_group("meta")
        meta.create_dataset("env_id", data="SmeshLite-batch")
        meta.create_dataset("obs_mode", data=obs_mode)
        meta.create_dataset("action_mode", data="single")
        meta.create_dataset("n_players", data=2)
        meta.create_dataset("created", data=time.strftime("%Y-%m-%dT%H:%M:%S"))
        meta.create_dataset("random_start", data=random_start)

        if obs_mean is not None:
            meta.create_dataset("obs_mean", data=obs_mean.astype(np.float32))
            meta.create_dataset("obs_std", data=(np.sqrt(obs_m2 / max(obs_count, 2)) + 1e-8).astype(np.float32))
            meta.create_dataset("obs_count", data=obs_count)

        f.create_dataset("obs", data=all_obs, compression="gzip", chunks=True)
        f.create_dataset("next_obs", data=all_next_obs, compression="gzip", chunks=True)
        f.create_dataset("actions", data=all_actions, compression="gzip", chunks=True)
        f.create_dataset("rewards", data=all_rewards, compression="gzip", chunks=True)
        f.create_dataset("terminated", data=all_terminated, compression="gzip", chunks=True)
        f.create_dataset("episode_lengths", data=episode_lengths, chunks=True)

    elapsed = time.time() - t_start
    print(f"\nDone! {total_steps:,} steps, {episode_count} episodes in {elapsed:.1f}s")
    print(f"Output: {output}")

    return output


def _worker_fn(args):
    """Collect episodes in a subprocess. Must be top-level for pickling."""
    worker_id, n_steps, opp_name, exp_name, obs_m, max_s, rs, rs_cfg, rcfg = args
    try:
        from smeshlite.core.brain_registry import discover_brains
        brains = discover_brains()
        opp = brains[opp_name].cls() if opp_name and opp_name in brains else None
        exp = brains[exp_name].cls() if exp_name and exp_name in brains else None

        match = Match(MatchConfig())
        all_obs = []
        all_next_obs = []
        all_actions = []
        all_rewards = []
        all_terminated = []
        ep_lengths = []

        obs_count = 0
        obs_mean = None
        obs_m2 = None
        total = 0
        ep_count = 0

        while total < n_steps:
            ep = batch_collect_episode(
                match=match,
                opponent_brain=opp,
                expert_brain=exp,
                obs_mode=obs_m,
                max_sensors=max_s,
                reward_cfg=rcfg,
                random_start=rs,
                random_start_cfg=rs_cfg,
            )
            ep_len = ep["episode_length"]
            ep_lengths.append(ep_len)
            total += ep_len
            ep_count += 1

            if len(ep["obs"]) > 0:
                all_obs.append(ep["obs"])
                all_next_obs.append(ep["next_obs"])
                all_actions.append(ep["actions"])
                all_rewards.append(ep["rewards"])
                all_terminated.append(ep["terminated"])

                for obs in ep["obs"]:
                    obs_f = obs.astype(np.float64)
                    obs_count += 1
                    if obs_mean is None:
                        obs_mean = obs_f.copy()
                        obs_m2 = np.zeros_like(obs_f)
                    else:
                        delta = obs_f - obs_mean
                        obs_mean += delta / obs_count
                        delta2 = obs_f - obs_mean
                        obs_m2 += delta * delta2

        return {
            "obs": np.concatenate(all_obs) if all_obs else np.array([]),
            "next_obs": np.concatenate(all_next_obs) if all_next_obs else np.array([]),
            "actions": np.concatenate(all_actions) if all_actions else np.array([]),
            "rewards": np.concatenate(all_rewards) if all_rewards else np.array([]),
            "terminated": np.concatenate(all_terminated) if all_terminated else np.array([]),
            "episode_lengths": np.array(ep_lengths, dtype=np.int64),
            "obs_mean": obs_mean,
            "obs_m2": obs_m2,
            "obs_count": obs_count,
            "total_steps": total,
            "ep_count": ep_count,
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        return None


def _batch_collect_parallel(
    output: Path,
    steps: int,
    opp_brain: CharacterBrain | None,
    opponent_name: str | None,
    expert_brain: CharacterBrain | None,
    expert_name: str | None,
    obs_mode: str,
    max_sensors: int,
    random_start: bool,
    random_start_cfg: dict | None,
    workers: int,
    reward_cfg: dict | None,
    buffer_size: int,
) -> Path:
    """Parallel batch collection using multiprocessing.Pool."""
    import multiprocessing as mp
    import h5py

    steps_per_worker = steps // workers
    remaining = steps % workers

    t_start = time.time()

    work = []
    for i in range(workers):
        n = steps_per_worker + (remaining if i < remaining else 0)
        work.append((i, n, opponent_name, expert_name, obs_mode, max_sensors,
                     random_start, random_start_cfg, reward_cfg))

    with mp.Pool(workers) as pool:
        results = pool.map(_worker_fn, work)

    # Merge results
    all_obs = []
    all_next_obs = []
    all_actions = []
    all_rewards = []
    all_terminated = []
    all_ep_lengths = []
    total_steps = 0
    episode_count = 0

    # Merge Welford stats (parallel merge)
    total_count = 0
    merged_mean = None
    merged_m2 = None

    for r in results:
        if r is None:
            continue
        if len(r["obs"]) > 0:
            all_obs.append(r["obs"])
            all_next_obs.append(r["next_obs"])
            all_actions.append(r["actions"])
            all_rewards.append(r["rewards"])
            all_terminated.append(r["terminated"])
        all_ep_lengths.append(r["episode_lengths"])
        total_steps += r["total_steps"]
        episode_count += r["ep_count"]

        # Merge Welford stats
        if r["obs_mean"] is not None:
            if merged_mean is None:
                merged_mean = r["obs_mean"].copy()
                merged_m2 = r["obs_m2"].copy()
                total_count = r["obs_count"]
            else:
                # Parallel Welford merge
                n_a = total_count
                n_b = r["obs_count"]
                delta = r["obs_mean"] - merged_mean
                merged_mean = (n_a * merged_mean + n_b * r["obs_mean"]) / (n_a + n_b)
                merged_m2 += r["obs_m2"] + delta**2 * n_a * n_b / (n_a + n_b)
                total_count = n_a + n_b

    # Write to HDF5
    if all_obs:
        all_obs = np.concatenate(all_obs, axis=0)
        all_next_obs = np.concatenate(all_next_obs, axis=0)
        all_actions = np.concatenate(all_actions, axis=0)
        all_rewards = np.concatenate(all_rewards, axis=0)
        all_terminated = np.concatenate(all_terminated, axis=0)
        all_ep_lengths = np.concatenate(all_ep_lengths, axis=0)

        with h5py.File(output, "w") as f:
            meta = f.create_group("meta")
            meta.create_dataset("env_id", data="SmeshLite-batch-parallel")
            meta.create_dataset("obs_mode", data=obs_mode)
            meta.create_dataset("action_mode", data="single")
            meta.create_dataset("n_players", data=2)
            meta.create_dataset("created", data=time.strftime("%Y-%m-%dT%H:%M:%S"))
            meta.create_dataset("random_start", data=random_start)

            if merged_mean is not None:
                meta.create_dataset("obs_mean", data=merged_mean.astype(np.float32))
                meta.create_dataset("obs_std", data=(np.sqrt(merged_m2 / max(total_count, 2)) + 1e-8).astype(np.float32))
                meta.create_dataset("obs_count", data=total_count)

            f.create_dataset("obs", data=all_obs, compression="gzip", chunks=True)
            f.create_dataset("next_obs", data=all_next_obs, compression="gzip", chunks=True)
            f.create_dataset("actions", data=all_actions, compression="gzip", chunks=True)
            f.create_dataset("rewards", data=all_rewards, compression="gzip", chunks=True)
            f.create_dataset("terminated", data=all_terminated, compression="gzip", chunks=True)
            f.create_dataset("episode_lengths", data=all_ep_lengths, chunks=True)

    elapsed = time.time() - t_start
    print(f"\nDone! {total_steps:,} steps, {episode_count} episodes in {elapsed:.1f}s ({workers} workers)")
    print(f"Throughput: {total_steps/elapsed:.0f} steps/sec")
    print(f"Output: {output}")

    return output


def main():
    parser = argparse.ArgumentParser(description="Batch collect SmeshLite trajectory data (high performance)")
    parser.add_argument("--output", "-o", type=str, default="data/batch_trajectories.h5")
    parser.add_argument("--steps", "-n", type=int, default=100_000)
    parser.add_argument("--opponent", type=str, default="Random Bot",
                        help="Opponent brain name (default: Random Bot)")
    parser.add_argument("--expert", type=str, default=None,
                        help="Expert brain name for P0 (e.g. 'Smesh Bot')")
    parser.add_argument("--obs-mode", type=str, default="full", choices=["full", "minimal"])
    parser.add_argument("--max-sensors", type=int, default=8)
    parser.add_argument("--random-start", action="store_true",
                        help="Randomize starting positions each episode")
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of parallel workers (default: 1)")
    parser.add_argument("--buffer-size", type=int, default=50_000)
    args = parser.parse_args()

    batch_collect(
        output=args.output,
        steps=args.steps,
        opponent=args.opponent,
        expert=args.expert,
        obs_mode=args.obs_mode,
        max_sensors=args.max_sensors,
        random_start=args.random_start,
        workers=args.workers,
        buffer_size=args.buffer_size,
    )


if __name__ == "__main__":
    main()
