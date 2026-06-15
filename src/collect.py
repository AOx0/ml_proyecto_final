"""
Data collection script for SmeshLite trajectories.

Generates HDF5 files suitable for offline JEPA + BC training.

Usage:
    # Record 100K steps with Random Bot opponent
    python -m src.collect --steps 100000 --opponent "Random Bot"

    # Record 500K steps with Smesh Bot opponent (better quality)
    python -m src.collect --steps 500000 --opponent "Smesh Bot"

    # Record with dense reward shaping and specific output path
    python -m src.collect --steps 200000 --opponent "Smesh Bot" \
        --dense-reward --output data/smesh_bot_200k.h5

    # Multiple sessions (append mode)
    python -m src.collect --steps 100000 --output data/multi_session.h5
    python -m src.collect --steps 100000 --output data/multi_session.h5  # appends

The recorded HDF5 contains:
    obs, next_obs, actions, rewards, terminated, truncated
    applied_actions, action_masks, rewards_per_agent  (optional)
    episode_lengths
    meta/obs_mean, meta/obs_std  (Welford normalization stats)

These files feed directly into SmeshTrajectoryDataset for JEPA training.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from smeshlite.env import SmeshLiteEnv
from src.recorder import TrajectoryRecorder
from src.wrappers import DenseReward, AutoReset, RewardConfig


def collect(
    output: str | Path = "data/trajectories.h5",
    steps: int = 100_000,
    opponent: str | None = "Random Bot",
    obs_mode: str = "full",
    action_mode: str = "single",
    expert: str | None = None,
    dense_reward: bool = False,
    reward_config: RewardConfig | None = None,
    auto_reset: bool = True,
    buffer_size: int = 50_000,
    record_applied_actions: bool = True,
    record_action_masks: bool = True,
    record_rewards_per_agent: bool = True,
    scenario: str | None = None,
    random_start: bool = False,
) -> Path:
    """Run the SmeshLite env and record trajectories to HDF5.

    Args:
        output: Path to the output HDF5 file.
        steps: Total number of environment steps to record.
        opponent: Brain name from the registry.
        obs_mode: "full" (53-dim) or "minimal" (22-dim).
        action_mode: "single" or "multi".
        expert: Brain name to drive player 0.
        dense_reward: Whether to wrap with DenseReward.
        reward_config: Configuration for DenseReward.
        auto_reset: Whether to auto-reset on episode end.
        buffer_size: TrajectoryRecorder flush buffer size.
        record_applied_actions: Record the actions actually applied.
        record_action_masks: Record per-button validity masks.
        record_rewards_per_agent: Record per-agent reward breakdown.
        scenario: Named scenario to start each episode from.
        random_start: Randomize starting positions and damage each episode.

    Returns:
        Path to the written HDF5 file.
    """
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    # Resolve expert brain for player 0
    expert_brain = None
    if expert is not None:
        from smeshlite.core.brain_registry import discover_brains
        from smeshlite.core.brain import InputState
        brains = discover_brains()
        if expert not in brains:
            raise ValueError(f"Unknown expert brain: {expert!r}. Available: {list(brains.keys())}")
        expert_brain = brains[expert].cls()
        print(f"  Expert brain for P0: {expert!r}")

    # Build environment pipeline
    if expert_brain is not None:
        # Expert drives P0: use multi mode, manually feed expert actions for P0
        env = SmeshLiteEnv(
            obs_mode=obs_mode,
            action_mode="multi",
            render_mode="none",
        )
    else:
        env = SmeshLiteEnv(
            obs_mode=obs_mode,
            action_mode=action_mode,
            render_mode="none",
            opponent_brain=opponent if action_mode == "single" else None,
        )

    if dense_reward:
        env = DenseReward(env, cfg=reward_config)

    if auto_reset:
        env = AutoReset(env)

    # Add scenario or random-start wrapper
    if random_start:
        from src.wrappers.random_start import RandomStartWrapper, RandomStartConfig
        env = RandomStartWrapper(env, config=RandomStartConfig())
    elif scenario is not None:
        # Scenario will be passed via reset options in the collection loop
        pass

    env = TrajectoryRecorder(
        env,
        path=str(output),
        buffer_size=buffer_size,
        record_applied_actions=record_applied_actions,
        record_action_masks=record_action_masks,
        record_rewards_per_agent=record_rewards_per_agent,
    )

    # Collection loop
    reset_options = {"scenario": scenario} if scenario else None
    obs, info = env.reset(options=reset_options)
    step = 0
    episode_count = 0
    t_start = time.time()

    print(f"Collecting {steps:,} steps -> {output}")
    print(f"  opponent={opponent!r}, action_mode={action_mode!r}, obs_mode={obs_mode!r}, dense_reward={dense_reward}")
    print(f"  obs_shape={obs.shape}, action_space={env.action_space}")

    while step < steps:
        if expert_brain is not None:
            # Query expert for player 0's action, random for player 1
            char0 = env.unwrapped.match.characters[0]
            opponents = [c for c in env.unwrapped.match.characters if c.id != 0]
            ctx = char0._build_context(opponents, env.unwrapped.match.stage)
            out = InputState()
            expert_brain.think(ctx, out)
            p0_action = np.array([int(out.left), int(out.right), int(out.up), int(out.attack)], dtype=np.int8)
            p1_action = env.action_space.sample()[1] if env.action_space.shape[0] > 1 else np.array([0,0,0,0], dtype=np.int8)
            actions = np.stack([p0_action, p1_action])
        elif action_mode == "single":
            # Player 0: random action (4 buttons)
            actions = env.action_space.sample()
        else:
            # Multi: both players random (8 buttons)
            actions = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(actions)
        step += 1

        # Count episodes (AutoReset handles actual reset)
        if terminated or truncated:
            episode_count += 1
            # Reset with scenario if specified
            if scenario is not None:
                obs, info = env.reset(options={"scenario": scenario})
            else:
                # AutoReset handles it; but for manual reset:
                pass

        # Progress logging
        if step % 10_000 == 0 or step == steps:
            elapsed = time.time() - t_start
            sps = step / elapsed if elapsed > 0 else 0
            print(
                f"  step {step:>9,}/{steps:,}  "
                f"episodes={episode_count}  "
                f"sps={sps:.0f}  "
                f"elapsed={elapsed:.1f}s"
            )

    env.close()

    elapsed = time.time() - t_start
    print(f"\nDone! {steps:,} steps, {episode_count} episodes in {elapsed:.1f}s")
    print(f"Output: {output}")

    # Quick validation
    import h5py
    with h5py.File(output, "r") as f:
        total = len(f["obs"])
        ep_count = len(f["episode_lengths"]) if "episode_lengths" in f else 0
        has_stats = "obs_mean" in f.get("meta", {})
        print(f"  transitions={total}, episodes={ep_count}, has_norm_stats={has_stats}")

    return output


def main():
    parser = argparse.ArgumentParser(
        description="Collect SmeshLite trajectory data for offline training"
    )
    parser.add_argument(
        "--output", "-o",
        type=str, default="data/trajectories.h5",
        help="Output HDF5 path (default: data/trajectories.h5)",
    )
    parser.add_argument(
        "--steps", "-n",
        type=int, default=100_000,
        help="Number of environment steps to record (default: 100000)",
    )
    parser.add_argument(
        "--opponent",
        type=str, default="Random Bot",
        help="Opponent brain name: 'Random Bot', 'Smesh Bot', 'Chaser Bot' "
             "(default: Random Bot). Use 'none' for no opponent brain.",
    )
    parser.add_argument(
        "--obs-mode",
        type=str, default="full",
        choices=["full", "minimal"],
        help="Observation mode: full (53-dim) or minimal (22-dim) (default: full)",
    )
    parser.add_argument(
        "--action-mode",
        type=str, default="single",
        choices=["single", "multi"],
        help=(
            "single: player 0 random, opponent brain plays player 1 (good for BC). "
            "multi: both players env-controlled random (opponent ignored). "
            "Default: single"
        ),
    )
    parser.add_argument(
        "--expert",
        type=str, default=None,
        help=(
            "Expert brain name to drive player 0 (e.g. 'Smesh Bot'). "
            "Produces demonstrations from P0's perspective -- ideal for BC. "
            "Overrides action-mode to multi with expert-controlled P0."
        ),
    )
    parser.add_argument(
        "--dense-reward",
        action="store_true",
        help="Enable DenseReward wrapper for shaped rewards",
    )
    parser.add_argument(
        "--buffer-size",
        type=int, default=50_000,
        help="TrajectoryRecorder flush buffer size (default: 50000)",
    )
    parser.add_argument(
        "--random-start",
        action="store_true",
        help="Randomize starting positions and damage each episode",
    )
    parser.add_argument(
        "--scenario",
        type=str, default=None,
        help="Start each episode from a named scenario (e.g. 'recovery_deep')",
    )
    args = parser.parse_args()

    opponent = None if args.opponent.lower() == "none" else args.opponent

    scenario = args.scenario

    collect(
        output=args.output,
        steps=args.steps,
        opponent=opponent,
        obs_mode=args.obs_mode,
        action_mode=args.action_mode,
        expert=args.expert,
        dense_reward=args.dense_reward,
        buffer_size=args.buffer_size,
        scenario=scenario,
        random_start=args.random_start,
    )


if __name__ == "__main__":
    main()
