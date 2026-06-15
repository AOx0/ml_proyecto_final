#!/usr/bin/env python3
"""Record a match replay as GIF.

Usage:
  PYTHONPATH=vendor/smeshlite:. .venv/bin/python scripts/record_replay.py \
      --p0 "Edge Guard" --p1 "Smesh Bot" --stocks 3 --scenario edge_guard_pressure \
      --output replays/edgeguard_vs_smesh.gif --fps 30 --speed 2

  PYTHONPATH=vendor/smeshlite:. .venv/bin/python scripts/record_replay.py \
      --p0 "Smesh Bot" --p1 "Smesh Bot" --stocks 3 \
      --output replays/smesh_vs_smesh.gif --fps 30 --speed 2
"""
import argparse
import os
import sys
import numpy as np
import imageio.v2 as imageio  # v2 API for frames

# Ensure project root is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from smeshlite.env import SmeshLiteEnv
from smeshlite.core.brain_registry import discover_brains
from smeshlite.core.brain import CharacterBrain, BrainContext, InputState
from smeshlite.core.sensors import RaycastSensor


# Use the auto-discovered brain registry instead of a custom one.
# EdgeGuardBot is in vendor/smeshlite/agents/edge_guard_bot.py and
# auto-registered by discover_brains().


def resolve_brain(name: str):
    """Resolve a brain name to an instance."""
    import smeshlite.core.brain_registry as br
    br._cache = None  # Force refresh
    brains = br.discover_brains()
    if name in brains:
        return brains[name].cls()
    raise ValueError(f"Unknown brain: {name}. Available: {list(brains.keys())}")


def record_match(p0_name: str, p1_name: str, stocks: int = 3,
                 scenario: str | None = None, max_frames: int = 7200,
                 speed: int = 1, fps: int = 30,
                 continuous_offstage: bool = False) -> list[np.ndarray]:
    """Run a match and collect RGB frames."""
    env = SmeshLiteEnv(
        obs_mode="full",
        action_mode="single",
        render_mode="rgb_array",
        stocks=stocks,
    )

    if continuous_offstage:
        from src.wrappers.relative_obs import ContinuousOffstageWrapper
        env = ContinuousOffstageWrapper(env)

    reset_kwargs = {}
    if scenario:
        reset_kwargs["options"] = {"scenario": scenario}

    obs, info = env.reset(**reset_kwargs)

    p0 = resolve_brain(p0_name)
    p1 = resolve_brain(p1_name)
    env.unwrapped.match.characters[0].set_brain(p0)
    env.unwrapped.match.characters[1].set_brain(p1)

    frames = []
    # Capture every `speed` frames
    capture_interval = max(1, speed)

    for step in range(max_frames):
        # Render current frame
        rgb = env.render()  # (H, W, 3) uint8
        if step % capture_interval == 0:
            frames.append(rgb)

        # Step (action doesn't matter -- brains control characters directly)
        action = env.action_space.sample()
        obs, reward, term, trunc, info = env.step(action.astype(np.int8))
        if term or trunc:
            # Capture final frame
            rgb = env.render()
            frames.append(rgb)
            break

    winner = info.get("winner")
    env.close()
    return frames, winner, step + 1


def main():
    parser = argparse.ArgumentParser(description="Record SmeshLite match replay as GIF")
    parser.add_argument("--p0", default="Edge Guard", help="Player 0 brain name")
    parser.add_argument("--p1", default="Smesh Bot", help="Player 1 brain name")
    parser.add_argument("--stocks", type=int, default=3, help="Stocks per player")
    parser.add_argument("--scenario", default=None, help="Start scenario name")
    parser.add_argument("--output", default="replays/match.gif", help="Output GIF path")
    parser.add_argument("--fps", type=int, default=30, help="GIF frame rate")
    parser.add_argument("--speed", type=int, default=2, help="Skip N frames between captures (1=all, 2=every other, etc.)")
    parser.add_argument("--continuous-offstage", action="store_true", help="After each KO, respawn both characters offstage")
    parser.add_argument("--max-frames", type=int, default=7200, help="Max game frames before timeout")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    print(f"Recording: {args.p0} vs {args.p1}, {args.stocks} stocks, speed={args.speed}x")
    if args.scenario:
        print(f"  Starting scenario: {args.scenario}")
    if args.continuous_offstage:
        print(f"  Continuous offstage: ON")

    frames, winner, total_frames = record_match(
        p0_name=args.p0,
        p1_name=args.p1,
        stocks=args.stocks,
        scenario=args.scenario,
        max_frames=args.max_frames,
        speed=args.speed,
        fps=args.fps,
        continuous_offstage=args.continuous_offstage,
    )

    print(f"  Match: {total_frames} frames, winner=P{winner}, captured {len(frames)} frames")

    # Save GIF
    imageio.mimsave(args.output, frames, fps=args.fps, loop=0)
    size_kb = os.path.getsize(args.output) / 1024
    print(f"  Saved: {args.output} ({size_kb:.0f} KB)")


if __name__ == "__main__":
    main()
