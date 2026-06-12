"""
Collect trajectories with dense reward for training the reward head.

Runs the BC policy against an opponent and records:
  - observations (normalized)
  - actions (both players)
  - dense rewards (from DenseReward wrapper)
  - game info (damage, stocks)

Saves to HDF5 with an additional 'rewards' dataset.
"""
from __future__ import annotations

import argparse
import time
import numpy as np
import h5py
from pathlib import Path

from smeshlite.env import SmeshLiteEnv
from src.wrappers import DenseReward, NormalizeObs, RewardConfig


def collect_with_rewards(
    n_episodes: int = 50,
    opponent: str = "Smesh Bot",
    obs_mode: str = "full",
    action_mode: str = "multi",
    stocks: int = 1,
    output: str = "data/reward_data.h5",
    brain_name: str = "JEPABrain",
    brain_checkpoint: str = "checkpoints/jepa_aux_bc_frozen.pt",
):
    """Collect episodes with dense reward annotations."""
    from smeshlite.core.brain_registry import discover_brains
    from src.agents.jepa_brain import JEPABrain
    from smeshlite.core.brain import InputState

    brains = discover_brains()
    opp_cls = brains[opponent].cls

    # Build our agent
    agent = JEPABrain(brain_checkpoint, frame_stack=1)

    # Build env with DenseReward
    env = SmeshLiteEnv(obs_mode=obs_mode, action_mode=action_mode, render_mode="none", stocks=stocks)
    dense_cfg = RewardConfig(
        damage_dealt_scale=0.1,
        damage_received_scale=-0.05,
        ko_reward=1.0,
        death_penalty=-1.0,
        approach_reward=True,
        approach_scale=0.001,
    )
    env = DenseReward(env, cfg=dense_cfg)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    all_obs = []
    all_actions = []
    all_rewards = []
    total_wins = 0
    total_steps = 0

    print(f"Collecting {n_episodes} episodes with dense rewards vs {opponent}")
    t_start = time.time()

    for ep in range(n_episodes):
        obs, info = env.reset()
        agent.reset_hidden()
        done = False
        ep_obs = []
        ep_actions = []
        ep_rewards = []
        ep_info = []

        while not done:
            # Get P0 action from our agent
            char0 = env.unwrapped.match.characters[0]
            opponents0 = [c for c in env.unwrapped.match.characters if c.id != 0]
            ctx0 = char0._build_context(opponents0, env.unwrapped.match.stage)
            out0 = InputState()
            agent.think(ctx0, out0)
            p0 = np.array([int(out0.left), int(out0.right), int(out0.up), int(out0.attack)], dtype=np.int8)

            # Get P1 action from opponent
            char1 = env.unwrapped.match.characters[1]
            opponents1 = [c for c in env.unwrapped.match.characters if c.id != 1]
            ctx1 = char1._build_context(opponents1, env.unwrapped.match.stage)
            out1 = InputState()
            opp_cls().think(ctx1, out1)
            p1 = np.array([int(out1.left), int(out1.right), int(out1.up), int(out1.attack)], dtype=np.int8)

            actions = np.stack([p0, p1])
            obs_next, reward, terminated, truncated, info = env.step(actions)

            # Record
            ep_obs.append(obs.copy())
            ep_actions.append(actions.copy())
            ep_rewards.append(reward)  # dense reward from wrapper

            obs = obs_next
            done = terminated or truncated

        if info.get("winner") == 0:
            total_wins += 1

        all_obs.append(np.array(ep_obs))
        all_actions.append(np.array(ep_actions))
        all_rewards.append(np.array(ep_rewards, dtype=np.float32))
        total_steps += len(ep_obs)

        if (ep + 1) % 10 == 0:
            elapsed = time.time() - t_start
            print(f"  Episode {ep+1}/{n_episodes}: steps={total_steps}, wins={total_wins}/{ep+1} ({100*total_wins/(ep+1):.0f}%), elapsed={elapsed:.0f}s")

    # Save to HDF5
    # Concatenate all episodes
    obs_concat = np.concatenate(all_obs, axis=0)
    actions_concat = np.concatenate(all_actions, axis=0)
    rewards_concat = np.concatenate(all_rewards, axis=0)

    # Compute episode boundaries
    boundaries = [0]
    for ep_obs in all_obs:
        boundaries.append(boundaries[-1] + len(ep_obs))

    with h5py.File(output, "w") as f:
        f.create_dataset("observations", data=obs_concat, compression="gzip")
        f.create_dataset("actions", data=actions_concat, compression="gzip")
        f.create_dataset("rewards", data=rewards_concat, compression="gzip")
        f.create_dataset("episode_boundaries", data=np.array(boundaries))
        f.attrs["n_episodes"] = n_episodes
        f.attrs["total_steps"] = total_steps
        f.attrs["opponent"] = opponent
        f.attrs["stocks"] = stocks
        f.attrs["obs_mode"] = obs_mode
        f.attrs["action_mode"] = action_mode

    elapsed = time.time() - t_start
    print(f"\nCollection complete: {total_steps} steps, {total_wins}/{n_episodes} wins ({100*total_wins/n_episodes:.0f}%)")
    print(f"  Saved to {output} ({obs_concat.nbytes / 1e6:.1f} MB)")
    print(f"  Time: {elapsed:.0f}s")

    env.close()


def main():
    parser = argparse.ArgumentParser(description="Collect trajectories with dense rewards")
    parser.add_argument("--n-episodes", type=int, default=50)
    parser.add_argument("--opponent", type=str, default="Smesh Bot")
    parser.add_argument("--stocks", type=int, default=1)
    parser.add_argument("--output", type=str, default="data/reward_data_smesh.h5")
    parser.add_argument("--brain-checkpoint", type=str, default="checkpoints/jepa_aux_bc_frozen.pt")
    args = parser.parse_args()

    collect_with_rewards(
        n_episodes=args.n_episodes,
        opponent=args.opponent,
        stocks=args.stocks,
        output=args.output,
        brain_checkpoint=args.brain_checkpoint,
    )


if __name__ == "__main__":
    main()
