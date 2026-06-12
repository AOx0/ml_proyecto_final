"""
Play against our trained agent in SmeshLite!

Controls:
  You (P1): Arrow keys = move/jump, DOWN = attack/charge
  Agent (P0): AI-controlled

  ESC = pause/resume
  R = restart (in pause menu)
  Q = quit (in pause menu)

Usage:
    PYTHONPATH=vendor/smeshlite:. .venv/bin/python -m src.play \
        --checkpoint checkpoints/online_a2c_antistall/best.pt

    # Play against the BC-only agent (weaker)
    PYTHONPATH=vendor/smeshlite:. .venv/bin/python -m src.play \
        --checkpoint checkpoints/jepa_aux_bc_frozen.pt

    # Play against QTableBot instead
    PYTHONPATH=vendor/smeshlite:. .venv/bin/python -m src.play \
        --opponent qtable
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import torch

from smeshlite.core.match import Match, MatchConfig
from smeshlite.core.brain import PlayerInput, brain_context_to_full_obs
from smeshlite.render.renderer import Renderer


def make_a2c_brain(ckpt_path: str):
    """Load an A2C checkpoint as a CharacterBrain."""
    from smeshlite.core.brain import CharacterBrain, BrainContext, InputState
    from src.models.jepa import SmeshEncoder
    from src.training.train_policy import PolicyHead

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    obs_mean = torch.from_numpy(ckpt["obs_mean"]).float()
    obs_std = torch.from_numpy(ckpt["obs_std"]).float()

    # Build encoder
    enc_state = {
        k.replace("encoder.", ""): v
        for k, v in ckpt["model_state_dict"].items()
        if k.startswith("encoder.")
    }
    w0 = enc_state.get("net.0.weight")
    hidden_dim = w0.shape[0] if w0 is not None else 128
    encoder = SmeshEncoder(53, 64, hidden_dim, mode="mlp")
    if enc_state:
        encoder.load_state_dict(enc_state)
    encoder.eval()

    # Build policy head
    policy_state = {
        k.replace("policy_head.", ""): v
        for k, v in ckpt["model_state_dict"].items()
        if k.startswith("policy_head.")
    }
    policy = PolicyHead(64)
    policy.load_state_dict(policy_state)
    policy.eval()

    class A2CBrain(CharacterBrain):
        BRAIN_NAME = "A2C Agent"

        def __init__(self_inner):
            self_inner._encoder = encoder
            self_inner._policy = policy
            self_inner._obs_mean = obs_mean
            self_inner._obs_std = obs_std
            self_inner._hidden = None

        def think(self_inner, context: BrainContext, out: InputState) -> None:
            out.clear()
            obs_list = brain_context_to_full_obs(context)
            obs_np = np.array(obs_list, dtype=np.float32)
            obs_tensor = (torch.from_numpy(obs_np).unsqueeze(0) - self_inner._obs_mean) / (
                self_inner._obs_std + 1e-8
            )
            with torch.no_grad():
                z, self_inner._hidden = self_inner._encoder(obs_tensor, self_inner._hidden)
                logits = self_inner._policy(z).squeeze(0)

            # Approach bias: when opponent is far away, add a small nudge
            # toward the opponent. This prevents the agent from standing
            # still when the human doesn't approach.
            self_x = obs_np[0]
            opp_x = obs_np[12]
            dx = opp_x - self_x  # positive = opponent is to the right
            dist = abs(dx)
            approach_threshold = 150.0  # start approaching when opponent is this far
            attack_threshold = 80.0  # nudge attack when close

            if dist > approach_threshold and not out.attack:
                # Nudge toward opponent
                if dx > 0:  # opponent is to the right
                    out.right = True
                else:  # opponent is to the left
                    out.left = True
            elif dist < attack_threshold and not out.attack:
                # When very close and not attacking, nudge attack
                out.attack = True

            out.left = bool(logits[0] > 0) or out.left
            out.right = bool(logits[1] > 0) or out.right
            out.up = bool(logits[2] > 0)
            out.attack = bool(logits[3] > 0)

    return A2CBrain()


def make_bc_brain(ckpt_path: str):
    """Load a BC checkpoint as a CharacterBrain (JEPABrain)."""
    from src.agents.jepa_brain import JEPABrain
    return JEPABrain(checkpoint_path=ckpt_path, device="cpu")


def make_qtable_brain():
    """Load the roundrobin-trained QTableBot."""
    from agents.qtable_bot import QTableBot
    return QTableBot(
        q_table_path="vendor/smeshlite/agents/checkpoints/qtable_bot_roundrobin.json",
        epsilon=0.0, alpha=0.0,
    )


def make_smesh_bot():
    from agents.smesh_bot import SmeshBot
    return SmeshBot()


def main():
    parser = argparse.ArgumentParser(description="Play against trained agents in SmeshLite")
    parser.add_argument(
        "--checkpoint", type=str, default="checkpoints/online_a2c_all3_sp/best.pt",
        help="Checkpoint path for the agent (A2C or BC format)",
    )
    parser.add_argument(
        "--opponent", type=str, default=None,
        help="Override: play against this opponent instead of loading checkpoint. "
             "Options: qtable, smesh, random, chaser",
    )
    parser.add_argument("--stocks", type=int, default=3)
    parser.add_argument("--time-limit", type=int, default=7200)
    args = parser.parse_args()

    import pygame

    config = MatchConfig(stocks=args.stocks, time_limit=args.time_limit)
    match = Match(config)
    match.reset(n_players=2)

    # Build brains
    if args.opponent == "qtable":
        agent = make_qtable_brain()
        print(f"Agent: QTableBot (roundrobin)")
    elif args.opponent == "smesh":
        agent = make_smesh_bot()
        print(f"Agent: SmeshBot")
    elif args.opponent == "random":
        from agents.random_bot import RandomBot
        agent = RandomBot()
        print(f"Agent: RandomBot")
    elif args.opponent == "chaser":
        from agents.chaser_bot import ChaserBot
        agent = ChaserBot()
        print(f"Agent: ChaserBot")
    else:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if "obs_mean" in ckpt and "model_state_dict" in ckpt:
            agent = make_a2c_brain(args.checkpoint)
            print(f"Agent: A2C from {args.checkpoint}")
        else:
            agent = make_bc_brain(args.checkpoint)
            print(f"Agent: BC from {args.checkpoint}")

    # Player is P1 (arrow keys), agent is P0
    import pygame
    player = PlayerInput(
        key_left=pygame.K_LEFT,
        key_right=pygame.K_RIGHT,
        key_up=pygame.K_UP,
        key_attack=pygame.K_DOWN,
    )

    def wire_brains():
        match.characters[0].set_brain(agent)
        match.characters[1].set_brain(player)
        if hasattr(agent, "new_episode"):
            agent.new_episode()
        if hasattr(agent, "reset_hidden"):
            agent.reset_hidden()
        elif hasattr(agent, "_hidden"):
            agent._hidden = None

    wire_brains()

    renderer = Renderer(render_mode="human")
    renderer.render(match)

    font_title = pygame.font.SysFont("monospace", 38, bold=True)
    font_item = pygame.font.SysFont("monospace", 22)

    print()
    print("=" * 50)
    print("  SMESHLITE - Play against AI")
    print("=" * 50)
    print()
    print("  You are P1 (right side)")
    print("  Arrow keys: LEFT/RIGHT = move, UP = jump, DOWN = attack")
    print("  ESC = pause, R = restart, Q = quit")
    print()

    paused = False
    paused_surf = None
    pause_clock = pygame.time.Clock()
    running = True
    wins = 0
    losses = 0
    draws = 0

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    if paused:
                        paused = False
                    else:
                        paused_surf = pygame.display.get_surface().copy()
                        paused = True

                elif paused:
                    if event.key in (pygame.K_SPACE, pygame.K_RETURN):
                        paused = False
                    elif event.key == pygame.K_r:
                        match.reset(n_players=2)
                        wire_brains()
                        paused = False
                    elif event.key == pygame.K_q:
                        running = False

        if not running:
            break

        if paused:
            screen = pygame.display.get_surface()
            screen.blit(paused_surf, (0, 0))

            overlay = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 160))
            screen.blit(overlay, (0, 0))

            cx = screen.get_width() // 2
            cy = screen.get_height() // 2

            title = font_title.render("PAUSED", True, (255, 255, 255))
            screen.blit(title, (cx - title.get_width() // 2, cy - 80))

            lines = [
                f"ESC / Space    Resume",
                f"R             Restart",
                f"Q             Quit",
                f"",
                f"W: {wins}  L: {losses}  D: {draws}",
            ]
            for i, line in enumerate(lines):
                text = font_item.render(line, True, (200, 200, 200))
                screen.blit(text, (cx - text.get_width() // 2, cy - 10 + i * 28))

            pygame.display.flip()
            pause_clock.tick(30)
            continue

        match.tick()

        if match.done:
            winner = match.winner
            if winner == 1:
                wins += 1
                label = "YOU WIN"
            elif winner == 0:
                losses += 1
                label = "AGENT WINS"
            else:
                draws += 1
                label = "DRAW"

            p0 = match.characters[0]
            p1 = match.characters[1]
            print(
                f"  {label} | P0(AI): {p0.stocks}s {p0.damage_pct:.0f}%  "
                f"P1(You): {p1.stocks}s {p1.damage_pct:.0f}%  "
                f"frame={match.frame}  |  W:{wins} L:{losses} D:{draws}"
            )

            match.reset(n_players=2)
            wire_brains()

        renderer.render(match)

    renderer.close()
    print(f"\nFinal score: W:{wins} L:{losses} D:{draws}")


if __name__ == "__main__":
    main()
