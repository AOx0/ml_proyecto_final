"""
PPOBot — Stable-Baselines3 PPO checkpoint wrapped as a CharacterBrain.

Thin subclass of SB3BrainTemplate with a PPO-specific name and default
checkpoint path. Uses the raw 22-dim observation (no feature engineering),
trained round-robin vs RandomBot/ChaserBot/SmeshBot/frozen QTableBot.

Checkpoint: agents/checkpoints/ppo_bot.zip

Requires stable-baselines3: pip install stable-baselines3
"""

from __future__ import annotations

try:
    from agents.sb3_template import SB3BrainTemplate
except ImportError:
    from sb3_template import SB3BrainTemplate


# ctx:annotate PPOBot
class PPOBot(SB3BrainTemplate):
    """PPO agent trained on the raw 22-dim observation."""

    BRAIN_NAME = "PPO Bot"

    def __init__(
        self,
        checkpoint_path: str = "agents/checkpoints/ppo_bot",
        deterministic: bool = True,
    ) -> None:
        super().__init__(checkpoint_path=checkpoint_path, deterministic=deterministic)
