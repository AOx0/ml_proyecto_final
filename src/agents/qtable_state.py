"""Map SmeshLite observations to QTableBot's discrete state space.

Used for opponent-state-aware action bias: when QTableBot would play
randomly (uncovered state), be aggressive; when it has a learned
response, be defensive.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


# QTableBot state encoding constants (must match qtable_bot.py exactly)
_DX_BREAKS = (-250.0, -100.0, -25.0, 25.0, 100.0, 250.0)
_DY_BREAKS = (-30.0, 30.0)
_EDGE_MARGIN = 80.0
_THREAT_ACTIONS = (4, 5, 6)  # Action.ATTACK, Action.SMASH, Action.CHARGING values


def _bin(value: float, breaks: tuple[float, ...]) -> int:
    for i, b in enumerate(breaks):
        if value < b:
            return i
    return len(breaks)


def _edge_bin(x: float, platform_x1: float = -320.0, platform_x2: float = 320.0,
              margin: float = _EDGE_MARGIN) -> int:
    if x <= platform_x1 + margin:
        return 0
    if x >= platform_x2 - margin:
        return 2
    return 1


def obs_to_qtable_state(obs: np.ndarray) -> tuple[int, int, int, int, int, int]:
    """Map a 53-dim SmeshLite observation to QTableBot's discrete state.

    Returns (dx_bin, dy_bin, in_air, opp_threat, edge_bin, hitstun).
    """
    # Self entity: obs[0:12] = [x, y, vx, vy, dmg, stocks, action, frame, facing, in_air, charge, invinc]
    self_x = obs[0]
    self_y = obs[1]
    self_action = int(obs[6])
    self_in_air = int(obs[9] > 0.5)

    # Opponent entity: obs[12:24]
    opp_x = obs[12]
    opp_y = obs[13]
    opp_action = int(obs[18])

    dx = opp_x - self_x
    dy = opp_y - self_y

    # Stage: obs[24:29] = [stage_x1, stage_x2, stage_y_floor, platform_x1, platform_x2]
    platform_x1 = obs[27]
    platform_x2 = obs[28]

    # Hitstun: self action == 7
    self_hitstun = int(self_action == 7)

    # Opponent threat: attacking/charging
    opp_threat = int(opp_action in _THREAT_ACTIONS)

    return (
        _bin(dx, _DX_BREAKS),
        _bin(dy, _DY_BREAKS),
        self_in_air,
        opp_threat,
        _edge_bin(self_x, platform_x1, platform_x2),
        self_hitstun,
    )


# ctx:annotate QTableStateOracle
class QTableStateOracle:
    """Knows which QTableBot states are covered (learned) vs uncovered (random)."""

    def __init__(self, qtable_path: str = "vendor/smeshlite/agents/checkpoints/qtable_bot.json"):
        with open(qtable_path) as f:
            data = json.load(f)
        self.covered = {
            tuple(int(p) for p in k.split("_")): v
            for k, v in data.get("q_table", {}).items()
        }
        # Pre-compute which states are weak (QTableBot does NONE or random)
        self.weak_states = set()
        for state, q_values in self.covered.items():
            best_action = np.argmax(q_values)
            if best_action == 0:  # NONE
                self.weak_states.add(state)
        # Uncovered = plays randomly
        self.uncovered = set()
        for dx in range(7):
            for dy in range(3):
                for air in range(2):
                    for threat in range(2):
                        for edge in range(3):
                            for hitstun in range(2):
                                s = (dx, dy, air, threat, edge, hitstun)
                                if s not in self.covered:
                                    self.uncovered.add(s)

    def is_uncovered(self, obs: np.ndarray) -> bool:
        """QTableBot would play randomly in this state (from its perspective)."""
        return obs_to_qtable_state_opponent(obs) in self.uncovered

    def is_weak(self, obs: np.ndarray) -> bool:
        """QTableBot's best action is NONE (from its perspective)."""
        return obs_to_qtable_state_opponent(obs) in self.weak_states

    def is_exploitable(self, obs: np.ndarray) -> bool:
        """State is uncovered or weak -- opportunity to attack."""
        state = obs_to_qtable_state_opponent(obs)
        return state in self.uncovered or state in self.weak_states
        
    def qtable_best_action(self, obs: np.ndarray) -> int | None:
        """Get QTableBot's best action for this state (from its perspective).
        Returns None if state is uncovered."""
        state = obs_to_qtable_state_opponent(obs)
        q = self.covered.get(state)
        if q is None:
            return None  # uncovered -> random
        return int(np.argmax(q))


# ctx:annotate obs_to_qtable_state_opponent
def obs_to_qtable_state_opponent(obs: np.ndarray) -> tuple[int, int, int, int, int, int]:
    """Map a 53-dim SmeshLite observation to QTableBot's state from its perspective.

    QTableBot is P1 (opponent). It sees us (P0) as its target.
    So dx = our_x - its_x, dy = our_y - its_y, etc.
    """
    # Opponent entity (P1 = QTableBot): obs[12:24]
    opp_x = obs[12]   # QTableBot's x
    opp_y = obs[13]   # QTableBot's y
    opp_action = int(obs[18])
    opp_in_air = int(obs[21] > 0.5)

    # Self entity (P0 = our agent): obs[0:12]
    self_x = obs[0]   # our x
    self_y = obs[1]   # our y
    self_action = int(obs[6])

    # From QTableBot's perspective, the target is us (P0)
    # dx = target.x - context.x = our_x - qtable_x
    dx = self_x - opp_x
    dy = self_y - opp_y

    # Stage: obs[24:29]
    platform_x1 = obs[27]
    platform_x2 = obs[28]

    # QTableBot's own hitstun
    opp_hitstun = int(opp_action == 7)

    # Is the target (us) threatening?
    self_threat = int(self_action in _THREAT_ACTIONS)

    # QTableBot's own edge position
    opp_edge = _edge_bin(opp_x, platform_x1, platform_x2)

    return (
        _bin(dx, _DX_BREAKS),
        _bin(dy, _DY_BREAKS),
        opp_in_air,        # QTableBot in air?
        self_threat,       # target (us) threatening?
        opp_edge,          # QTableBot's edge zone
        opp_hitstun,       # QTableBot in hitstun?
    )
