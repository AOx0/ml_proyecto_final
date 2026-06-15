"""Scripted edge-guard bot that actively covers recovery options.

This is a significant upgrade from the simple version. Instead of just
standing at the ledge, this bot:

1. CHARGES FSMASH at the ledge (attack 4, 193-unit reach) when opponent
   is offstage at KO percent. Fsmash has startup=2 frames, active=4 frames,
   15% damage, 1.0 knockback -- enough to KO at high percent.

2. JUMPS OFFSTAGE to intercept recovery with fair/nair when opponent
   is close to the ledge height.

3. RECOVERS properly when offstage (uair = up+attack = vy=12 boost).

4. Plays reasonable neutral when opponent is on-stage.

Attack reference (Minium):
  1 = nair (grounded attack, reach 85, 10% dmg, startup 3)
  2 = nsmash (grounded up+attack, reach ~94 upward, 18% dmg, startup 10)
  3 = fair (air + attack + forward, reach 58, 7% dmg, startup 2)
  4 = fsmash (grounded charge + release, reach 193, 15% dmg, startup 2)
  5 = uair (air up+attack, reach 32 upward, 8% dmg, startup 4, vy=12)
"""

from __future__ import annotations
import math
from smeshlite.core.brain import CharacterBrain, BrainContext, InputState
from smeshlite.core.sensors import RaycastSensor
from smeshlite.core.character import Action


class EdgeGuardBot(CharacterBrain):
    """Scripted bot that actively edge-guards, for BC data collection."""
    BRAIN_NAME = "Edge Guard"
    SENSORS = (
        RaycastSensor(name="ground_ahead", origin=(40.0, 0.0), direction=(0.0, -1.0), max_dist=120.0),
        RaycastSensor(name="ground_below", origin=(0.0, 0.0), direction=(0.0, -1.0), max_dist=150.0),
    )

    # Tuneable parameters
    LEDGE_POS = 280.0         # Where to stand at the ledge (slightly inside platform edge at 320)
    CHARGE_FRAMES = 15       # How long to charge fsmash before releasing
    INTERCEPT_HEIGHT = -30.0  # Jump off to intercept when opp reaches this height
    RECOVER_USED = False

    def __init__(self):
        self._frame = 0
        self._charging = False
        self._charge_start = 0
        self._recovery_used = False

    def think(self, context: BrainContext, out: InputState) -> None:
        out.clear()
        self._frame += 1
        if not context.in_air:
            self._recovery_used = False

        if not context.opponents:
            return
        target = context.opponents[0]

        self_x = context.x
        self_y = context.y
        self_air = context.in_air
        self_vy = context.vy
        self_dmg = context.damage_pct

        opp_x = target.x
        opp_y = target.y
        opp_vy = target.vy
        opp_dmg = target.damage_pct
        opp_action = target.action
        opp_air = target.in_air

        # Determine which side the opponent is offstage on
        # (We mirror our behavior: always approach toward the opponent)
        dx = opp_x - self_x  # positive = opponent to my right
        abs_dx = abs(dx)
        dist = math.hypot(dx, opp_y - self_y)

        # === EDGE-GUARD: Opponent offstage at KO percent ===
        opp_offstage = abs(opp_x) > 340 or opp_y > 200 or opp_y < -200
        opp_ko_range = opp_dmg > 80

        if opp_offstage and opp_ko_range:
            if self_air:
                # Already jumped off to intercept -- attack!
                if not self._recovery_used:
                    out.attack = True
                    if dx > 0:
                        out.right = True  # fair (forward + attack in air)
                    else:
                        out.left = True
                    # Uair if opponent is above
                    if opp_y > self_y - 30:
                        out.up = True
                        out.attack = True
                else:
                    # Recovery used, go back to stage
                    out.up = True
                    out.attack = True  # uair recovery
                    if self_x > 0:
                        out.left = True
                    else:
                        out.right = True
            elif self._charging:
                # Currently charging fsmash at the ledge
                charge_elapsed = self._frame - self._charge_start
                # Release when: charged enough OR opponent near ledge height
                opp_near_ledge = opp_y > self.INTERCEPT_HEIGHT
                should_release = charge_elapsed >= self.CHARGE_FRAMES or opp_near_ledge
                if should_release:
                    self._charging = False
                    out.attack = True  # Release the charge -> fsmash
                    out.right = dx > 0  # Face opponent
                    out.left = dx < 0
                else:
                    out.attack = True  # Keep charging (attack = charge input)
                    out.right = dx > 0
                    out.left = dx < 0
            else:
                # Grounded, opponent offstage -- position at ledge
                near_ledge = abs_dx < 40 and self._is_at_correct_ledge(self_x, opp_x)

                if near_ledge and opp_y > self.INTERCEPT_HEIGHT:
                    # Opponent recovering up near ledge -- charge fsmash!
                    self._charging = True
                    self._charge_start = self._frame
                    out.attack = True  # Start charging
                    if dx > 0: out.right = True
                    else: out.left = True
                elif near_ledge and opp_y <= self.INTERCEPT_HEIGHT:
                    # Opponent still low -- jump off to intercept
                    out.up = True  # Jump off ledge
                    if dx > 0: out.right = True
                    else: out.left = True
                else:
                    # Move to the correct ledge
                    if dx > 0:
                        out.right = True
                    else:
                        out.left = True
            return

        # === RECOVERY: Agent offstage ===
        if self_air and (abs(self_x) > 340 or self_y > 200 or self_y < -200):
            self._charging = False
            if not self._recovery_used and self_vy < -2.0:
                self._recovery_used = True
                out.up = True
                out.attack = True  # uair recovery (vy = 12)
            # Always drift toward center
            if self_x > 0:
                out.left = True
            else:
                out.right = True
            # If still falling, hold up for float gravity
            if self_vy < 0:
                out.up = True
            return

        self._charging = False

        # === OPPONENT RESPAWNING -- retreat ===
        if opp_action == Action.RESPAWN.value:
            # Move away from center
            out.left = self_x >= 0
            out.right = self_x < 0
            return

        # === NEUTRAL: Opponent on-stage ===
        if abs_dx > 120:
            # Approach
            if dx > 0: out.right = True
            else: out.left = True
        elif abs_dx < 80:
            # Attack range
            out.attack = True
            if dx > 0: out.right = True
            else: out.left = True
        else:
            # Mid range -- approach + attack
            out.attack = True
            if dx > 0: out.right = True
            else: out.left = True

    def _is_at_correct_ledge(self, self_x: float, opp_x: float) -> bool:
        """Check if agent is at the ledge closest to opponent's offstage position."""
        # If opponent is offstage right, we should be at right ledge
        # If opponent is offstage left, we should be at left ledge
        if opp_x > 0:
            return self_x > self.LEDGE_POS - 50
        else:
            return self_x < -self.LEDGE_POS + 50
