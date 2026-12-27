"""
Multi-type finite-state detection lifecycle.

Replaces the ad-hoc streaming loop with an explicit state machine:

    WARMUP   -> MONITOR -> ALARM -> CONFIRM -> ADAPT -> COOLDOWN -> MONITOR

Transitions are driven by per-type HMM probabilities and game-theoretic
thresholds. The lifecycle tracks which attack type is confirmed so the ml
part knows which model weights to rebuild (or whether to blend ensembles).

States
------
WARMUP    : collecting initial training batches, no detection yet
MONITOR   : steady-state monitoring, computing P(attack_type | obs) each batch
ALARM     : one or more attack types crossed threshold — candidate detection
CONFIRM   : attack type stayed above threshold across consecutive batches
ADAPT     : model adaptation in progress for confirmed attack type(s)
COOLDOWN  : post-adaptation suppression window, no new alarms allowed
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

from .game_theoretic import AttackType, ALL_ATTACK_TYPES

DetectionState = Literal[
    "WARMUP", "MONITOR", "ALARM", "CONFIRM", "ADAPT", "COOLDOWN"
]

ALL_STATES: list[DetectionState] = [
    "WARMUP", "MONITOR", "ALARM", "CONFIRM", "ADAPT", "COOLDOWN",
]


@dataclass
class DetectionLifecycle:
    """
    Finite-state machine governing the detection/adaptation lifecycle.

    Parameters
    ----------
    warmup_batches : int
        Number of batches to spend in WARMUP before moving to MONITOR.
    confirm_batches : int
        Consecutive batches above threshold required to move ALARM -> CONFIRM.
    cooldown_batches : int
        Batches to remain in COOLDOWN after ADAPT before returning to MONITOR.
    per_type_cooldown : bool
        If True, cooldown is tracked per attack type so a different type can
        still trigger adaptation while another type is in cooldown.
    """

    warmup_batches: int = 4
    confirm_batches: int = 2
    cooldown_batches: int = 5
    per_type_cooldown: bool = True

    state: DetectionState = "WARMUP"
    batch_in_state: int = 0
    batches_seen: int = 0

    # Per-type tracking
    consecutive_above_threshold: dict[str, int] = field(
        default_factory=lambda: {at: 0 for at in ALL_ATTACK_TYPES}
    )
    cooldown_remaining: dict[str, int] = field(
        default_factory=lambda: {at: 0 for at in ALL_ATTACK_TYPES}
    )
    confirmed_attack_type: Optional[str] = None

    # History for auditing
    state_history: list[tuple[int, DetectionState, Optional[str]]] = field(
        default_factory=list
    )
    adaptation_count: int = 0
    alarm_count: int = 0
    adaptations_by_type: dict[str, int] = field(
        default_factory=lambda: {at: 0 for at in ALL_ATTACK_TYPES}
    )

    def reset(self) -> None:
        """Reset to initial WARMUP state."""
        self.state = "WARMUP"
        self.batch_in_state = 0
        self.batches_seen = 0
        self.consecutive_above_threshold = {at: 0 for at in ALL_ATTACK_TYPES}
        self.cooldown_remaining = {at: 0 for at in ALL_ATTACK_TYPES}
        self.confirmed_attack_type = None
        self.state_history.clear()
        self.adaptation_count = 0
        self.alarm_count = 0
        self.adaptations_by_type = {at: 0 for at in ALL_ATTACK_TYPES}

    def _enter(self, new_state: DetectionState,
               attack_type: Optional[str] = None) -> None:
        self.state = new_state
        self.batch_in_state = 0
        self.confirmed_attack_type = attack_type
        self.state_history.append((self.batches_seen, new_state, attack_type))

    def _decrement_cooldowns(self) -> None:
        for at in ALL_ATTACK_TYPES:
            if self.cooldown_remaining[at] > 0:
                self.cooldown_remaining[at] -= 1

    def update(self, attack_probs: dict[str, float],
               thresholds: dict[str, float]) -> dict:
        """
        Advance the state machine by one batch.

        Parameters
        ----------
        attack_probs : dict[str, float]
            P(attack_type | observations) from the HMM, keyed by attack type.
            Example: {"ATTACK_VOLUMETRIC": 0.02, "ATTACK_PROTOCOL": 0.85, ...}
        thresholds : dict[str, float]
            Per-type game-theoretic thresholds p*, keyed by attack type.

        Returns
        -------
        info : dict
            Keys: state, new_state, transitioned, adapted, adapted_type,
                  cooldown_remaining, confirmed_attack_type,
                  consecutive_above_threshold, batches_seen.
        """
        self.batches_seen += 1
        self.batch_in_state += 1
        self._decrement_cooldowns()

        prev_state = self.state
        adapted = False
        adapted_type: Optional[str] = None
        transitioned = False

        # Determine which attack types are above threshold and not in cooldown
        above_threshold = [
            at for at in ALL_ATTACK_TYPES
            if attack_probs.get(at, 0.0) >= thresholds.get(at, 0.5)
            and self.cooldown_remaining[at] == 0
        ]

        if self.state == "WARMUP":
            if self.batch_in_state >= self.warmup_batches:
                self._enter("MONITOR")
                transitioned = True

        elif self.state == "MONITOR":
            if above_threshold:
                # Pick the highest-probability attack type as the alarm candidate
                best_type = max(above_threshold,
                                key=lambda at: attack_probs.get(at, 0.0))
                self.consecutive_above_threshold[best_type] += 1
                self._enter("ALARM", best_type)
                transitioned = True
                self.alarm_count += 1
            else:
                # Reset all counters when nothing is above threshold
                for at in ALL_ATTACK_TYPES:
                    self.consecutive_above_threshold[at] = 0

        elif self.state == "ALARM":
            current_type = self.confirmed_attack_type
            if current_type and current_type in above_threshold:
                self.consecutive_above_threshold[current_type] += 1
                if self.consecutive_above_threshold[current_type] >= self.confirm_batches:
                    self._enter("CONFIRM", current_type)
                    transitioned = True
            elif above_threshold:
                # Switch to a different attack type that's persistently alarming
                best_type = max(above_threshold,
                                key=lambda at: attack_probs.get(at, 0.0))
                self.consecutive_above_threshold[best_type] += 1
                self._enter("ALARM", best_type)
                transitioned = True
            else:
                # Threshold not sustained — fall back to monitoring
                for at in ALL_ATTACK_TYPES:
                    self.consecutive_above_threshold[at] = 0
                self._enter("MONITOR")
                transitioned = True

        elif self.state == "CONFIRM":
            # Confirmed attack — move to adaptation
            adapted = True
            adapted_type = self.confirmed_attack_type
            self.adaptation_count += 1
            if adapted_type:
                self.adaptations_by_type[adapted_type] += 1
                self.cooldown_remaining[adapted_type] = self.cooldown_batches
            self._enter("ADAPT", adapted_type)
            transitioned = True

        elif self.state == "ADAPT":
            adapted_type = self.confirmed_attack_type
            self._enter("COOLDOWN", adapted_type)
            transitioned = True

        elif self.state == "COOLDOWN":
            if self.batch_in_state >= self.cooldown_batches:
                for at in ALL_ATTACK_TYPES:
                    self.consecutive_above_threshold[at] = 0
                self._enter("MONITOR")
                transitioned = True

        return {
            "previous_state": prev_state,
            "new_state": self.state,
            "transitioned": transitioned,
            "adapted": adapted,
            "adapted_type": adapted_type,
            "cooldown_remaining": dict(self.cooldown_remaining),
            "confirmed_attack_type": self.confirmed_attack_type,
            "consecutive_above_threshold": dict(self.consecutive_above_threshold),
            "batches_seen": self.batches_seen,
            "adaptation_count": self.adaptation_count,
            "alarm_count": self.alarm_count,
        }

    def is_monitoring(self) -> bool:
        return self.state in ("MONITOR", "ALARM", "CONFIRM")

    def is_adapting(self) -> bool:
        return self.state in ("ADAPT", "COOLDOWN")

    def summary(self) -> dict:
        return {
            "state": self.state,
            "batches_seen": self.batches_seen,
            "batch_in_state": self.batch_in_state,
            "adaptation_count": self.adaptation_count,
            "alarm_count": self.alarm_count,
            "confirmed_attack_type": self.confirmed_attack_type,
            "adaptations_by_type": dict(self.adaptations_by_type),
            "cooldown_remaining": dict(self.cooldown_remaining),
            "consecutive_above_threshold": dict(self.consecutive_above_threshold),
            "state_history": self.state_history,
        }
