"""
Finite-state detection lifecycle.

Replaces the ad-hoc streaming loop with an explicit state machine:

    WARMUP   -> MONITOR -> ALARM -> CONFIRM -> ADAPT -> COOLDOWN -> MONITOR

Transitions are driven by the HMM attack probability and the game-theoretic
threshold, not by a hardcoded alarm counter. This gives a crisp, auditable
detection lifecycle that can be mapped to a formal state diagram in the
March documentation.

States
------
WARMUP    : collecting initial training batches, no detection yet
MONITOR   : steady-state monitoring, computing P(ATTACK | obs) each batch
ALARM     : P(ATTACK) crossed threshold once — candidate detection
CONFIRM   : P(ATTACK) stayed above threshold across consecutive batches
ADAPT     : model adaptation in progress (rebuild / relearn)
COOLDOWN  : post-adaptation suppression window, no new alarms allowed
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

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
    """

    warmup_batches: int = 4
    confirm_batches: int = 2
    cooldown_batches: int = 5

    state: DetectionState = "WARMUP"
    batch_in_state: int = 0
    batches_seen: int = 0
    consecutive_above_threshold: int = 0

    # History for auditing
    state_history: list[tuple[int, DetectionState]] = field(default_factory=list)
    adaptation_count: int = 0
    alarm_count: int = 0

    def reset(self) -> None:
        """Reset to initial WARMUP state."""
        self.state = "WARMUP"
        self.batch_in_state = 0
        self.batches_seen = 0
        self.consecutive_above_threshold = 0
        self.state_history.clear()
        self.adaptation_count = 0
        self.alarm_count = 0

    def _enter(self, new_state: DetectionState) -> None:
        self.state = new_state
        self.batch_in_state = 0
        self.state_history.append((self.batches_seen, new_state))

    def update(self, p_attack: float, threshold: float) -> dict:
        """
        Advance the state machine by one batch.

        Parameters
        ----------
        p_attack : float
            P(ATTACK state | observations) from the HMM.
        threshold : float
            Game-theoretic adaptation threshold p*.

        Returns
        -------
        info : dict
            Keys: state (previous), new_state, transitioned, adapted,
                  cooldown_remaining, consecutive_above_threshold.
        """
        self.batches_seen += 1
        self.batch_in_state += 1
        prev_state = self.state
        adapted = False
        transitioned = False

        if self.state == "WARMUP":
            if self.batch_in_state >= self.warmup_batches:
                self._enter("MONITOR")
                transitioned = True

        elif self.state == "MONITOR":
            if p_attack >= threshold:
                self.consecutive_above_threshold += 1
                if self.consecutive_above_threshold >= 1:
                    self._enter("ALARM")
                    transitioned = True
                    self.alarm_count += 1
            else:
                self.consecutive_above_threshold = 0

        elif self.state == "ALARM":
            if p_attack >= threshold:
                self.consecutive_above_threshold += 1
                if self.consecutive_above_threshold >= self.confirm_batches:
                    self._enter("CONFIRM")
                    transitioned = True
            else:
                # Threshold not sustained — fall back to monitoring
                self.consecutive_above_threshold = 0
                self._enter("MONITOR")
                transitioned = True

        elif self.state == "CONFIRM":
            # Confirmed attack — move to adaptation
            self._enter("ADAPT")
            transitioned = True

        elif self.state == "ADAPT":
            adapted = True
            self.adaptation_count += 1
            self._enter("COOLDOWN")
            transitioned = True

        elif self.state == "COOLDOWN":
            if self.batch_in_state >= self.cooldown_batches:
                self.consecutive_above_threshold = 0
                self._enter("MONITOR")
                transitioned = True

        return {
            "previous_state": prev_state,
            "new_state": self.state,
            "transitioned": transitioned,
            "adapted": adapted,
            "cooldown_remaining": max(0, self.cooldown_batches - self.batch_in_state)
            if self.state == "COOLDOWN" else 0,
            "consecutive_above_threshold": self.consecutive_above_threshold,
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
            "consecutive_above_threshold": self.consecutive_above_threshold,
            "state_history": self.state_history,
        }