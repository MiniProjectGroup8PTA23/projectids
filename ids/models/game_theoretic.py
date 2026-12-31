"""
Per-type game-theoretic adaptation thresholds.

Replaces the hardcoded "persist >= 3 alarms" drift gate with a threshold
derived from a defender–attacker payoff game, computed separately for each
DDoS type because volumetric floods are easier to detect than low-and-slow
application-layer attacks.

Game setup (per attack type)
----------------------------
Defender chooses:  ADAPT   (rebuild model, cost C_adapt)
                   WAIT    (keep current model, risk missed detection)
Attacker chooses: ATTACK  (launch this DDoS type, benefit B_attack if undetected)
                   EVADE   (stay low, no benefit, avoids detection)

Payoff matrix (defender payoff, attacker payoff):
                 Attacker: ATTACK      EVADE
Defender ADAPT:  (-C_adapt,  -C_attack)  (-C_adapt, 0)
Defender WAIT:   (-C_miss,   B_attack)   (0,         0)

The defender's optimal mixed strategy makes the attacker indifferent between
ATTACK and EVADE. Solving gives the adaptation probability threshold p*:

    p* = C_adapt / (C_adapt + C_miss)

When the HMM's P(attack_type | observations) exceeds p* for that type,
the defender adapts for that type. This replaces "3 consecutive alarms"
with a principled, cost-aware threshold per attack family.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

AttackType = Literal[
    "ATTACK_VOLUMETRIC",
    "ATTACK_PROTOCOL",
    "ATTACK_APPLICATION",
    "ATTACK_REFLECTION",
]

ALL_ATTACK_TYPES: list[AttackType] = [
    "ATTACK_VOLUMETRIC",
    "ATTACK_PROTOCOL",
    "ATTACK_APPLICATION",
    "ATTACK_REFLECTION",
]


@dataclass
class GameTheoreticThreshold:
    """
    Computes Nash-equilibrium adaptation probability thresholds per DDoS type.

    Parameters
    ----------
    C_adapt : float
        Base cost to the defender of adapting (false-alarm / rebuild cost).
    C_miss : float
        Base cost to the defender of missing a real attack.
    B_attack : float
        Base attacker benefit from a successful undetected attack.
    C_attack : float
        Base attacker cost of a detected attack.
    type_cost_multipliers : dict[str, float]
        Multiplier applied to C_miss per attack type. Harder-to-detect types
        (application-layer) get a higher multiplier so the threshold is more
        conservative; easy-to-detect types (volumetric) get a lower multiplier.
    """

    C_adapt: float = 1.0
    C_miss: float = 10.0
    B_attack: float = 5.0
    C_attack: float = 2.0
    type_cost_multipliers: dict[str, float] = field(default_factory=lambda: {
        "ATTACK_VOLUMETRIC": 1.0,     # high bandwidth, easy to detect
        "ATTACK_PROTOCOL": 1.1,       # connection table, moderate
        "ATTACK_APPLICATION": 1.5,    # low-and-slow, hard to distinguish
        "ATTACK_REFLECTION": 1.2,     # spoofed, high outbound bytes
    })

    def __post_init__(self) -> None:
        if self.C_adapt <= 0 or self.C_miss <= 0:
            raise ValueError("C_adapt and C_miss must be positive")

    def base_threshold(self) -> float:
        """
        p* = C_adapt / (C_adapt + C_miss)

        Base adaptation threshold before type-specific adjustment.
        """
        return self.C_adapt / (self.C_adapt + self.C_miss)

    def threshold_for(self, attack_type: AttackType) -> float:
        """
        Per-type adaptation threshold.

        Harder-to-detect types get a higher threshold (require more certainty
        before adapting), reducing false adaptations on ambiguous traffic.
        """
        base = self.base_threshold()
        multiplier = self.type_cost_multipliers.get(attack_type, 1.0)
        return min(0.95, base * multiplier)

    def should_adapt(self, p_attack: float, attack_type: AttackType) -> bool:
        """
        Return True if the defender should adapt for the given attack type.

        Decision rule: adapt when P(attack_type) >= p*(type).
        """
        return p_attack >= self.threshold_for(attack_type)

    def attacker_attack_probability(self) -> float:
        """
        Attacker's equilibrium probability of attacking (makes defender
        indifferent between ADAPT and WAIT).

        q* = C_adapt / B_attack   (clipped to [0, 1])
        """
        return min(1.0, max(0.0, self.C_adapt / self.B_attack))

    def defender_expected_payoff(self, p_attack: float, adapt: bool) -> float:
        """
        Expected defender payoff given P(attack) and action.
        """
        if adapt:
            return -self.C_adapt
        return p_attack * (-self.C_miss) + (1.0 - p_attack) * 0.0

    def summary(self) -> dict:
        return {
            "C_adapt": self.C_adapt,
            "C_miss": self.C_miss,
            "base_threshold": self.base_threshold(),
            "thresholds_by_type": {
                at: self.threshold_for(at) for at in ALL_ATTACK_TYPES
            },
            "attacker_attack_probability": self.attacker_attack_probability(),
            "rule": "adapt if P(attack_type) >= C_adapt / (C_adapt + C_miss) * type_multiplier",
        }
