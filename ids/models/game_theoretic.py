"""
Game-theoretic adaptation threshold.

Replaces the hardcoded "persist >= 3 alarms" drift gate with a threshold
derived from a defender–attacker payoff game.

Game setup
----------
Defender chooses:  ADAPT   (rebuild model, cost C_adapt)
                   WAIT    (keep current model, risk missed detection)
Attacker chooses: ATTACK  (launch DDoS, benefit B_attack if undetected)
                   EVADE   (stay low, no benefit, avoids detection)

Payoff matrix (defender payoff, attacker payoff):
                 Attacker: ATTACK      EVADE
Defender ADAPT:  (-C_adapt,  -C_attack)  (-C_adapt, 0)
Defender WAIT:   (-C_miss,   B_attack)   (0,         0)

Where:
  C_adapt   = cost of rebuilding/adapting the model (false-alarm cost)
  C_miss    = cost of missing a real attack (missed-detection cost)
  B_attack  = attacker benefit from a successful undetected attack
  C_attack  = attacker cost of launching an attack that gets detected

The defender's optimal mixed strategy makes the attacker indifferent between
ATTACK and EVADE. Solving gives the adaptation probability threshold p*:
    p* = C_adapt / (C_adapt + C_miss)

When the HMM's P(ATTACK | observations) exceeds p*, the defender adapts.
This replaces "3 consecutive alarms" with a principled, cost-aware threshold.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GameTheoreticThreshold:
    """
    Computes the Nash-equilibrium adaptation probability threshold.

    Parameters
    ----------
    C_adapt : float
        Cost to the defender of adapting (false-alarm / rebuild cost).
    C_miss : float
        Cost to the defender of missing a real attack.
    B_attack : float
        Attacker benefit from a successful undetected attack.
    C_attack : float
        Attacker cost of a detected attack.
    """

    C_adapt: float = 1.0
    C_miss: float = 10.0
    B_attack: float = 5.0
    C_attack: float = 2.0

    def __post_init__(self) -> None:
        if self.C_adapt <= 0 or self.C_miss <= 0:
            raise ValueError("C_adapt and C_must must be positive")

    @property
    def adaptation_threshold(self) -> float:
        """
        p* = C_adapt / (C_adapt + C_miss)

        Adapt when P(ATTACK | observations) >= p*.
        """
        return self.C_adapt / (self.C_adapt + self.C_miss)

    @property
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

        Parameters
        ----------
        p_attack : float
            P(ATTACK state) from the HMM.
        adapt : bool
            Whether the defender adapts.
        """
        if adapt:
            return -self.C_adapt
        # WAIT: payoff depends on whether attack is actually happening
        return p_attack * (-self.C_miss) + (1.0 - p_attack) * 0.0

    def should_adapt(self, p_attack: float) -> bool:
        """
        Return True if the defender should adapt given P(ATTACK).

        Decision rule: adapt when expected payoff of ADAPT >= WAIT,
        i.e. p_attack >= p*.
        """
        return p_attack >= self.adaptation_threshold

    def summary(self) -> dict:
        return {
            "C_adapt": self.C_adapt,
            "C_miss": self.C_miss,
            "adaptation_threshold": self.adaptation_threshold,
            "attacker_attack_probability": self.attacker_attack_probability,
            "rule": "adapt if P(ATTACK) >= C_adapt / (C_adapt + C_miss)",
        }