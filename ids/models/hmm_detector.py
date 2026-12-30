"""
Multi-type Gaussian Hidden Markov Model for DDoS detection and classification.

Replaces the binary BENIGN/ATTACK detector with a 6-state HMM that classifies
traffic into:

    BENIGN               - normal background traffic
    PROBING              - reconnaissance / low-volume attack precursors
    ATTACK_VOLUMETRIC    - UDP / ICMP flood (bandwidth saturation)
    ATTACK_PROTOCOL      - SYN / ACK flood (connection table exhaustion)
    ATTACK_APPLICATION   - HTTP / Slowloris (low-and-slow, application layer)
    ATTACK_REFLECTION    - DNS / NTP / SSDP amplification (spoofed source)

Each hidden state emits observations from a Gaussian with diagonal covariance.
The forward algorithm returns P(hidden_state | observation_sequence) per batch,
giving a principled probability distribution over attack types instead of a hard
binary threshold.

Math:
    pi    : initial state distribution, shape (n_states,)
    A     : transition matrix, shape (n_states, n_states)
    mu[k] : mean vector for state k, shape (n_features,)
    cov[k]: diagonal covariance for state k, shape (n_features,)

Uses only numpy so it runs without scikit-learn/river at inference time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np

State = Literal[
    "BENIGN",
    "PROBING",
    "ATTACK_VOLUMETRIC",
    "ATTACK_PROTOCOL",
    "ATTACK_APPLICATION",
    "ATTACK_REFLECTION",
]

STATES: list[State] = [
    "BENIGN",
    "PROBING",
    "ATTACK_VOLUMETRIC",
    "ATTACK_PROTOCOL",
    "ATTACK_APPLICATION",
    "ATTACK_REFLECTION",
]
N_STATES = len(STATES)

# State index constants
BENIGN_IDX: int = 0
PROBING_IDX: int = 1
ATTACK_VOLUMETRIC_IDX: int = 2
ATTACK_PROTOCOL_IDX: int = 3
ATTACK_APPLICATION_IDX: int = 4
ATTACK_REFLECTION_IDX: int = 5

ATTACK_STATE_IDXS: list[int] = [
    ATTACK_VOLUMETRIC_IDX,
    ATTACK_PROTOCOL_IDX,
    ATTACK_APPLICATION_IDX,
    ATTACK_REFLECTION_IDX,
]

ATTACK_NAMES: list[str] = [
    "ATTACK_VOLUMETRIC",
    "ATTACK_PROTOCOL",
    "ATTACK_APPLICATION",
    "ATTACK_REFLECTION",
]

# Default transition matrix: rows = from-state, cols = to-state
# Diagonal is sticky (states persist), off-diagonal allows attack-type switching
# and transitions back to BENIGN / PROBING when the attack subsides.
DEFAULT_TRANSITION: np.ndarray = np.array([
    # BENIGN       PROBING    VOLUMETRIC  PROTOCOL   APPLICATION  REFLECTION
    [0.85,  0.05,  0.04,      0.03,       0.02,      0.01],      # BENIGN
    [0.15,  0.60,  0.10,      0.08,       0.05,      0.02],      # PROBING
    [0.10,  0.05,  0.70,      0.05,       0.05,      0.05],      # VOLUMETRIC
    [0.10,  0.05,  0.05,      0.70,       0.05,      0.05],      # PROTOCOL
    [0.10,  0.05,  0.05,      0.05,       0.70,       0.05],      # APPLICATION
    [0.10,  0.05,  0.05,      0.05,       0.05,       0.70],      # REFLECTION
])

DEFAULT_PI: np.ndarray = np.array([0.85, 0.08, 0.03, 0.02, 0.01, 0.01])


@dataclass
class GaussianHMM:
    """
    Multi-state Gaussian HMM with diagonal covariance per state.

    Parameters
    ----------
    n_states : int
        Fixed at 6: BENIGN, PROBING, 4 attack types.
    n_features : int
        Dimensionality of observation vectors (expected 20 after ExtraTrees).
    pi : np.ndarray
        Initial state distribution.
    A : np.ndarray
        Transition matrix.
    means : np.ndarray
        State means, shape (n_states, n_features).
    covariances : np.ndarray
        Diagonal covariances, shape (n_states, n_features).
    fitted : bool
        Whether parameters have been set from data.
    feature_names : list[str] | None
        Optional names for the 20 features, used for explainability reports.
    """

    n_states: int = N_STATES
    n_features: int = 0
    pi: np.ndarray = field(default_factory=lambda: DEFAULT_PI.copy())
    A: np.ndarray = field(default_factory=lambda: DEFAULT_TRANSITION.copy())
    means: np.ndarray = field(default_factory=lambda: np.zeros((N_STATES, 0)))
    covariances: np.ndarray = field(default_factory=lambda: np.zeros((N_STATES, 0)))
    fitted: bool = False
    feature_names: Optional[list[str]] = None
    # States that have seen data. The others can never be predicted.
    trained: np.ndarray = field(default_factory=lambda: np.ones(N_STATES, dtype=bool))

    def __post_init__(self) -> None:
        if self.n_features > 0 and not self.fitted:
            self._init_parameters()

    def _init_parameters(self) -> None:
        """Initialize means/covariances if not provided."""
        if self.means.shape[1] != self.n_features:
            self.means = np.zeros((self.n_states, self.n_features))
        if self.covariances.shape[1] != self.n_features:
            self.covariances = np.ones((self.n_states, self.n_features))

    def _gaussian_log_prob(self, x: np.ndarray, mean: np.ndarray, var: np.ndarray) -> float:
        """Log probability of x under N(mean, diag(var))."""
        var = np.maximum(var, 1e-6)
        diff = x - mean
        return float(-0.5 * (
            np.sum(np.log(2.0 * math.pi * var))
            + np.sum(diff * diff / var)
        ))

    def _emission_log_probs(self, X: np.ndarray,
                            features: Optional[np.ndarray] = None) -> np.ndarray:
        """Log emission probabilities: shape (n_samples, n_states)."""
        n_samples = X.shape[0]
        log_b = np.full((n_samples, self.n_states), -np.inf)
        cols = slice(None) if features is None else features
        for k in np.flatnonzero(self.trained):
            for i in range(n_samples):
                log_b[i, k] = self._gaussian_log_prob(
                    X[i], self.means[k][cols], self.covariances[k][cols])
        return log_b

    def fit(self, X: np.ndarray, labels: Optional[np.ndarray] = None,
            feature_names: Optional[list[str]] = None) -> "GaussianHMM":
        """
        Fit HMM parameters.

        If ``labels`` (per-sample state labels) are provided, uses supervised
        MLE estimates. Label values must be state indices in {0..5}.

        If ``labels`` is None, uses unsupervised initialization:
        - BENIGN at global data mean
        - PROBING at +1 std
        - Each ATTACK type at +2, +3, +4, +5 std along feature directions
          (domain-agnostic spread; replace with labeled data for production)

        Parameters
        ----------
        X : np.ndarray
            Training observations, shape (n_samples, n_features).
        labels : np.ndarray | None
            Optional state labels per sample, values in {0,1,2,3,4,5}.
        feature_names : list[str] | None
            Names of the 20 features for explainability.
        """
        X = np.asarray(X, dtype=float)
        self.n_features = X.shape[1]
        self.feature_names = feature_names
        self._init_parameters()
        self.trained = np.ones(self.n_states, dtype=bool)

        if labels is not None:
            labels = np.asarray(labels)
            self.trained = np.array([np.any(labels == k)
                                     for k in range(self.n_states)])
            self.pi = np.zeros(self.n_states)
            for k in range(self.n_states):
                mask = labels == k
                if np.any(mask):
                    self.means[k] = X[mask].mean(axis=0)
                    self.covariances[k] = X[mask].var(axis=0) + 1e-6
                    self.pi[k] = np.mean(labels == k)
            # Transition counts from label sequence
            trans_counts = np.zeros((self.n_states, self.n_states))
            for t in range(len(labels) - 1):
                trans_counts[labels[t], labels[t + 1]] += 1
            row_sums = trans_counts.sum(axis=1, keepdims=True)
            self.A = np.divide(trans_counts, row_sums,
                               out=np.full_like(trans_counts, 1.0 / self.n_states),
                               where=row_sums > 0)
        else:
            # Unsupervised init: spread states along high-variance directions
            mean_all = X.mean(axis=0)
            std_all = X.std(axis=0) + 1e-6
            self.means[BENIGN_IDX] = mean_all
            self.means[PROBING_IDX] = mean_all + 1.0 * std_all
            self.means[ATTACK_VOLUMETRIC_IDX] = mean_all + 2.0 * std_all
            self.means[ATTACK_PROTOCOL_IDX] = mean_all + 3.0 * std_all
            self.means[ATTACK_APPLICATION_IDX] = mean_all + 4.0 * std_all
            self.means[ATTACK_REFLECTION_IDX] = mean_all + 5.0 * std_all
            self.covariances[:] = (std_all ** 2) + 1e-6

        self.fitted = True
        return self

    def partial_fit(self, X: np.ndarray, labels: np.ndarray,
                    rate: float = 0.5) -> "GaussianHMM":
        """Move each state present in ``labels`` toward this batch's statistics.

        ``rate`` is the weight of the new batch (0 keeps the old model, 1
        replaces it). Variance includes the shift between old and new means.
        """
        X = np.asarray(X, dtype=float)
        labels = np.asarray(labels)
        for k in np.unique(labels):
            rows = X[labels == k]
            mean, var = rows.mean(axis=0), rows.var(axis=0) + 1e-6
            if not self.trained[k]:
                self.means[k], self.covariances[k] = mean, var
                self.trained[k] = True
                continue
            blended = (1 - rate) * self.means[k] + rate * mean
            self.covariances[k] = (
                (1 - rate) * (self.covariances[k] + (self.means[k] - blended) ** 2)
                + rate * (var + (mean - blended) ** 2))
            self.means[k] = blended
        return self

    def forward(self, X: np.ndarray,
                features: Optional[np.ndarray] = None) -> tuple[np.ndarray, float]:
        """
        Forward algorithm.

        Returns
        -------
        alpha : np.ndarray
            Normalized forward probabilities, shape (n_samples, n_states).
            alpha[t, k] = P(s_t = k | x_1..x_t) (approximately, after scaling).
        log_likelihood : float
            Log P(X) under the model.
        """
        if not self.fitted:
            raise RuntimeError("HMM not fitted. Call fit() first.")
        X = np.asarray(X, dtype=float)
        n_samples = X.shape[0]
        log_b = self._emission_log_probs(X, features)

        alpha = np.zeros((n_samples, self.n_states))
        log_likelihood = 0.0

        for t in range(n_samples):
            # alpha_t[j] ∝ sum_i alpha_{t-1}[i] * A[i,j] * b_j(x_t)
            prior = self.pi if t == 0 else alpha[t - 1] @ self.A
            # Work in log space and rescale by the largest term, so that a
            # sample far from every state cannot underflow all states to zero.
            with np.errstate(divide="ignore"):
                log_a = np.log(prior) + log_b[t]
            peak = log_a.max()
            scaled = np.exp(log_a - peak)
            total = scaled.sum()
            alpha[t] = scaled / total
            log_likelihood += float(peak + np.log(total))

        return alpha, log_likelihood

    def viterbi(self, X: np.ndarray,
                features: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Viterbi decoding: most likely hidden state sequence.

        Returns
        -------
        path : np.ndarray
            State indices, shape (n_samples,).
        """
        if not self.fitted:
            raise RuntimeError("HMM not fitted. Call fit() first.")
        X = np.asarray(X, dtype=float)
        n_samples = X.shape[0]
        log_b = self._emission_log_probs(X, features)

        delta = np.zeros((n_samples, self.n_states))
        psi = np.zeros((n_samples, self.n_states), dtype=int)

        delta[0] = np.log(self.pi + 1e-12) + log_b[0]

        for t in range(1, n_samples):
            for j in range(self.n_states):
                trans_scores = delta[t - 1] + np.log(self.A[:, j] + 1e-12)
                psi[t, j] = int(np.argmax(trans_scores))
                delta[t, j] = trans_scores[psi[t, j]] + log_b[t, j]

        path = np.zeros(n_samples, dtype=int)
        path[-1] = int(np.argmax(delta[-1]))
        for t in range(n_samples - 2, -1, -1):
            path[t] = psi[t + 1, path[t + 1]]
        return path

    def state_probabilities(self, X: np.ndarray) -> np.ndarray:
        """
        P(hidden_state | observations) per sample.

        Returns
        -------
        probs : np.ndarray
            Shape (n_samples, n_states), rows sum to 1.
        """
        alpha, _ = self.forward(X)
        return alpha

    def attack_type_probabilities(self, X: np.ndarray) -> np.ndarray:
        """
        P(attack_type | observations) aggregated per attack type.

        Returns
        -------
        probs : np.ndarray
            Shape (n_samples, 4): [VOLUMETRIC, PROTOCOL, APPLICATION, REFLECTION]
        """
        alpha, _ = self.forward(X)
        return alpha[:, ATTACK_STATE_IDXS]

    def total_attack_probability(self, X: np.ndarray) -> np.ndarray:
        """
        P(any ATTACK state | observations) per sample.

        Returns
        -------
        probs : np.ndarray
            Shape (n_samples,), values in [0, 1].
        """
        alpha, _ = self.forward(X)
        return alpha[:, ATTACK_STATE_IDXS].sum(axis=1)

    def predict_states(self, X: np.ndarray) -> np.ndarray:
        """Most likely hidden state per sample (Viterbi)."""
        return self.viterbi(X)

    def predict_labels(self, X: np.ndarray) -> np.ndarray:
        """
        Binary DDoS vs BENIGN prediction per sample.

        Returns 1 if the most likely state is any ATTACK type, else 0.
        """
        path = self.viterbi(X)
        return np.isin(path, ATTACK_STATE_IDXS).astype(int)

    def predict_attack_types(self, X: np.ndarray) -> np.ndarray:
        """
        Predicted attack type per sample.

        Returns state index; -1 if predicted state is BENIGN or PROBING.
        """
        path = self.viterbi(X)
        result = np.full(len(path), -1, dtype=int)
        for idx in ATTACK_STATE_IDXS:
            result[path == idx] = idx
        return result

    def state_names(self, path: np.ndarray) -> list[State]:
        """Convert state index array to state name list."""
        return [STATES[int(i)] for i in path]

    def attack_type_names(self, path: np.ndarray) -> list[Optional[str]]:
        """Convert state index array to attack type name list (None for non-attack)."""
        idx_to_name = {
            ATTACK_VOLUMETRIC_IDX: "ATTACK_VOLUMETRIC",
            ATTACK_PROTOCOL_IDX: "ATTACK_PROTOCOL",
            ATTACK_APPLICATION_IDX: "ATTACK_APPLICATION",
            ATTACK_REFLECTION_IDX: "ATTACK_REFLECTION",
        }
        return [idx_to_name.get(int(i), None) for i in path]

    def explain_drift(self, X: np.ndarray, reference: Optional[np.ndarray] = None) -> dict:
        """
        Explain which features drive the separation between BENIGN and each
        attack type. Returns per-attack-type feature contribution scores.

        Uses |mu_attack - mu_benign| / std_benign as a standardized effect size.
        Higher values mean the feature is more discriminative for that attack type.
        """
        if not self.fitted:
            raise RuntimeError("HMM not fitted. Call fit() first.")
        if reference is None:
            reference = self.means[BENIGN_IDX]

        benign_std = np.maximum(self.covariances[BENIGN_IDX], 1e-6)
        explanations: dict[str, dict[str, float]] = {}

        names = self.feature_names or [f"f{i}" for i in range(self.n_features)]

        for idx in ATTACK_STATE_IDXS:
            name = STATES[idx]
            effect = np.abs(self.means[idx] - reference) / benign_std
            explanations[name] = {
                names[i]: float(effect[i]) for i in range(len(names))
            }
        return explanations

    def adapt_transition_matrix(self, observed_transitions: np.ndarray,
                                learning_rate: float = 0.05) -> None:
        """
        Online update of the transition matrix from observed state transitions.

        Moves A toward the empirical transition frequencies observed in the
        most recent batch, letting the HMM track changes in attacker behavior
        (e.g., switching from volumetric to application-layer floods).

        Parameters
        ----------
        observed_transitions : np.ndarray
            Shape (n_states, n_states) matrix of observed transition counts.
        learning_rate : float
            Step size for the online update (0 = no change, 1 = full replace).
        """
        observed_transitions = np.asarray(observed_transitions, dtype=float)
        row_sums = observed_transitions.sum(axis=1, keepdims=True)
        empirical = np.divide(observed_transitions, row_sums,
                              out=np.full_like(observed_transitions,
                                               1.0 / self.n_states),
                              where=row_sums > 0)
        self.A = (1.0 - learning_rate) * self.A + learning_rate * empirical
        # Re-normalize rows
        row_sums = self.A.sum(axis=1, keepdims=True)
        self.A = np.divide(self.A, row_sums,
                           out=np.full_like(self.A, 1.0 / self.n_states),
                           where=row_sums > 0)

    @classmethod
    def from_pretrained(cls, n_features: int) -> "GaussianHMM":
        """Construct an untrained HMM with default parameters."""
        return cls(n_features=n_features, pi=DEFAULT_PI.copy(),
                   A=DEFAULT_TRANSITION.copy())
