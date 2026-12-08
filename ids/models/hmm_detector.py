"""
Gaussian Hidden Markov Model for DDoS state detection.

Replaces the point-anomaly River logistic regression with a stateful model
that treats network traffic as a Markov process over hidden states:

    BENIGN   -> normal background traffic
    PROBING  -> reconnaissance / low-volume attack precursors
    ATTACK   -> active DDoS flood

Each state emits observations (feature vectors) from a Gaussian distribution.
The forward algorithm computes P(hidden_state | observation_sequence), giving
a principled probability of being under attack rather than a hard threshold
on a single batch.

Math:
    pi    : initial state distribution, shape (n_states,)
    A     : transition matrix, shape (n_states, n_states), A[i,j] = P(s_t=j | s_{t-1}=i)
    mu[k] : mean vector for state k, shape (n_features,)
    cov[k]: diagonal covariance for state k, shape (n_features,)

Uses only numpy so it runs without scikit-learn/river at inference time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

State = Literal["BENIGN", "PROBING", "ATTACK"]

STATES: list[State] = ["BENIGN", "PROBING", "ATTACK"]
N_STATES = len(STATES)

BENIGN: State = "BENIGN"
PROBING: State = "PROBING"
ATTACK: State = "ATTACK"

# Default transition matrix: sticky states, rare transitions
# Rows = from-state, Cols = to-state
DEFAULT_TRANSITION = np.array([
    [0.95, 0.04, 0.01],   # BENIGN  -> BENIGN, PROBING, ATTACK
    [0.10, 0.80, 0.10],   # PROBING -> BENIGN, PROBING, ATTACK
    [0.05, 0.10, 0.85],   # ATTACK  -> BENIGN, PROBING, ATTACK
])

DEFAULT_PI = np.array([0.90, 0.08, 0.02])  # start mostly benign


@dataclass
class GaussianHMM:
    """
    Gaussian HMM with diagonal covariance per state.

    Parameters
    ----------
    n_states : int
        Number of hidden states (fixed at 3: BENIGN, PROBING, ATTACK).
    n_features : int
        Dimensionality of observation vectors.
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
    """

    n_states: int = N_STATES
    n_features: int = 0
    pi: np.ndarray = field(default_factory=lambda: DEFAULT_PI.copy())
    A: np.ndarray = field(default_factory=lambda: DEFAULT_TRANSITION.copy())
    means: np.ndarray = field(default_factory=lambda: np.zeros((N_STATES, 0)))
    covariances: np.ndarray = field(default_factory=lambda: np.zeros((N_STATES, 0)))
    fitted: bool = False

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
        var = np.maximum(var, 1e-6)  # avoid singularity
        diff = x - mean
        return float(-0.5 * (
            np.sum(np.log(2.0 * math.pi * var))
            + np.sum(diff * diff / var)
        ))

    def _emission_log_probs(self, X: np.ndarray) -> np.ndarray:
        """Log emission probabilities: shape (n_samples, n_states)."""
        n_samples = X.shape[0]
        log_b = np.zeros((n_samples, self.n_states))
        for k in range(self.n_states):
            for i in range(n_samples):
                log_b[i, k] = self._gaussian_log_prob(X[i], self.means[k], self.covariances[k])
        return log_b

    def fit(self, X: np.ndarray, labels: np.ndarray | None = None) -> "GaussianHMM":
        """
        Fit HMM parameters.

        If ``labels`` (per-sample state labels) are provided, uses supervised
        MLE estimates. Otherwise falls back to moment-based initialization
        (state means spread along the first principal direction of the data).

        Parameters
        ----------
        X : np.ndarray
            Training observations, shape (n_samples, n_features).
        labels : np.ndarray | None
            Optional state labels per sample, values in {0,1,2}.
        """
        X = np.asarray(X, dtype=float)
        self.n_features = X.shape[1]
        self._init_parameters()

        if labels is not None:
            labels = np.asarray(labels)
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
            # Unsupervised init: k-means++ style spread along first PC
            mean_all = X.mean(axis=0)
            std_all = X.std(axis=0) + 1e-6
            # BENIGN near data mean, PROBING shifted +1 std, ATTACK shifted +3 std
            self.means[0] = mean_all
            self.means[1] = mean_all + std_all
            self.means[2] = mean_all + 3.0 * std_all
            self.covariances[:] = (std_all ** 2) + 1e-6

        self.fitted = True
        return self

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, float]:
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
        log_b = self._emission_log_probs(X)

        alpha = np.zeros((n_samples, self.n_states))
        log_likelihood = 0.0

        # t = 0
        alpha[0] = self.pi * np.exp(log_b[0] - log_b[0].max())
        alpha[0] /= alpha[0].sum() + 1e-12

        for t in range(1, n_samples):
            # alpha_t[j] = sum_i alpha_{t-1}[i] * A[i,j] * b_j(x_t)
            prev = alpha[t - 1] @ self.A  # shape (n_states,)
            alpha[t] = prev * np.exp(log_b[t])
            alpha[t] /= alpha[t].sum() + 1e-12

        # log likelihood via scaling factors (approximate)
        log_likelihood = float(np.sum(np.log(alpha.sum(axis=1) + 1e-12)))
        return alpha, log_likelihood

    def viterbi(self, X: np.ndarray) -> np.ndarray:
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
        log_b = self._emission_log_probs(X)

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

    def attack_probability(self, X: np.ndarray) -> np.ndarray:
        """
        P(hidden state = ATTACK | observations) per sample.

        Returns
        -------
        probs : np.ndarray
            Shape (n_samples,), values in [0, 1].
        """
        alpha, _ = self.forward(X)
        return alpha[:, 2]  # ATTACK is index 2

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """
        Anomaly score per sample: P(ATTACK | x).

        Alias for attack_probability for interface clarity.
        """
        return self.attack_probability(X)

    def predict_states(self, X: np.ndarray) -> np.ndarray:
        """Most likely hidden state per sample (Viterbi)."""
        return self.viterbi(X)

    def state_names(self, path: np.ndarray) -> list[State]:
        """Convert state index array to state name list."""
        return [STATES[int(i)] for i in path]

    @classmethod
    def from_pretrained(cls, n_features: int) -> "GaussianHMM":
        """Construct an untrained HMM with default parameters."""
        return cls(n_features=n_features, pi=DEFAULT_PI.copy(),
                   A=DEFAULT_TRANSITION.copy())