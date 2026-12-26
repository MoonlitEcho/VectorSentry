"""Supervised detection baselines that use exactly the information the
generation fingerprint uses: the probe batch, embedded by both encoders.

The fingerprint (phase2.fingerprint) is a kNN vote against the probe
vectors. A fair question is whether any classifier trained on the same
labelled probe vectors does as well, in which case the contribution is the
use of the probe set, not the kNN vote. Two standard answers:

- ProbeLogReg: L2-regularised logistic regression on standardised vectors,
  with the regularisation strength chosen by 5-fold cross-validation on the
  probe set alone (no access to the index's labels).
- ProbeCentroid: nearest-class-centroid (a linear rule through the midpoint
  of the two generation means), the simplest possible "which model wrote
  this vector" test.

Both flag a vector when P(generation B) > 0.5 (centroid: when it is closer
to the B mean), so like the fingerprint they need no contamination ratio.
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _probe_training_set(emb_a: np.ndarray, emb_b: np.ndarray, probe: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.vstack([emb_a[probe], emb_b[probe]]).astype(np.float32)
    y = np.r_[np.zeros(len(probe), dtype=int), np.ones(len(probe), dtype=int)]
    return x, y


@dataclasses.dataclass
class ProbeLogReg:
    model: Any  # fitted sklearn Pipeline(StandardScaler, LogisticRegressionCV)

    @classmethod
    def fit(cls, emb_a: np.ndarray, emb_b: np.ndarray, probe: np.ndarray, seed: int = 0) -> ProbeLogReg:
        x, y = _probe_training_set(emb_a, emb_b, probe)
        folds = int(min(5, len(probe)))
        clf = LogisticRegressionCV(Cs=np.logspace(-3, 3, 13), cv=folds, max_iter=5000, random_state=seed)
        model = make_pipeline(StandardScaler(), clf)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(x, y)
        return cls(model)

    def flag(self, stored: np.ndarray, threshold: float = 0.5, batch_size: int = 50_000) -> tuple[np.ndarray, np.ndarray]:
        stored = np.atleast_2d(stored)
        # In batches: the scaler makes a float64 copy, 1.6 GB for 523k x 384 vectors at once.
        prob = np.concatenate([self.model.predict_proba(np.asarray(stored[i : i + batch_size], dtype=np.float32))[:, 1]
                               for i in range(0, len(stored), batch_size)]) if len(stored) else np.empty(0)
        return prob, prob > threshold


@dataclasses.dataclass
class ProbeCentroid:
    direction: np.ndarray  # mean_B - mean_A
    offset: float

    @classmethod
    def fit(cls, emb_a: np.ndarray, emb_b: np.ndarray, probe: np.ndarray) -> ProbeCentroid:
        mean_a, mean_b = emb_a[probe].mean(axis=0), emb_b[probe].mean(axis=0)
        direction = (mean_b - mean_a).astype(np.float64)
        return cls(direction, float(direction @ (mean_a + mean_b) / 2.0))

    def flag(self, stored: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        margin = np.asarray(stored, dtype=np.float64) @ self.direction - self.offset
        return margin, margin > 0
