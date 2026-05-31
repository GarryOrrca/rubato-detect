"""
baseline.py
===========

Baseline method for expressive-timing classification.

The baseline embodies the simplest reasonable hypothesis a practitioner would
try first: *a note is expressive if and only if its instantaneous tempo
deviates enough from the piece's reference tempo.* It looks at each note in
isolation through a single feature, ``log_tempo_ratio``, and applies two
symmetric thresholds:

    log_tempo_ratio >  +tau  -> high-tempo class
    log_tempo_ratio <  -tau  -> low-tempo class
    otherwise               -> "mechanical"

Both the threshold ``tau`` *and* the polarity (which sign of deviation maps to
``stretch`` vs ``compress``) are *fit* on the training set by scanning a small
grid and keeping the configuration that maximises macro-F1. Learning the
polarity is important: the tempo estimated from inter-onset intervals is
referenced to the piece median, so the sign that corresponds to an expressive
stretch is not known a priori. Fitting it makes this a fair, tuned baseline
rather than a straw man.

Its known weakness — which motivates the improved model in :mod:`model` — is
that it cannot distinguish *expressive* tempo deviation from *mechanical*
(non-expressive) deviation, because both look identical at the single-note
level. Only neighbourhood context disambiguates them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


class ThresholdBaseline:
    """A tuned, per-note symmetric-threshold classifier."""

    def __init__(self, tau_grid: np.ndarray | None = None):
        # Candidate thresholds on |log tempo ratio|.
        self.tau_grid = (
            tau_grid if tau_grid is not None else np.linspace(0.01, 0.40, 40)
        )
        self.tau_: float | None = None
        # +1: positive log_tempo_ratio -> "stretch"; -1: the reverse mapping.
        self.polarity_: int | None = None

    def _predict_with(self, x: np.ndarray, tau: float, polarity: int) -> np.ndarray:
        high = "stretch" if polarity == 1 else "compress"
        low = "compress" if polarity == 1 else "stretch"
        out = np.full(x.shape[0], "mechanical", dtype=object)
        out[x > tau] = high
        out[x < -tau] = low
        return out

    def fit(self, train: pd.DataFrame) -> "ThresholdBaseline":
        """Select ``tau`` and polarity by maximising macro-F1 on the train split."""
        x = train["log_tempo_ratio"].values
        y = train["label"].values
        labels = list({*y})
        best = (-1.0, self.tau_grid[0], 1)
        for polarity in (1, -1):
            for tau in self.tau_grid:
                pred = self._predict_with(x, tau, polarity)
                f1 = f1_score(y, pred, average="macro", labels=labels)
                if f1 > best[0]:
                    best = (f1, tau, polarity)
        _, self.tau_, self.polarity_ = best
        self.tau_ = float(self.tau_)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.tau_ is None or self.polarity_ is None:
            raise RuntimeError("Call fit() before predict().")
        return self._predict_with(
            df["log_tempo_ratio"].values, self.tau_, self.polarity_
        )


if __name__ == "__main__":
    from data_generator import GenConfig, generate_dataset
    from preprocessing import build_features, piece_level_split

    feats = build_features(generate_dataset(GenConfig(seed=3)))
    train, test = piece_level_split(feats, seed=3)
    clf = ThresholdBaseline().fit(train)
    pred = clf.predict(test)
    print(f"Chosen tau = {clf.tau_:.3f}")
    print(
        "Test macro-F1:",
        round(f1_score(test["label"], pred, average="macro"), 3),
    )
