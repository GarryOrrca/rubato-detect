"""
model.py
========

Improved method: a *context-aware* classifier for expressive-timing labels.

Key idea
--------
Single-note tempo deviation is ambiguous: a slow note may be an expressive
agogic stretch or merely a mechanical irregularity. What disambiguates them is
*local context* — whether the deviation is part of a coherent, sustained
gesture (expressive) or an isolated blip (mechanical). The improved model
therefore:

1. Uses the full domain feature set from :mod:`preprocessing`, including the
   rolling ``context_mean`` and ``context_std`` features, instead of a single
   per-note value.
2. Wraps a small, laptop-friendly :class:`~sklearn.ensemble.RandomForestClassifier`
   (a deliberate choice over deep nets: fast, reproducible, interpretable via
   feature importances, no GPU).
3. Applies an optional light **temporal smoothing** post-processor: because
   expressive gestures are contiguous in time, we discourage single-note label
   flips with a majority vote over a short window. This is a cheap stand-in for
   a full sequence model (HMM/CRF) and captures the same intuition.

The contrast with the baseline isolates a single research claim: *adding local
temporal context improves expressive-timing detection over a per-note tempo
threshold.*
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from preprocessing import FEATURE_COLUMNS


class ContextAwareModel:
    """Random forest over domain features + optional temporal smoothing."""

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int | None = 8,
        smoothing_window: int = 3,
        seed: int = 0,
    ):
        self.smoothing_window = smoothing_window
        self.clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )

    def fit(self, train: pd.DataFrame) -> "ContextAwareModel":
        self.clf.fit(train[FEATURE_COLUMNS].values, train["label"].values)
        return self

    def _smooth_piece(self, labels: np.ndarray) -> np.ndarray:
        """Majority-vote smoothing within a centred window, per piece.

        Expressive gestures span several notes, so isolated single-note labels
        surrounded by a different label are likely spurious and are replaced by
        the local majority.
        """
        w = self.smoothing_window
        if w <= 1:
            return labels
        n = len(labels)
        out = labels.copy()
        half = w // 2
        for i in range(n):
            lo, hi = max(0, i - half), min(n, i + half + 1)
            window = labels[lo:hi]
            vals, counts = np.unique(window, return_counts=True)
            out[i] = vals[np.argmax(counts)]
        return out

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        raw = self.clf.predict(df[FEATURE_COLUMNS].values).astype(object)
        if self.smoothing_window <= 1:
            return raw
        # Smooth within each piece independently to respect boundaries.
        out = raw.copy()
        df = df.reset_index(drop=True)
        for pid in df["piece_id"].unique():
            idx = df.index[df["piece_id"] == pid].values
            out[idx] = self._smooth_piece(raw[idx])
        return out

    def feature_importances(self) -> pd.Series:
        """Return feature importances as a labelled, sorted Series."""
        return (
            pd.Series(self.clf.feature_importances_, index=FEATURE_COLUMNS)
            .sort_values(ascending=False)
        )


if __name__ == "__main__":
    from data_generator import GenConfig, generate_dataset
    from preprocessing import build_features, piece_level_split
    from sklearn.metrics import f1_score

    feats = build_features(generate_dataset(GenConfig(seed=4)))
    train, test = piece_level_split(feats, seed=4)
    model = ContextAwareModel(seed=4).fit(train)
    pred = model.predict(test)
    print("Test macro-F1:", round(f1_score(test["label"], pred, average="macro"), 3))
    print("\nFeature importances:")
    print(model.feature_importances().round(3).to_string())
