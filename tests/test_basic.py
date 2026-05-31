"""
test_basic.py
=============

Lightweight tests that double as documentation of expected behaviour. Run with:

    pytest -q            # if pytest is installed
    python tests/test_basic.py   # plain-python fallback (no pytest required)

The tests assert three things:
    1. The generator produces well-formed, label-complete data.
    2. The feature pipeline yields finite, NaN-free features.
    3. The context-aware model is at least as good as the baseline on macro-F1
       under a fixed seed (the central research claim of the prototype).
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, "src"))

import numpy as np  # noqa: E402

from data_generator import GenConfig, generate_dataset, LABELS  # noqa: E402
from preprocessing import (  # noqa: E402
    build_features,
    piece_level_split,
    FEATURE_COLUMNS,
)
from baseline import ThresholdBaseline  # noqa: E402
from model import ContextAwareModel  # noqa: E402
from evaluation import evaluate  # noqa: E402


def test_generator_wellformed():
    df = generate_dataset(GenConfig(n_pieces=8, seed=11))
    assert len(df) > 0
    assert set(df["label"].unique()).issubset(set(LABELS))
    # Performance onsets must be non-decreasing within each piece.
    for _, g in df.groupby("piece_id"):
        o = g.sort_values("perf_onset_sec")["perf_onset_sec"].values
        assert np.all(np.diff(o) >= -1e-9)
    print("ok: generator well-formed")


def test_features_no_nan():
    df = generate_dataset(GenConfig(n_pieces=8, seed=12))
    feats = build_features(df)
    assert not feats[FEATURE_COLUMNS].isna().any().any()
    assert np.isfinite(feats[FEATURE_COLUMNS].values).all()
    print("ok: features finite and NaN-free")


def test_model_beats_or_matches_baseline():
    feats = build_features(generate_dataset(GenConfig(n_pieces=40, seed=13)))
    train, test = piece_level_split(feats, seed=13)

    base = ThresholdBaseline().fit(train)
    model = ContextAwareModel(seed=13).fit(train)

    base_f1 = evaluate(test["label"], base.predict(test))["macro_f1"]
    model_f1 = evaluate(test["label"], model.predict(test))["macro_f1"]

    # The improved model should not underperform the baseline (allow tiny
    # tolerance for numerical noise).
    assert model_f1 >= base_f1 - 1e-6, (model_f1, base_f1)
    print(f"ok: model macro-F1 {model_f1:.3f} >= baseline {base_f1:.3f}")


def _run_all():
    test_generator_wellformed()
    test_features_no_nan()
    test_model_beats_or_matches_baseline()
    print("\nAll tests passed.")


if __name__ == "__main__":
    _run_all()
