"""
preprocessing.py
================

Turn raw score-performance note tables (from :mod:`data_generator`, or in
principle from a real aligned corpus) into per-note feature vectors suitable
for both the baseline and the improved model.

The features are intentionally domain-motivated rather than generic. They are
the quantities a musicologist or MIR researcher would reach for when reasoning
about expressive timing:

    ioi_perf          : inter-onset interval to the next note, in seconds
    ioi_score         : inter-onset interval to the next note, in *beats*
    local_tempo_est   : ioi_score / ioi_perf * 60  (estimated instantaneous BPM)
    tempo_ratio       : local_tempo_est / piece_median_tempo
    log_tempo_ratio   : log of tempo_ratio (symmetric around 0)
    beat_phase        : position within the beat in [0, 1)
    score_position    : normalised position within the piece in [0, 1]
    context_mean      : windowed mean of log_tempo_ratio (local smoothing)
    context_std       : windowed std of log_tempo_ratio (local variability)

`context_mean`/`context_std` are what let the *improved* model reason about
neighbourhood structure, which the per-note baseline cannot. They are the
methodological heart of the prototype.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "log_tempo_ratio",
    "tempo_ratio",
    "beat_phase",
    "score_position",
    "context_mean",
    "context_std",
]

# Subset used by the baseline: it sees only the single-note tempo deviation.
BASELINE_FEATURE_COLUMNS = ["log_tempo_ratio"]


def _per_piece_features(piece: pd.DataFrame, context_window: int) -> pd.DataFrame:
    """Compute features for the notes of a single piece (already onset-sorted)."""
    piece = piece.sort_values("perf_onset_sec").reset_index(drop=True).copy()

    # Inter-onset intervals (performance seconds and score beats).
    ioi_perf = piece["perf_onset_sec"].diff().shift(-1)
    ioi_score = piece["score_onset_beats"].diff().shift(-1)

    # Estimate instantaneous tempo (BPM) = beats per second * 60.
    # Guard against zero/near-zero IOIs from coincident onsets.
    safe_perf = ioi_perf.replace(0, np.nan)
    local_tempo = (ioi_score / safe_perf) * 60.0
    local_tempo = local_tempo.replace([np.inf, -np.inf], np.nan)

    # Median tempo of the piece is a robust per-piece reference.
    median_tempo = np.nanmedian(local_tempo.values)
    if not np.isfinite(median_tempo) or median_tempo <= 0:
        median_tempo = 100.0

    tempo_ratio = local_tempo / median_tempo
    tempo_ratio = tempo_ratio.fillna(1.0).clip(0.2, 5.0)
    log_tempo_ratio = np.log(tempo_ratio)

    beat_phase = piece["score_onset_beats"].values % 1.0
    span = piece["score_onset_beats"].max() - piece["score_onset_beats"].min()
    span = span if span > 0 else 1.0
    score_position = (
        piece["score_onset_beats"].values - piece["score_onset_beats"].min()
    ) / span

    # Local context: rolling statistics centred on each note.
    s = pd.Series(log_tempo_ratio.values)
    context_mean = s.rolling(context_window, center=True, min_periods=1).mean()
    context_std = (
        s.rolling(context_window, center=True, min_periods=1).std().fillna(0.0)
    )

    out = pd.DataFrame(
        dict(
            piece_id=piece["piece_id"].values,
            log_tempo_ratio=log_tempo_ratio.values,
            tempo_ratio=tempo_ratio.values,
            beat_phase=beat_phase,
            score_position=score_position,
            context_mean=context_mean.values,
            context_std=context_std.values,
            label=piece["label"].values,
        )
    )
    return out


def build_features(
    notes: pd.DataFrame, context_window: int = 5
) -> pd.DataFrame:
    """Build the per-note feature table for an entire dataset.

    Parameters
    ----------
    notes : DataFrame
        Output of :func:`data_generator.generate_dataset`.
    context_window : int
        Width (in notes) of the centred rolling window for context features.

    Returns
    -------
    DataFrame with :data:`FEATURE_COLUMNS`, ``piece_id`` and ``label``.
    """
    frames = [
        _per_piece_features(g, context_window)
        for _, g in notes.groupby("piece_id", sort=True)
    ]
    feats = pd.concat(frames, ignore_index=True)
    # Final safety net: no NaNs should reach the models.
    feats[FEATURE_COLUMNS] = feats[FEATURE_COLUMNS].fillna(0.0)
    return feats


def piece_level_split(
    feats: pd.DataFrame, test_frac: float = 0.3, seed: int = 0
):
    """Split into train/test *by piece* to avoid leakage across notes.

    Splitting at the note level would let near-identical neighbouring notes from
    the same piece appear in both train and test, inflating scores. We split
    whole pieces instead.
    """
    rng = np.random.default_rng(seed)
    pieces = np.array(sorted(feats["piece_id"].unique()))
    rng.shuffle(pieces)
    n_test = max(1, int(len(pieces) * test_frac))
    test_pieces = set(pieces[:n_test].tolist())

    test_mask = feats["piece_id"].isin(test_pieces)
    train = feats[~test_mask].reset_index(drop=True)
    test = feats[test_mask].reset_index(drop=True)
    return train, test


if __name__ == "__main__":
    from data_generator import GenConfig, generate_dataset

    df = generate_dataset(GenConfig(n_pieces=6, seed=2))
    feats = build_features(df)
    print(feats[FEATURE_COLUMNS + ["label"]].head(10).to_string(index=False))
    print("\nShape:", feats.shape)
