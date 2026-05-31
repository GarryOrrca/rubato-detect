"""
data_generator.py
=================

Generate synthetic *score-performance* pairs for studying expressive timing
(rubato) in symbolic piano music.

Motivation
----------
Real expressive-performance corpora (e.g. the Vienna 4x22 corpus, the ASAP
dataset) align a notated score to one or more human performances. Each note
therefore has a *score onset* (where it should fall under strict, metronomic
timing) and a *performance onset* (where the human actually played it). The gap
between the two encodes expressive timing: ritardando, accelerando, rubato,
agogic accents, and so on.

To keep this prototype fully reproducible and laptop-friendly we *simulate*
such pairs with a controllable generative model rather than shipping a copy of
a copyrighted corpus. The simulator is deliberately transparent: every
expressive event is produced by a named, documented mechanism so that the
ground-truth labels are exact. This lets us evaluate detection methods against
a known answer, which is the whole point of a research prototype.

Generative model (per piece)
-----------------------------
1. A metric grid of `n_beats` beats at a base tempo `bpm`.
2. Each beat is subdivided into a small random number of note onsets.
3. A latent *tempo curve* is built from a baseline tempo plus a sparse set of
   expressive gestures:
       - phrase-final ritardandi (slowing into phrase boundaries),
       - local rubato bumps (a brief stretch then compensation),
       - mechanical (un-modulated) stretches that carry NO expressive intent.
4. Performance onsets are obtained by integrating the inverse tempo curve, then
   corrupted with small Gaussian *motor noise* to mimic human timing jitter.

Ground truth
------------
For every note we record:
    - score_onset_beats : position on the metric grid (in beats)
    - perf_onset_sec    : simulated performed onset (in seconds)
    - local_tempo_bpm   : the latent instantaneous tempo at that note
    - label             : one of {"stretch", "compress", "mechanical"}

`label` is the classification target used throughout the project.

All randomness is controlled by an explicit `seed` for reproducibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np
import pandas as pd

# Label vocabulary shared across the whole project.
LABELS = ("mechanical", "stretch", "compress")


@dataclass
class GenConfig:
    """Configuration for the synthetic generator."""

    n_pieces: int = 40
    n_beats: int = 32
    base_bpm: float = 100.0
    subdiv_choices: tuple = (1, 2, 2, 4)  # weighted toward 2 notes/beat
    # Strength of expressive gestures (relative tempo deviation).
    ritardando_depth: float = 0.30
    rubato_depth: float = 0.22
    # Probability that a given beat hosts an expressive gesture.
    p_rubato_beat: float = 0.18
    p_mechanical_beat: float = 0.12
    # Human motor noise (std, in seconds) added to onsets.
    motor_noise_sec: float = 0.012
    # A note is "expressive" if |relative tempo deviation| exceeds this.
    deviation_threshold: float = 0.06
    seed: int = 0


@dataclass
class Piece:
    """A single generated score-performance pair."""

    piece_id: int
    notes: pd.DataFrame  # columns described in module docstring
    tempo_curve: np.ndarray = field(repr=False)  # per-beat latent tempo


def _build_tempo_curve(cfg: GenConfig, rng: np.random.Generator) -> np.ndarray:
    """Construct a per-beat latent tempo curve in BPM.

    The curve starts flat at ``base_bpm`` and then accumulates a sparse set of
    expressive gestures. Returns an array of length ``n_beats``.
    """
    tempo = np.full(cfg.n_beats, cfg.base_bpm, dtype=float)

    # 1) Phrase-final ritardando: slow down over the last few beats of the
    #    piece and of an interior phrase boundary (a musically natural place).
    boundaries = [cfg.n_beats - 1, cfg.n_beats // 2]
    for b in boundaries:
        span = min(4, b)
        for k in range(span):
            idx = b - k
            # Deeper slowdown closer to the boundary.
            factor = 1.0 - cfg.ritardando_depth * (1.0 - k / max(span, 1))
            tempo[idx] *= factor

    # 2) Local rubato bumps: a transient speed-up then slow-down (or vice
    #    versa) over two adjacent beats, which roughly conserves overall time.
    for b in range(1, cfg.n_beats - 1):
        if rng.random() < cfg.p_rubato_beat:
            sign = 1.0 if rng.random() < 0.5 else -1.0
            tempo[b] *= 1.0 + sign * cfg.rubato_depth
            tempo[b + 1] *= 1.0 - sign * cfg.rubato_depth * 0.8

    return tempo


def _beat_seconds_from_tempo(tempo_curve: np.ndarray) -> np.ndarray:
    """Convert a per-beat BPM curve to the *duration in seconds* of each beat."""
    return 60.0 / tempo_curve


def _classify_deviation(rel_dev: float, threshold: float) -> str:
    """Map a relative tempo deviation to a class label."""
    if rel_dev > threshold:
        return "stretch"  # slower than baseline -> notes spread out in time
    if rel_dev < -threshold:
        return "compress"  # faster than baseline -> notes pulled together
    return "mechanical"


def generate_piece(cfg: GenConfig, piece_id: int, rng: np.random.Generator) -> Piece:
    """Generate one score-performance pair as a :class:`Piece`."""
    tempo_curve = _build_tempo_curve(cfg, rng)
    beat_secs = _beat_seconds_from_tempo(tempo_curve)
    # Performed time at the start of each beat = cumulative beat durations.
    beat_start_sec = np.concatenate([[0.0], np.cumsum(beat_secs)[:-1]])

    rows = []
    for beat in range(cfg.n_beats):
        subdiv = int(rng.choice(cfg.subdiv_choices))
        local_bpm = tempo_curve[beat]
        rel_dev = (cfg.base_bpm - local_bpm) / cfg.base_bpm  # >0 means slower

        # Inject some purely "mechanical" stretches: timing that deviates from
        # baseline tempo but is, by construction, NOT an expressive gesture.
        # These are the hard negatives a naive detector will trip on.
        is_mechanical_beat = rng.random() < cfg.p_mechanical_beat
        if is_mechanical_beat:
            label = "mechanical"
        else:
            label = _classify_deviation(rel_dev, cfg.deviation_threshold)

        for s in range(subdiv):
            frac = s / subdiv
            score_onset_beats = beat + frac
            # Performed onset: position within the (possibly stretched) beat.
            perf_onset = beat_start_sec[beat] + frac * beat_secs[beat]
            perf_onset += rng.normal(0.0, cfg.motor_noise_sec)
            rows.append(
                dict(
                    piece_id=piece_id,
                    beat=beat,
                    score_onset_beats=score_onset_beats,
                    perf_onset_sec=perf_onset,
                    local_tempo_bpm=local_bpm,
                    rel_tempo_dev=rel_dev,
                    label=label,
                )
            )

    notes = pd.DataFrame(rows).sort_values("perf_onset_sec").reset_index(drop=True)
    # Guard against noise reordering onsets: keep monotonic performance time.
    notes["perf_onset_sec"] = np.maximum.accumulate(notes["perf_onset_sec"].values)
    return Piece(piece_id=piece_id, notes=notes, tempo_curve=tempo_curve)


def generate_dataset(cfg: GenConfig | None = None) -> pd.DataFrame:
    """Generate a full dataset of `n_pieces` and return one tidy DataFrame.

    Returns
    -------
    pandas.DataFrame
        Concatenated notes across all pieces, with the columns documented in
        the module docstring plus ``piece_id``.
    """
    cfg = cfg or GenConfig()
    rng = np.random.default_rng(cfg.seed)
    frames = [generate_piece(cfg, pid, rng).notes for pid in range(cfg.n_pieces)]
    data = pd.concat(frames, ignore_index=True)
    return data


if __name__ == "__main__":
    # Smoke test: generate and summarise a small dataset.
    cfg = GenConfig(n_pieces=5, seed=1)
    df = generate_dataset(cfg)
    print(f"Generated {len(df)} notes across {df.piece_id.nunique()} pieces.")
    print("\nLabel distribution:")
    print(df["label"].value_counts())
    print("\nSample:")
    print(df.head(8).to_string(index=False))
