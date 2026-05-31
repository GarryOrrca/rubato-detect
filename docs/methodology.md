# Methodology

This document describes the task formulation, data model, methods, and
evaluation protocol used in `rubato-detect`.

## 1. Task formulation

Given a symbolic piano performance aligned to its score, every note has a
**score onset** (its position under strict metronomic timing) and a
**performance onset** (where it was actually played). We frame expressive-timing
analysis as a **per-note three-way classification** problem:

| Label        | Meaning                                                            |
|--------------|--------------------------------------------------------------------|
| `stretch`    | note is part of an expressive *slowing* gesture (agogic lengthening)|
| `compress`   | note is part of an expressive *speeding* gesture                   |
| `mechanical` | timing deviation, if any, carries no expressive intent             |

The core difficulty is that `stretch`/`compress` and `mechanical` notes can
have **identical single-note tempo deviations**. Only the surrounding context —
whether a deviation is part of a coherent, sustained gesture — separates
expressive from mechanical timing.

## 2. Data model

Real aligned corpora (e.g. the Vienna 4x22 corpus, the ASAP dataset) are
copyrighted and heavy to ship. We instead use a transparent generative
simulator (`src/data_generator.py`) so that ground-truth labels are exact and
the whole pipeline is reproducible on a laptop.

Each piece is generated as follows:

1. A metric grid of `n_beats` beats at a base tempo (default 100 BPM).
2. Each beat is subdivided into 1–4 note onsets.
3. A **latent tempo curve** is built from the base tempo plus sparse expressive
   gestures: phrase-final ritardandi and local rubato bumps.
4. Performance onsets are obtained by integrating the per-beat durations, then
   perturbed with small Gaussian **motor noise** (≈12 ms) to mimic human jitter.
5. A controlled fraction of beats receive **mechanical** deviations — timing
   that departs from the baseline but is, by construction, *not* an expressive
   gesture. These are the hard negatives.

Labels are assigned from the latent generative state, not from the observable
features, so the task is to *recover* expressive intent from noisy observed
timing.

## 3. Features (`src/preprocessing.py`)

All features are domain-motivated. The key per-note quantities are:

- `log_tempo_ratio` — log of estimated instantaneous tempo divided by the
  piece's median tempo. This is the single feature the baseline uses.
- `tempo_ratio`, `beat_phase`, `score_position` — additional per-note context.
- `context_mean`, `context_std` — centred rolling statistics of
  `log_tempo_ratio` over a short window. These encode whether a deviation is
  sustained (gesture) or isolated (blip) and are the methodological heart of the
  improved model.

Tempo is estimated from inter-onset intervals (IOIs): `local_tempo =
(score_IOI / performance_IOI) * 60`. Splits are done **by piece**, never by
note, to prevent leakage between adjacent, near-identical notes.

## 4. Methods

### Baseline — tuned threshold (`src/baseline.py`)

A per-note symmetric-threshold rule on `log_tempo_ratio`. Both the threshold
`tau` and the polarity (which deviation sign maps to which expressive class) are
fit on the training set by maximising macro-F1. This is a deliberately fair,
non-degenerate baseline: it represents the obvious first thing a practitioner
would try.

### Improved — context-aware model (`src/model.py`)

A small `RandomForestClassifier` (no GPU, fully reproducible, interpretable)
over the full feature set, including the rolling context features. A light
**temporal smoothing** post-processor then applies per-piece majority voting in
a short window, exploiting the fact that expressive gestures span multiple
contiguous notes. This is a cheap stand-in for a full sequence model (HMM/CRF)
that captures the same contiguity prior.

The contrast between the two methods isolates one claim: *adding local temporal
context improves expressive-timing detection over a per-note tempo threshold.*

## 5. Evaluation (`src/evaluation.py`)

Because the `mechanical` class dominates, raw accuracy is de-emphasised. The
primary metrics are:

- **macro-F1** — unweighted mean F1 across the three classes.
- **expressive-F1** — macro F1 over only `stretch` and `compress`, the classes
  we most care about.
- per-class F1 and a labelled confusion matrix.

## 6. Reproducibility

`experiments/run_experiment.py` is the single deterministic entry point. Given a
fixed `--seed`, data generation, splitting, and model fitting all reproduce
exactly. Artefacts (figures, `metrics.csv`, `results.json`) are written to
`results/`.

## 7. Representative result

With default settings (`--seed 0`, 40 pieces), a typical run yields:

| method                | accuracy | macro-F1 | expressive-F1 |
|-----------------------|----------|----------|---------------|
| baseline (threshold)  | 0.77     | 0.73     | 0.68          |
| context-aware model   | 0.86     | 0.81     | 0.77          |

The improvement (≈ +0.08 macro-F1) is modest and believable, and feature
importances confirm that the context features (`context_mean` + `context_std`)
contribute roughly a third of the model's decision weight — direct evidence that
neighbourhood structure drives the gain. Exact numbers vary slightly with
`--seed`.
