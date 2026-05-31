# rubato-detect

A research prototype for detecting and modelling **expressive timing (rubato)**
in symbolic piano performances. It compares a tuned threshold **baseline**
against a **context-aware model** on synthetic score–performance pairs, with a
fully reproducible experiment and honest evaluation.

---

## Project overview

When a pianist performs a score, they continually depart from strict metronomic
timing to shape the music — slowing into phrase endings, pushing and pulling the
beat (rubato), and lengthening important notes. This prototype studies one
narrow, well-defined slice of that phenomenon: deciding, for each note, whether
its timing deviation is an **expressive** gesture (`stretch` / `compress`) or
merely **mechanical** (non-expressive).

## Research problem

> Given a symbolic piano performance aligned to its score, classify each note as
> `stretch`, `compress`, or `mechanical`, where the central difficulty is that
> expressive and mechanical deviations look identical at the single-note level
> and are separable only through local temporal context.

The hypothesis tested is simple and falsifiable: *adding local temporal context
improves expressive-timing detection over a per-note tempo threshold.*

## Why the topic matters

Expressive timing is a core, long-studied problem in Music Information Retrieval
and underpins expressive performance synthesis, music-education feedback tools,
musicological style analysis, and automatic accompaniment systems. Separating
intentional phrasing from incidental unevenness is a prerequisite for all of
them. See [`docs/research_positioning.md`](docs/research_positioning.md).

## Repository structure

```
rubato-detect/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── src/
│   ├── data_generator.py   # synthetic score–performance pairs with ground truth
│   ├── preprocessing.py     # domain feature extraction + piece-level split
│   ├── baseline.py          # tuned threshold classifier (baseline)
│   ├── model.py             # context-aware random forest + temporal smoothing
│   ├── evaluation.py        # metrics: macro-F1, expressive-F1, confusion matrix
│   └── visualization.py     # tempo curves, comparison bars, confusion plots
├── experiments/
│   └── run_experiment.py    # single reproducible entry point
├── docs/
│   ├── methodology.md
│   ├── limitations.md
│   └── research_positioning.md
└── tests/
    └── test_basic.py
```

## Installation

```bash
git clone <your-fork-url> rubato-detect
cd rubato-detect
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```

Python 3.9+ is recommended. Dependencies are lightweight (`numpy`, `pandas`,
`scikit-learn`, `matplotlib`); no deep-learning framework or GPU is required.

## Quick start

Run the full experiment (generates data, fits both methods, evaluates, and
writes figures). It completes in well under a minute on a laptop:

```bash
python experiments/run_experiment.py
```

Optional flags:

```bash
python experiments/run_experiment.py --seed 1 --n-pieces 60 --context-window 7
```

Run the tests:

```bash
python tests/test_basic.py     # plain python, no pytest needed
# or
pytest -q
```

## Methodology summary

- **Data.** A transparent generative simulator builds metric grids, injects
  expressive gestures (ritardandi, rubato bumps) plus mechanical hard-negatives,
  and adds human-like motor noise. Ground-truth labels come from the latent
  generative state. (Synthetic data is used so the pipeline is reproducible and
  ships no copyrighted corpus.)
- **Features.** Domain-motivated: inter-onset-interval tempo estimates,
  score-relative position, beat phase, and centred rolling context statistics.
- **Baseline.** A per-note threshold on log tempo ratio, with threshold and
  polarity fit on the training set (a fair, tuned baseline).
- **Improved model.** A small random forest over the full feature set, including
  context features, plus light per-piece temporal smoothing.
- **Evaluation.** Macro-F1 (primary) and expressive-F1, with per-class F1 and
  confusion matrices; splits are done by piece to avoid leakage.

Full details in [`docs/methodology.md`](docs/methodology.md).

## Example output

A representative run (`--seed 0`, 40 pieces, ~2,800 notes):

```
[baseline_threshold]
  accuracy      : 0.774
  macro_f1      : 0.728
  expressive_f1 : 0.683
  per_class_f1  : mechanical=0.817, stretch=0.738, compress=0.629
  chosen tau    : 0.140
[context_aware_model]
  accuracy      : 0.860
  macro_f1      : 0.812
  expressive_f1 : 0.773
  per_class_f1  : mechanical=0.890, stretch=0.877, compress=0.670

macro-F1 improvement (model - baseline): +0.084
```

Feature importances confirm that the two context features together account for
roughly a third of the model's decision weight, supporting the central claim
that neighbourhood structure drives the improvement.

Artefacts are written to `results/`:
`tempo_curve.png`, `method_comparison.png`, `confusion_matrices.png`,
`metrics.csv`, `results.json`. (Exact numbers vary slightly with `--seed`.)

## Limitations

The data is synthetic and the labels are defined by the generator, so results
measure recovery of the simulator's notion of expression rather than performance
on real recordings. The model assumes a single monophonic onset stream and uses
smoothing rather than a true sequence model, and the measured improvement is
modest. These and others are stated plainly in
[`docs/limitations.md`](docs/limitations.md).

## Future work

Validation on real aligned corpora (Vienna 4x22, ASAP), proper sequence models
(HMM/CRF/recurrent), richer features (dynamics, articulation), polyphony and
voice modelling, and continuous tempo-curve regression. See
[`docs/limitations.md`](docs/limitations.md).

## Disclaimer

This is a **research prototype** intended to demonstrate a reproducible
methodology on one narrow problem. It is not a production system and makes no
claims of real-world deployment, adoption, or impact. All data is synthetic.

## License

MIT — see [`LICENSE`](LICENSE).
