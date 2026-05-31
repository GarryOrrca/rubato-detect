"""
run_experiment.py
=================

The single reproducible entry point for the prototype. Running this script:

    1. Generates a synthetic score-performance dataset (fixed seed).
    2. Builds domain features and a piece-level train/test split.
    3. Fits the threshold baseline and the context-aware model.
    4. Evaluates both with the metric bundle in :mod:`evaluation`.
    5. Writes figures and a machine-readable results table to ``results/``.
    6. Prints a concise comparison to stdout.

Usage
-----
    python experiments/run_experiment.py
    python experiments/run_experiment.py --seed 1 --n-pieces 60

Everything is deterministic given ``--seed`` so results reproduce exactly.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# Make ``src`` importable whether run from repo root or experiments/.
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, "src"))

import pandas as pd  # noqa: E402

from data_generator import GenConfig, generate_dataset  # noqa: E402
from preprocessing import build_features, piece_level_split  # noqa: E402
from baseline import ThresholdBaseline  # noqa: E402
from model import ContextAwareModel  # noqa: E402
from evaluation import evaluate, summarise, compare  # noqa: E402
from visualization import (  # noqa: E402
    plot_tempo_curve,
    plot_method_comparison,
    plot_confusion_matrices,
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Run the rubato-detect experiment.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-pieces", type=int, default=40)
    p.add_argument("--n-beats", type=int, default=32)
    p.add_argument("--context-window", type=int, default=5)
    p.add_argument("--test-frac", type=float, default=0.3)
    p.add_argument("--results-dir", type=str,
                   default=os.path.join(_ROOT, "results"))
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    os.makedirs(args.results_dir, exist_ok=True)

    # 1) Data
    cfg = GenConfig(n_pieces=args.n_pieces, n_beats=args.n_beats, seed=args.seed)
    notes = generate_dataset(cfg)

    # 2) Features + split
    feats = build_features(notes, context_window=args.context_window)
    train, test = piece_level_split(feats, test_frac=args.test_frac,
                                    seed=args.seed)

    # 3) Fit methods
    baseline = ThresholdBaseline().fit(train)
    model = ContextAwareModel(seed=args.seed).fit(train)

    # 4) Evaluate
    base_pred = baseline.predict(test)
    model_pred = model.predict(test)
    results = {
        "baseline_threshold": evaluate(test["label"], base_pred),
        "context_aware_model": evaluate(test["label"], model_pred),
    }

    # 5) Figures + artefacts
    plot_tempo_curve(notes, piece_id=0,
                     out_path=os.path.join(args.results_dir, "tempo_curve.png"))
    comp = compare(results)
    plot_method_comparison(comp,
                           os.path.join(args.results_dir, "method_comparison.png"))
    plot_confusion_matrices(
        {"baseline": results["baseline_threshold"]["confusion"],
         "context-aware": results["context_aware_model"]["confusion"]},
        os.path.join(args.results_dir, "confusion_matrices.png"),
    )
    comp.to_csv(os.path.join(args.results_dir, "metrics.csv"))

    serialisable = {
        name: {k: v for k, v in m.items() if k != "confusion"}
        for name, m in results.items()
    }
    serialisable["config"] = vars(args)
    serialisable["baseline_tau"] = baseline.tau_
    serialisable["feature_importances"] = (
        model.feature_importances().round(4).to_dict()
    )
    with open(os.path.join(args.results_dir, "results.json"), "w") as f:
        json.dump(serialisable, f, indent=2)

    # 6) Console report
    print("=" * 60)
    print("rubato-detect  |  expressive-timing classification")
    print("=" * 60)
    print(f"pieces={args.n_pieces}  notes={len(feats)}  seed={args.seed}")
    print(f"train notes={len(train)}  test notes={len(test)}")
    print("-" * 60)
    print(summarise("baseline_threshold", results["baseline_threshold"]))
    print(f"  chosen tau    : {baseline.tau_:.3f}")
    print(summarise("context_aware_model", results["context_aware_model"]))
    print("-" * 60)
    delta = (results["context_aware_model"]["macro_f1"]
             - results["baseline_threshold"]["macro_f1"])
    print(f"macro-F1 improvement (model - baseline): {delta:+.3f}")
    print("\nComparison table:")
    print(comp.to_string())
    print(f"\nArtefacts written to: {args.results_dir}/")
    print("  tempo_curve.png, method_comparison.png, "
          "confusion_matrices.png, metrics.csv, results.json")

    return serialisable


if __name__ == "__main__":
    main()
