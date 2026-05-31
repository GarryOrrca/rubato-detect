"""
evaluation.py
=============

Evaluation utilities for the expressive-timing classification task.

We report metrics appropriate for an imbalanced multi-class problem where the
"mechanical" class dominates:

    - accuracy            : overall fraction correct (reported but de-emphasised)
    - macro_f1            : unweighted mean F1 across classes (primary metric)
    - per_class_f1        : F1 for each of {mechanical, stretch, compress}
    - expressive_f1       : macro F1 over only the expressive classes
                            (stretch, compress) -- the quantity we most care
                            about, since detecting expression is the goal
    - confusion           : confusion matrix (DataFrame, labelled)

Macro-F1 and expressive-F1 are the headline numbers because raw accuracy is
misleading when one class is common.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from data_generator import LABELS

EXPRESSIVE = ("stretch", "compress")


def evaluate(y_true, y_pred) -> Dict[str, object]:
    """Compute the metric bundle for one set of predictions."""
    y_true = np.asarray(y_true, dtype=object)
    y_pred = np.asarray(y_pred, dtype=object)

    per_class = f1_score(
        y_true, y_pred, average=None, labels=list(LABELS), zero_division=0
    )
    per_class_f1 = {lab: float(v) for lab, v in zip(LABELS, per_class)}

    expressive_f1 = float(
        f1_score(
            y_true, y_pred, average="macro", labels=list(EXPRESSIVE),
            zero_division=0,
        )
    )

    cm = confusion_matrix(y_true, y_pred, labels=list(LABELS))
    cm_df = pd.DataFrame(cm, index=[f"true_{l}" for l in LABELS],
                         columns=[f"pred_{l}" for l in LABELS])

    return dict(
        accuracy=float(accuracy_score(y_true, y_pred)),
        macro_f1=float(f1_score(y_true, y_pred, average="macro",
                                labels=list(LABELS), zero_division=0)),
        per_class_f1=per_class_f1,
        expressive_f1=expressive_f1,
        confusion=cm_df,
    )


def summarise(name: str, metrics: Dict[str, object]) -> str:
    """Return a compact human-readable summary string for a method."""
    pcf = metrics["per_class_f1"]
    lines = [
        f"[{name}]",
        f"  accuracy      : {metrics['accuracy']:.3f}",
        f"  macro_f1      : {metrics['macro_f1']:.3f}",
        f"  expressive_f1 : {metrics['expressive_f1']:.3f}",
        "  per_class_f1  : "
        + ", ".join(f"{k}={v:.3f}" for k, v in pcf.items()),
    ]
    return "\n".join(lines)


def compare(results: Dict[str, Dict[str, object]]) -> pd.DataFrame:
    """Build a tidy comparison table across methods."""
    rows = []
    for name, m in results.items():
        row = dict(
            method=name,
            accuracy=m["accuracy"],
            macro_f1=m["macro_f1"],
            expressive_f1=m["expressive_f1"],
        )
        row.update({f"f1_{k}": v for k, v in m["per_class_f1"].items()})
        rows.append(row)
    return pd.DataFrame(rows).set_index("method").round(4)


if __name__ == "__main__":
    # Tiny self-check.
    yt = ["mechanical", "stretch", "compress", "stretch", "mechanical"]
    yp = ["mechanical", "stretch", "mechanical", "stretch", "mechanical"]
    m = evaluate(yt, yp)
    print(summarise("demo", m))
