#!/usr/bin/env python3
"""Evaluate a DirectionLab universal baseline on a held-out dataset folder.

The model must have been trained without the files in --data-dir.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from train_universal import adapt_frame, infer_source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/universal_v1/heldout_metrics.json"))
    args = parser.parse_args()

    bundle = joblib.load(args.model)
    pipeline = bundle["model"]
    rows = []
    labels = []
    files = []

    for path in sorted(args.data_dir.rglob("*.csv")):
        try:
            frame = pd.read_csv(path, low_memory=False)
            x, y, info = adapt_frame(frame, infer_source(path, args.data_dir))
            rows.append(x)
            labels.append(y)
            files.append({"file": str(path), **info})
            print(f"LOAD {path}: {len(x):,} usable rows")
        except Exception as error:
            print(f"SKIP {path}: {error}")

    if not rows:
        raise RuntimeError("No labeled CSV files could be adapted for evaluation")

    x = pd.concat(rows, ignore_index=True)
    y = np.concatenate(labels)
    scores = pipeline.predict_proba(x)[:, 1]
    predictions = (scores >= 0.5).astype(np.int64)

    metrics = {
        "model": str(args.model),
        "heldout_data_dir": str(args.data_dir),
        "rows": int(len(y)),
        "roc_auc": float(roc_auc_score(y, scores)) if len(np.unique(y)) == 2 else None,
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(y, predictions).tolist(),
        "classification_report": classification_report(y, predictions, zero_division=0),
        "files": files,
        "warning": "This result is meaningful as held-out evaluation only if the model was trained without this data directory.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"SAVED: {args.output}")


if __name__ == "__main__":
    main()
