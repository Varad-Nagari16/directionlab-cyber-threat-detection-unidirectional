"""Inference for the trained universal baseline on labeled or unlabeled CSVs."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from directionlab.dataset_support import inspect_csv
from directionlab.universal_schema import build_canonical_features


def _features_for_inference(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    """Build canonical features without requiring a label column."""
    features, _ = build_canonical_features(frame)
    return features


def run_universal_prediction(
    input_path: str | Path,
    checkpoint_path: str | Path,
    output_path: str | Path,
) -> dict:
    input_path = Path(input_path)
    checkpoint_path = Path(checkpoint_path)
    output_path = Path(output_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Universal checkpoint not found: {checkpoint_path}")

    frame = pd.read_csv(input_path, low_memory=False)
    if frame.empty:
        raise ValueError("Input CSV contains no rows")

    dataset_info = inspect_csv(input_path)
    features, schema_report = build_canonical_features(frame)
    bundle = joblib.load(checkpoint_path)
    pipeline = bundle["model"]
    scores = pipeline.predict_proba(features)[:, 1].astype(np.float32)
    threshold = float(bundle.get("threshold", 0.5))
    predictions = scores >= threshold

    output = frame.copy()
    output["universal_threat_score"] = scores
    output["universal_prediction"] = np.where(predictions, "ATTACK", "BENIGN")
    output["universal_threshold"] = threshold
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)

    attack_count = int(predictions.sum())
    return {
        "status": "complete",
        "model": bundle.get("model_name", "directionlab-universal-baseline-v1"),
        "rows_scored": int(len(output)),
        "prediction_rows": int(len(output)),
        "feature_count": int(len(bundle.get("features", []))),
        "threshold": threshold,
        "attack_predictions": attack_count,
        "benign_predictions": int(len(output) - attack_count),
        "attack_rate": float(attack_count / len(output)),
        "direction_safe": True,
        "schema_report": schema_report.as_dict(),
        "dataset": dataset_info.get("detected_dataset"),
        "output": str(output_path),
    }
