#!/usr/bin/env python3
"""Train a first DirectionLab universal flow detector.

This is a conservative tabular baseline, not the final causal TCN. It accepts
CSV files from multiple folders, maps common column names into one canonical
one-way feature schema, removes obvious leakage columns, balances sources, and
writes a joblib model bundle plus JSON/CSV reports.

Expected layout:
    data/universal/nfv3/*.csv
    data/universal/cicids2017/*.csv
    data/universal/unsw_nb15/*.csv
    data/universal/ugr16/*.csv

Example:
    python train_universal.py --data-dir data/universal --output-dir reports/universal_v1
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


CANONICAL_NUMERIC = [
    "duration_s",
    "bytes",
    "packets",
    "bytes_per_s",
    "packets_per_s",
    "src_port",
    "dst_port",
    "iat_mean_s",
    "iat_std_s",
]
CANONICAL_CATEGORICAL = ["transport_protocol"]
CANONICAL_FEATURES = CANONICAL_NUMERIC + CANONICAL_CATEGORICAL

LABEL_ALIASES = {
    "label", "labels", "label_binary", "class", "class_label", "attack",
    "attack_cat", "attack_category", "category", "target", "is_attack",
}

# A feature is allowed only when it describes the observed forward record.
FORBIDDEN_TOKENS = (
    "reverse", "rev_", "bidir", "bidirectional", "backward", "payload",
    "future", "session_total", "total_backward", "fwd_bwd", "flow_id",
    "src_ip", "dst_ip", "source_ip", "destination_ip", "timestamp", "time",
)

ALIASES = {
    "duration_s": (
        "duration_s", "flow_duration_s", "flow_duration", "flow_duration_milliseconds",
        "flw_duration", "dur", "duration", "flow_duration_ms",
    ),
    "bytes": (
        "fwd_pkt_len_total", "tot_len_fwd_pkts", "totlen_fwd_pkts",
        "total_length_of_fwd_packets", "src_to_dst_bytes", "orig_bytes",
        "bytes", "total_bytes", "src_to_dst_second_bytes", "src_to_dst_avg_throughput",
    ),
    "packets": (
        "fwd_pkt_total", "total_fwd_packets", "tot_fwd_pkts",
        "src_to_dst_packets", "orig_pkts", "packets", "total_packets",
    ),
    "src_port": (
        "src_port", "sport", "source_port", "srcport",
    ),
    "dst_port": (
        "dst_port", "dport", "destination_port", "dstport",
    ),
    "transport_protocol": (
        "transport_protocol", "protocol", "proto", "ip_protocol",
    ),
    "iat_mean_s": (
        "iat_mean_s", "mean_iat", "flow_iat_mean", "src_to_dst_iat_avg",
        "flw_iat_mean", "fwd_iat_mean", "average_packet_inter_arrival_time",
    ),
    "iat_std_s": (
        "iat_std_s", "std_iat", "flow_iat_std", "src_to_dst_iat_stddev",
        "flw_iat_std", "fwd_iat_std", "std_packet_inter_arrival_time",
    ),
}


def norm(name: object) -> str:
    text = str(name).replace("\ufeff", "").strip().lower()
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", text)).strip("_")


def is_forbidden(name: str) -> bool:
    lowered = norm(name)
    return any(token in lowered for token in FORBIDDEN_TOKENS)


def choose_column(columns: Iterable[str], aliases: Iterable[str]) -> str | None:
    mapping = {norm(column): column for column in columns}
    for alias in aliases:
        if norm(alias) in mapping and not is_forbidden(mapping[norm(alias)]):
            return mapping[norm(alias)]
    return None


def find_label_column(frame: pd.DataFrame) -> str | None:
    mapping = {norm(column): column for column in frame.columns}
    for alias in LABEL_ALIASES:
        if alias in mapping:
            return mapping[alias]
    candidates = [column for column in frame.columns if norm(column).startswith("label_")]
    return candidates[0] if len(candidates) == 1 else None


def normalize_label(value: object) -> int | None:
    if pd.isna(value):
        return None
    label = norm(value)
    if not label or label in {"nan", "none", "null", "unknown", "undefined"}:
        return None
    if label in {"benign", "normal", "normal_traffic", "non_attack", "nonattack", "clean", "0", "false"}:
        return 0
    return 1


def infer_source(path: Path, data_dir: Path) -> str:
    relative = path.relative_to(data_dir)
    if len(relative.parts) > 1:
        return norm(relative.parts[0]) or "unknown"
    return norm(path.stem.split("_")[0]) or "unknown"


def adapt_frame(frame: pd.DataFrame, source: str) -> tuple[pd.DataFrame, np.ndarray, dict]:
    label_column = find_label_column(frame)
    if label_column is None:
        raise ValueError("no recognized label column")

    labels = frame[label_column].map(normalize_label)
    valid = labels.notna()
    if not valid.any():
        raise ValueError("label column contains no usable labels")

    result = pd.DataFrame(index=frame.index)
    missing = []
    # Derived rates are calculated below and must not be looked up as raw
    # source columns. Looking them up here caused the original trainer to
    # raise KeyError('bytes_per_s') on every dataset.
    raw_numeric_features = (
        "duration_s", "bytes", "packets", "src_port", "dst_port",
        "iat_mean_s", "iat_std_s",
    )
    for feature in raw_numeric_features:
        source_column = choose_column(frame.columns, ALIASES[feature])
        if source_column is None:
            missing.append(feature)
            result[feature] = 0.0
        else:
            values = pd.to_numeric(frame[source_column], errors="coerce")
            # Convert common millisecond fields to seconds.
            if feature == "duration_s" and "millisecond" in norm(source_column):
                values = values / 1000.0
            result[feature] = values.replace([np.inf, -np.inf], np.nan).clip(lower=0)

    # NFv3 exposes packet-size buckets instead of a single packet count.
    if "packets" in missing:
        packet_bucket_columns = [
            column for column in frame.columns
            if norm(column).startswith("num_pkts_") and not is_forbidden(column)
        ]
        if packet_bucket_columns:
            result["packets"] = frame[packet_bucket_columns].apply(
                pd.to_numeric, errors="coerce"
            ).sum(axis=1, min_count=1)
            missing.remove("packets")

    protocol_column = choose_column(frame.columns, ALIASES["transport_protocol"])
    if protocol_column is None:
        result["transport_protocol"] = "unknown"
        missing.append("transport_protocol")
    else:
        result["transport_protocol"] = frame[protocol_column].astype("string").fillna("unknown").str.lower()

    duration = result["duration_s"].fillna(0).clip(lower=0)
    safe_duration = duration.where(duration > 0, 1.0)
    result["bytes_per_s"] = (result["bytes"].fillna(0) / safe_duration).clip(lower=0)
    result["packets_per_s"] = (result["packets"].fillna(0) / safe_duration).clip(lower=0)
    result = result[CANONICAL_FEATURES].replace([np.inf, -np.inf], np.nan)
    result = result.loc[valid]
    y = labels.loc[valid].astype(np.int64).to_numpy()

    metadata = {
        "source": source,
        "rows_input": int(len(frame)),
        "rows_used": int(len(result)),
        "label_column": label_column,
        "missing_canonical_inputs_filled": missing,
        "forbidden_columns_ignored": [column for column in frame.columns if is_forbidden(column)],
    }
    return result.reset_index(drop=True), y, metadata


def load_datasets(data_dir: Path) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, list[dict]]:
    all_x, all_y, source_rows, metadata = [], [], [], []
    paths = sorted(data_dir.rglob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"No CSV files found below {data_dir}")

    for path in paths:
        source = infer_source(path, data_dir)
        try:
            frame = pd.read_csv(path, low_memory=False)
            x, y, info = adapt_frame(frame, source)
        except Exception as error:
            print(f"SKIP {path}: {error}")
            continue
        x["__source"] = source
        all_x.append(x)
        all_y.append(y)
        source_rows.append(pd.DataFrame({"source": source, "label": y}))
        info["file"] = str(path)
        metadata.append(info)
        print(f"LOAD {path}: {len(x):,} usable rows, source={source}")

    if not all_x:
        raise RuntimeError("No labeled CSV could be adapted")
    combined = pd.concat(all_x, ignore_index=True)
    y = np.concatenate(all_y)
    sources = combined.pop("__source")
    return combined, y, pd.DataFrame({"source": sources, "label": y}), metadata


def balance_sources(x: pd.DataFrame, y: np.ndarray, source_frame: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Downsample each source to the smallest source size."""
    counts = source_frame["source"].value_counts()
    target = int(counts.min())
    rng = np.random.default_rng(seed)
    selected = []
    for source in counts.index:
        indices = np.flatnonzero(source_frame["source"].to_numpy() == source)
        selected.extend(rng.choice(indices, size=target, replace=False).tolist())
    selected = np.array(sorted(selected), dtype=np.int64)
    return x.iloc[selected].reset_index(drop=True), y[selected], source_frame.iloc[selected].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/universal"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/universal_v1"))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-balance", action="store_true")
    args = parser.parse_args()

    np.random.seed(args.seed)
    x, y, source_frame, metadata = load_datasets(args.data_dir)
    if not args.no_balance:
        x, y, source_frame = balance_sources(x, y, source_frame, args.seed)

    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric_pipe, CANONICAL_NUMERIC),
        ("categorical", categorical_pipe, CANONICAL_CATEGORICAL),
    ])
    model = HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.08,
        max_leaf_nodes=31,
        random_state=args.seed,
    )
    pipeline = Pipeline([("preprocess", preprocess), ("model", model)])

    indices = np.arange(len(x))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=y,
    )
    pipeline.fit(x.iloc[train_idx], y[train_idx])
    scores = pipeline.predict_proba(x.iloc[test_idx])[:, 1]
    predictions = (scores >= 0.5).astype(np.int64)

    metrics = {
        "rows": int(len(x)),
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "sources": sorted(source_frame["source"].unique().tolist()),
        "features": CANONICAL_FEATURES,
        "positive_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y[test_idx], scores)) if len(np.unique(y[test_idx])) == 2 else None,
        "f1": float(f1_score(y[test_idx], predictions, zero_division=0)),
        "precision": float(precision_score(y[test_idx], predictions, zero_division=0)),
        "recall": float(recall_score(y[test_idx], predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(y[test_idx], predictions).tolist(),
        "classification_report": classification_report(y[test_idx], predictions, zero_division=0),
        "warning": "This is a random baseline split. Use cross-host and leave-one-dataset-out tests before claiming universal generalization.",
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": pipeline,
        "model_name": "directionlab-universal-baseline-v1",
        "features": CANONICAL_FEATURES,
        "numeric_features": CANONICAL_NUMERIC,
        "categorical_features": CANONICAL_CATEGORICAL,
        "forbidden_tokens": FORBIDDEN_TOKENS,
        "metrics": metrics,
        "seed": args.seed,
    }
    joblib.dump(bundle, args.output_dir / "model.joblib")
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (args.output_dir / "dataset_manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    source_frame.groupby(["source", "label"]).size().unstack(fill_value=0).to_csv(args.output_dir / "source_label_counts.csv")
    (args.output_dir / "feature_schema.json").write_text(json.dumps({
        "features": CANONICAL_FEATURES,
        "numeric_features": CANONICAL_NUMERIC,
        "categorical_features": CANONICAL_CATEGORICAL,
        "direction_safe": True,
        "future_leakage_allowed": False,
        "forbidden_tokens": FORBIDDEN_TOKENS,
    }, indent=2), encoding="utf-8")

    print(json.dumps(metrics, indent=2))
    print(f"\nSAVED: {args.output_dir / 'model.joblib'}")


if __name__ == "__main__":
    main()
