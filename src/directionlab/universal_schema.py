"""Automatic schema mapping for unseen network-flow CSVs.

The mapper is dataset-name independent and strictly unidirectional.

Forward/source-direction fields are used for bytes and packets. Backward
traffic fields are never combined with forward traffic fields.

Required numeric features:
    duration_s
    bytes
    packets

Transport protocol is optional because some compatible datasets, including
CIC-IDS2017 exports, do not contain a protocol column. When unavailable, the
explicit categorical value "unknown" is used.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from train_universal import (
    ALIASES,
    CANONICAL_FEATURES,
    is_forbidden,
    norm,
)


REQUIRED_FEATURES = (
    "duration_s",
    "bytes",
    "packets",
)

OPTIONAL_FEATURES = tuple(
    feature
    for feature in CANONICAL_FEATURES
    if feature not in REQUIRED_FEATURES
)


FORWARD_ONLY_ALIASES: dict[str, tuple[str, ...]] = {
    "duration_s": (
        "duration_s",
        "flow_duration",
        "flw_duration",
        "Flow Duration",
    ),
    "bytes": (
        "bytes",
        "fwd_pkt_len_total",
        "Total Length of Fwd Packets",
        "Src Bytes",
        "source_bytes",
    ),
    "packets": (
        "packets",
        "fwd_pkt_total",
        "Total Fwd Packets",
        "Src Packets",
        "source_packets",
    ),
    "bytes_per_s": (
        "bytes_per_s",
        "flw_bytes_s",
        "Flow Bytes/s",
        "Src Bytes/s",
    ),
    "packets_per_s": (
        "packets_per_s",
        "flw_pkts_s",
        "Flow Packets/s",
        "Src Packets/s",
    ),
    "src_port": (
        "src_port",
        "Src Port",
        "Source Port",
    ),
    "dst_port": (
        "dst_port",
        "Dst Port",
        "Destination Port",
    ),
    "transport_protocol": (
        "transport_protocol",
        "protocol",
        "Protocol",
    ),
    "iat_mean_s": (
        "iat_mean_s",
        "flw_iat_mean",
        "Flow IAT Mean",
    ),
    "iat_std_s": (
        "iat_std_s",
        "flw_iat_std",
        "Flow IAT Std",
    ),
}


FORBIDDEN_FORWARD_ALIASES = {
    norm(value)
    for value in (
        "bwd_pkt_total",
        "bwd_pkt_len_total",
        "Total Backward Packets",
        "Total Length of Bwd Packets",
        "Backward Packets",
        "Backward Bytes",
        "bwd_bytes",
        "bwd_packets",
    )
}


@dataclass(frozen=True)
class SchemaReport:
    ready_for_inference: bool
    mapping: dict[str, str]
    missing_required: tuple[str, ...]
    missing_optional: tuple[str, ...]
    forbidden_columns: tuple[str, ...]
    unit_notes: tuple[str, ...]

    def as_dict(self) -> dict:
        return asdict(self)


def _column_names(columns: Iterable[str]) -> list[str]:
    return [str(column) for column in columns]


def _combined_aliases(feature: str) -> tuple[str, ...]:
    aliases: list[str] = []

    for source in (
        ALIASES.get(feature, ()),
        FORWARD_ONLY_ALIASES.get(feature, ()),
    ):
        for alias in source:
            alias = str(alias)
            if alias not in aliases:
                aliases.append(alias)

    return tuple(aliases)


def _normalised_columns(columns: Iterable[str]) -> dict[str, str]:
    result: dict[str, str] = {}

    for column in _column_names(columns):
        result.setdefault(norm(column), column)

    return result


def _find_alias(
    feature: str,
    normalized_columns: Mapping[str, str],
) -> str | None:
    for alias in _combined_aliases(feature):
        alias_normalized = norm(alias)

        if alias_normalized in FORBIDDEN_FORWARD_ALIASES:
            continue

        if alias_normalized not in normalized_columns:
            continue

        original = normalized_columns[alias_normalized]

        if is_forbidden(original):
            continue

        if norm(original) in FORBIDDEN_FORWARD_ALIASES:
            continue

        return original

    return None


def _unit_note_for(
    feature: str,
    source_column: str,
) -> str | None:
    source = norm(source_column)

    microsecond_columns = {
        "duration_s": {
            norm("flw_duration"),
            norm("Flow Duration"),
        },
        "iat_mean_s": {
            norm("flw_iat_mean"),
            norm("Flow IAT Mean"),
        },
        "iat_std_s": {
            norm("flw_iat_std"),
            norm("Flow IAT Std"),
        },
    }

    if source in microsecond_columns.get(feature, set()):
        return f"{source_column}: microseconds converted to seconds"

    return None


def inspect_schema(
    data: pd.DataFrame | Iterable[str],
) -> SchemaReport:
    """Inspect a DataFrame or iterable of column names."""
    if isinstance(data, pd.DataFrame):
        columns = _column_names(data.columns)
    else:
        columns = _column_names(data)

    normalized_columns = _normalised_columns(columns)

    mapping: dict[str, str] = {}
    unit_notes: list[str] = []

    for feature in CANONICAL_FEATURES:
        source_column = _find_alias(
            feature,
            normalized_columns,
        )

        if source_column is None:
            continue

        mapping[feature] = source_column

        note = _unit_note_for(feature, source_column)
        if note is not None:
            unit_notes.append(note)

    missing_required = tuple(
        feature
        for feature in REQUIRED_FEATURES
        if feature not in mapping
    )

    missing_optional = tuple(
        feature
        for feature in OPTIONAL_FEATURES
        if feature not in mapping
    )

    forbidden_columns = tuple(
        column
        for column in columns
        if (
            is_forbidden(column)
            or norm(column) in FORBIDDEN_FORWARD_ALIASES
        )
    )

    return SchemaReport(
        ready_for_inference=not missing_required,
        mapping=mapping,
        missing_required=missing_required,
        missing_optional=missing_optional,
        forbidden_columns=forbidden_columns,
        unit_notes=tuple(dict.fromkeys(unit_notes)),
    )


def _numeric_series(
    frame: pd.DataFrame,
    column: str,
) -> pd.Series:
    return pd.to_numeric(
        frame[column],
        errors="coerce",
    )


def map_dataframe(
    frame: pd.DataFrame,
    *,
    reject_missing_required: bool = True,
) -> tuple[pd.DataFrame, SchemaReport]:
    """Build canonical strict-forward features from an input DataFrame.

    Required numeric features are never filled with zero. A file missing one
    of those features is rejected.
    """
    report = inspect_schema(frame)

    if reject_missing_required and not report.ready_for_inference:
        missing = ", ".join(report.missing_required)

        raise ValueError(
            "Missing required canonical features: "
            f"{missing}. The file was rejected; required numeric "
            "features were not silently filled."
        )

    output = pd.DataFrame(index=frame.index)

    for feature in CANONICAL_FEATURES:
        source_column = report.mapping.get(feature)

        if source_column is None:
            output[feature] = np.nan
            continue

        if feature == "transport_protocol":
            output[feature] = (
                frame[source_column]
                .astype("string")
                .fillna("unknown")
            )
            continue

        values = _numeric_series(
            frame,
            source_column,
        )

        unit_note = _unit_note_for(
            feature,
            source_column,
        )

        if unit_note is not None:
            values = values / 1_000_000.0

        output[feature] = values

    # CIC-IDS and other compatible datasets may not contain a protocol field.
    # Use an explicit categorical value, not numeric zero.
    if "transport_protocol" not in output.columns:
        output["transport_protocol"] = "unknown"
    else:
        output["transport_protocol"] = (
            output["transport_protocol"]
            .astype("string")
            .fillna("unknown")
        )

    # Derive rates only from forward bytes/packets and duration.
    if "bytes_per_s" not in report.mapping:
        duration = output["duration_s"].replace(0, np.nan)
        output["bytes_per_s"] = (
            output["bytes"] / duration
        )

    if "packets_per_s" not in report.mapping:
        duration = output["duration_s"].replace(0, np.nan)
        output["packets_per_s"] = (
            output["packets"] / duration
        )

    # Some CIC-IDS rows have zero duration or already contain infinite
    # rate values. Never pass infinity to scikit-learn.
    output = output.replace([np.inf, -np.inf], np.nan)

    return output, report


def build_canonical_features(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, SchemaReport]:
    """Compatibility function used by universal_predict.py."""
    return map_dataframe(
        frame,
        reject_missing_required=True,
    )


def map_to_canonical(
    frame: pd.DataFrame,
    *,
    reject_missing_required: bool = True,
) -> tuple[pd.DataFrame, SchemaReport]:
    """Compatibility alias."""
    return map_dataframe(
        frame,
        reject_missing_required=reject_missing_required,
    )


def canonicalize_dataframe(
    frame: pd.DataFrame,
    *,
    reject_missing_required: bool = True,
) -> tuple[pd.DataFrame, SchemaReport]:
    """Compatibility alias."""
    return map_dataframe(
        frame,
        reject_missing_required=reject_missing_required,
    )
