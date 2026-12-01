"""Explicit model capabilities and dataset-to-model routing.

The registry is intentionally conservative: detecting a dataset family does not
mean that a compatible universal checkpoint exists for it yet.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelRoute:
    key: str
    display_name: str
    dataset_families: tuple[str, ...]
    task: str
    checkpoint: str
    available: bool
    status: str
    limitation: str

    def as_dict(self) -> dict:
        return asdict(self)


def get_model_routes(project_root: Path) -> list[ModelRoute]:
    """Return the supported and planned routes for this checkout."""
    return [
        ModelRoute(
            key="nfv3_causal",
            display_name="NF-UNSW-NB15-v3 causal detector",
            dataset_families=("NF-UNSW-NB15-v3",),
            task="binary threat scoring",
            checkpoint="reports/nfv3_full_cv/fold_01/model.pt",
            available=(project_root / "reports/nfv3_full_cv/fold_01/model.pt").is_file(),
            status="available",
            limitation="Requires the NFv3 feature schema; this is not yet a shared cross-dataset checkpoint.",
        ),
        ModelRoute(
            key="ugr16_anomaly",
            display_name="UGR16 anomaly detector",
            dataset_families=("UGR16 / one-hot encoded flow data",),
            task="unsupervised anomaly scoring",
            checkpoint="reports/ugr16_anomaly/model.joblib",
            available=(project_root / "reports/ugr16_anomaly/model.joblib").is_file(),
            status="available",
            limitation="Anomaly flags are not confirmed attacks and use a separate unsupervised model.",
        ),
        ModelRoute(
            key="universal_shared",
            display_name="Universal shared detector",
            dataset_families=(
                "CIC-IDS2017 / CIC-IDS2018",
                "UNSW-NB15",
                "Unknown / custom CSV",
            ),
            task="binary and multiclass threat scoring",
            checkpoint="reports/universal_v1/model.joblib",
            available=(project_root / "reports/universal_v1/model.joblib").is_file(),
            status="available" if (project_root / "reports/universal_v1/model.joblib").is_file() else "planned",
            limitation="This is the first tabular shared baseline; cross-dataset generalization still requires stricter evaluation.",
        ),
    ]


def route_for_dataset(project_root: Path, dataset_family: str) -> ModelRoute | None:
    """Choose the first available route for a detected dataset family."""
    routes = get_model_routes(project_root)
    for route in routes:
        if dataset_family in route.dataset_families and route.available:
            return route
    return next(
        (route for route in routes if dataset_family in route.dataset_families),
        None,
    )
