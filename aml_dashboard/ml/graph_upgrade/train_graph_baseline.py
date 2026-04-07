from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import pandas as pd

try:
    from .graph_upgrade_config import default_graph_upgrade_config
    from .structural_features import build_structural_feature_table
except ImportError:  # pragma: no cover - allows direct script execution
    from graph_upgrade_config import default_graph_upgrade_config
    from structural_features import build_structural_feature_table


@dataclass
class BaselineTrainReport:
    node_count: int
    edge_count: int
    feature_count: int
    note: str

    def to_dict(self) -> Dict:
        return {
            "node_count": self.node_count,
            "edge_count": self.edge_count,
            "feature_count": self.feature_count,
            "note": self.note,
        }


def run_graph_baseline_prep() -> BaselineTrainReport:
    base_dir = Path(__file__).resolve().parents[2]
    data_path = base_dir / "data" / "alert_table.parquet"
    if not data_path.exists():
        raise FileNotFoundError(f"Missing input data: {data_path}")

    raw = pd.read_parquet(data_path)

    # Prepare structural node features from available edge table.
    feature_df = build_structural_feature_table(raw)

    out_path = base_dir / "data" / "graph_structural_features.parquet"
    feature_df.to_parquet(out_path, index=False)

    config = default_graph_upgrade_config()
    return BaselineTrainReport(
        node_count=int(feature_df["node_id"].nunique()),
        edge_count=int(len(raw)),
        feature_count=int(len(feature_df.columns)),
        note=(
            "Baseline graph prep completed. Next step: connect these features to "
            f"{config.gnn.architecture.upper()} training with backend={config.gnn.backend}."
        ),
    )


def main() -> None:
    report = run_graph_baseline_prep()
    print("Graph baseline preparation completed")
    for k, v in report.to_dict().items():
        print(f"- {k}: {v}")


if __name__ == "__main__":
    main()
