from __future__ import annotations

import importlib.util
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict

try:
    from .graph_upgrade_config import default_graph_upgrade_config
except ImportError:  # pragma: no cover - allows direct script execution
    from graph_upgrade_config import default_graph_upgrade_config


@dataclass
class ReadinessStatus:
    name: str
    required: bool
    available: bool
    detail: str


def _module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def _check_dependencies() -> Dict[str, ReadinessStatus]:
    has_pyg = _module_available("torch_geometric")
    has_dgl = _module_available("dgl")

    deps = {
        "torch": ReadinessStatus("torch", True, _module_available("torch"), "GNN runtime"),
        "torch_geometric": ReadinessStatus("torch_geometric", False, has_pyg, "PyG backend option"),
        "dgl": ReadinessStatus("dgl", False, has_dgl, "DGL backend option"),
        "pyspark": ReadinessStatus("pyspark", True, _module_available("pyspark"), "Spark runtime for motifs"),
        "graphframes": ReadinessStatus("graphframes", True, _module_available("graphframes"), "GraphFrames motif engine"),
        "networkx": ReadinessStatus("networkx", False, _module_available("networkx"), "Centrality features"),
    }

    # Logical requirement: at least one graph DL backend.
    gnn_backend_ok = has_pyg or has_dgl
    deps["gnn_backend"] = ReadinessStatus(
        "gnn_backend",
        True,
        gnn_backend_ok,
        "At least one of torch_geometric or dgl must be available",
    )
    return deps


def _check_artifacts(base_dir: Path) -> Dict[str, ReadinessStatus]:
    root_dir = base_dir.parent
    checks = {
        "alert_table": base_dir / "data" / "alert_table.parquet",
        "model_governance": base_dir / "data" / "model_governance.json",
        "graph_dataset_pt": base_dir / "data" / "aml_graph_dataset.pt",
        "raw_transactions": root_dir / "IBM Transactions for Anti Money Laundering (AML)" / "LI-Small_Trans.csv",
    }
    out: Dict[str, ReadinessStatus] = {}
    for name, path in checks.items():
        out[name] = ReadinessStatus(
            name=name,
            required=True,
            available=path.exists(),
            detail=str(path),
        )
    return out


def run_readiness_check() -> Dict:
    base_dir = Path(__file__).resolve().parents[2]
    deps = _check_dependencies()
    artifacts = _check_artifacts(base_dir)

    config = default_graph_upgrade_config().to_dict()

    required_ok = all(s.available for s in deps.values() if s.required) and all(
        s.available for s in artifacts.values() if s.required
    )

    report = {
        "overall_ready": required_ok,
        "dependencies": {k: asdict(v) for k, v in deps.items()},
        "artifacts": {k: asdict(v) for k, v in artifacts.items()},
        "target_config": config,
    }

    output_path = base_dir / "data" / "graph_upgrade_readiness.json"
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["output_path"] = str(output_path)
    return report


def main() -> None:
    report = run_readiness_check()
    print("Graph Upgrade Readiness Summary")
    print("overall_ready:", report["overall_ready"])
    print("output_path:", report["output_path"])


if __name__ == "__main__":
    main()
