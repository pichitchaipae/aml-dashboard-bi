from __future__ import annotations

import json
from pathlib import Path

try:
    from .graph_upgrade_config import default_graph_upgrade_config
    from .gnn_ready_features import build_gnn_ready_features
    from .motif_scoring import run_motif_scoring
    from .optimize_thresholds import run_threshold_optimization
    from .pattern_evaluation import run_pattern_evaluation
    from .motif_templates import list_all_templates
    from .pattern_catalog import get_pattern_catalog
except ImportError:  # pragma: no cover - allows direct script execution
    from graph_upgrade_config import default_graph_upgrade_config
    from gnn_ready_features import build_gnn_ready_features
    from motif_scoring import run_motif_scoring
    from optimize_thresholds import run_threshold_optimization
    from pattern_evaluation import run_pattern_evaluation
    from motif_templates import list_all_templates
    from pattern_catalog import get_pattern_catalog


def export_upgrade_artifacts(run_motif_matching: bool = True) -> dict:
    base_dir = Path(__file__).resolve().parents[2]
    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    config = default_graph_upgrade_config().to_dict()
    catalog = [p.__dict__ for p in get_pattern_catalog()]
    motif_templates = [
        {
            "template_id": t.template_id,
            "pattern_id": t.pattern_id,
            "display_name": t.display_name,
            "description": t.description,
            "graphframes_pattern": t.graphframes_pattern,
            "required_columns": t.required_columns,
        }
        for t in list_all_templates()
    ]

    config_path = data_dir / "graph_upgrade_config.json"
    catalog_path = data_dir / "fatf_pattern_catalog.json"
    motif_path = data_dir / "motif_templates.json"
    motif_result_path = data_dir / "motif_matching_result.json"

    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    catalog_path.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    motif_path.write_text(json.dumps(motif_templates, indent=2), encoding="utf-8")

    threshold_result = {}
    motif_result = {}
    gnn_result = {}
    evaluation_result = {}
    if run_motif_matching:
        motif_cfg = config.get("motif", {})
        motif_risk_threshold = float(motif_cfg.get("matching_risk_threshold", 0.30))
        motif_max_edges = int(motif_cfg.get("evaluation_max_edges", 80000))

        motif_result = run_motif_scoring(
            base_dir=base_dir,
            risk_threshold=motif_risk_threshold,
            max_edges=motif_max_edges,
        )
        motif_result_path.write_text(
            json.dumps(motif_result, indent=2),
            encoding="utf-8",
        )

        threshold_result = run_threshold_optimization(base_dir=base_dir, config_path=config_path)
        selected_threshold = float(
            threshold_result.get("selected_threshold", config.get("thresholds", {}).get("xgb_decision_threshold", 0.5))
        )
        selected_motif_threshold = float(
            threshold_result.get(
                "selected_motif_confidence_threshold",
                config.get("thresholds", {}).get("motif_confidence_threshold", 0.9),
            )
        )

        gnn_cfg = config.get("gnn_foundation", {})
        gnn_result = build_gnn_ready_features(
            base_dir=base_dir,
            risk_threshold=selected_threshold,
            embedding_dim=int(gnn_cfg.get("embedding_dim", 16)),
            walk_length=int(gnn_cfg.get("walk_length", 8)),
            walks_per_node=int(gnn_cfg.get("walks_per_node", 4)),
            max_edges=int(gnn_cfg.get("max_edges_for_feature_build", 200000)),
        )

        evaluation_result = run_pattern_evaluation(
            base_dir=base_dir,
            xgb_threshold_override=selected_threshold,
            motif_threshold_override=selected_motif_threshold,
        )

    result = {
        "graph_upgrade_config": str(config_path),
        "fatf_pattern_catalog": str(catalog_path),
        "motif_templates": str(motif_path),
    }
    if motif_result:
        result.update(
            {
                "threshold_optimization_summary": threshold_result.get("threshold_optimization_summary", ""),
                "selected_xgb_threshold": threshold_result.get("selected_threshold", ""),
                "selected_motif_threshold": threshold_result.get("selected_motif_confidence_threshold", ""),
                "motif_matching_result": str(motif_result_path),
                "updated_alert_table": motif_result.get("updated_alert_table", ""),
                "motif_matches": motif_result.get("motif_matches", ""),
                "motif_summary": motif_result.get("motif_summary", ""),
            }
        )
    if gnn_result:
        result.update(
            {
                "gnn_ready_features": gnn_result.get("gnn_ready_features", ""),
                "gnn_ready_features_summary": gnn_result.get("gnn_ready_features_summary", ""),
            }
        )
    if evaluation_result:
        result.update(
            {
                "evaluation_summary": evaluation_result.get("evaluation_summary", ""),
                "evaluation_pattern_matches": evaluation_result.get("evaluation_pattern_matches", ""),
                "evaluation_false_negatives_xgb": evaluation_result.get("evaluation_false_negatives_xgb", ""),
                "evaluation_false_negatives_graph_enhanced": evaluation_result.get(
                    "evaluation_false_negatives_graph_enhanced", ""
                ),
            }
        )
    return result


def main() -> None:
    result = export_upgrade_artifacts()
    print("Graph upgrade artifacts exported:")
    for key, path in result.items():
        print(f"- {key}: {path}")


if __name__ == "__main__":
    main()
