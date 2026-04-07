from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

try:
    from .graph_upgrade_config import default_graph_upgrade_config
except ImportError:  # pragma: no cover - direct execution fallback
    from graph_upgrade_config import default_graph_upgrade_config


def _compute_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float) -> Dict[str, float]:
    pred = probs >= threshold
    pos = labels == 1
    neg = ~pos

    tp = int(np.sum(pred & pos))
    fp = int(np.sum(pred & neg))
    fn = int(np.sum((~pred) & pos))
    tn = int(np.sum((~pred) & neg))

    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    flagged_rate = float(np.mean(pred)) if len(pred) > 0 else 0.0

    return {
        "threshold": float(threshold),
        "recall": float(recall),
        "precision": float(precision),
        "fpr": float(fpr),
        "flagged_rate": float(flagged_rate),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def _compute_mask_metrics(labels: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    pos = labels == 1
    neg = ~pos

    tp = int(np.sum(pred & pos))
    fp = int(np.sum(pred & neg))
    fn = int(np.sum((~pred) & pos))
    tn = int(np.sum((~pred) & neg))

    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    flagged_rate = float(np.mean(pred)) if len(pred) > 0 else 0.0

    return {
        "recall": float(recall),
        "precision": float(precision),
        "fpr": float(fpr),
        "flagged_rate": float(flagged_rate),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "flagged_count": int(np.sum(pred)),
    }


def _choose_best_threshold(
    labels: np.ndarray,
    probs: np.ndarray,
    max_fpr: float,
    min_precision: float,
    candidate_quantiles: int,
    min_threshold: float,
    max_threshold: float,
) -> Dict[str, float]:
    if len(labels) == 0:
        return {
            "threshold": 0.5,
            "recall": 0.0,
            "precision": 0.0,
            "fpr": 0.0,
            "flagged_rate": 0.0,
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
        }

    q_grid = np.linspace(0.0, 1.0, max(8, int(candidate_quantiles)))
    candidates = np.quantile(probs, q_grid)
    candidates = candidates[(candidates >= min_threshold) & (candidates <= max_threshold)]
    candidates = np.unique(np.concatenate([candidates, np.array([min_threshold, max_threshold])]))

    rows = [_compute_metrics(labels, probs, float(th)) for th in candidates]
    metrics_df = pd.DataFrame(rows)

    feasible = metrics_df[(metrics_df["fpr"] <= max_fpr) & (metrics_df["precision"] >= min_precision)]
    if feasible.empty:
        feasible = metrics_df[metrics_df["fpr"] <= max_fpr]
    if feasible.empty:
        feasible = metrics_df

    feasible = feasible.sort_values(
        ["recall", "precision", "fpr", "threshold"],
        ascending=[False, False, True, True],
    )
    return dict(feasible.iloc[0].to_dict())


def _load_threshold_config(config_path: Path) -> Dict:
    default_cfg = default_graph_upgrade_config().to_dict()
    if not config_path.exists():
        return default_cfg

    try:
        existing = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception:
        return default_cfg

    if not isinstance(existing, dict):
        return default_cfg

    merged = default_cfg
    merged.update(existing)
    if "thresholds" in existing and isinstance(existing["thresholds"], dict):
        merged["thresholds"].update(existing["thresholds"])
    if "motif" in existing and isinstance(existing["motif"], dict):
        merged["motif"].update(existing["motif"])
    if "targets" in existing and isinstance(existing["targets"], dict):
        merged["targets"].update(existing["targets"])
    return merged


def _derive_motif_tier(confidence: np.ndarray) -> np.ndarray:
    return np.where(confidence >= 0.9, "high_confidence", np.where(confidence > 0.0, "broad_pattern", "none"))


def _load_pattern_ground_truth_ids(data_dir: Path) -> np.ndarray:
    path = data_dir / "evaluation_pattern_matches.parquet"
    if not path.exists():
        return np.array([], dtype=np.int64)
    try:
        gt_df = pd.read_parquet(path, columns=["transaction_id"])
    except Exception:
        return np.array([], dtype=np.int64)

    out = pd.to_numeric(gt_df["transaction_id"], errors="coerce").dropna().astype(np.int64).unique()
    return np.sort(out)


def _build_scaled_motif_tradeoff(
    alert_df: pd.DataFrame,
    labels: np.ndarray,
    probs: np.ndarray,
    xgb_threshold: float,
    motif_target_recall: float,
    motif_candidate_points: int,
    motif_min_threshold: float,
    motif_max_threshold: float,
    data_dir: Path,
) -> Dict:
    tx = pd.to_numeric(alert_df.get("transaction_id", pd.Series(np.arange(len(alert_df)))), errors="coerce").fillna(-1).astype(np.int64)
    confidence = pd.to_numeric(alert_df.get("confidence_score", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
    detected_pattern = alert_df.get("detected_pattern", pd.Series(["none"] * len(alert_df), index=alert_df.index))
    detected_pattern = detected_pattern.fillna("none").astype(str).str.strip().str.lower().to_numpy(dtype=object)
    motif_candidate_mask = detected_pattern != "none"

    motif_tier_series = alert_df.get("motif_confidence_tier")
    if motif_tier_series is None:
        motif_tier = _derive_motif_tier(confidence)
    else:
        motif_tier = motif_tier_series.fillna("none").astype(str).to_numpy(dtype=object)

    xgb_pred = probs >= float(xgb_threshold)
    gt_ids = _load_pattern_ground_truth_ids(data_dir)

    positive_conf = confidence[(confidence > 0.0) & motif_candidate_mask]
    if positive_conf.size == 0:
        baseline_metrics = _compute_mask_metrics(labels, xgb_pred)
        pred_by_tx = pd.Series(xgb_pred, index=tx)
        gt_recall = float(pred_by_tx.reindex(gt_ids).fillna(False).astype(bool).mean()) if gt_ids.size > 0 else 0.0
        return {
            "selected_motif_confidence_threshold": 1.0,
            "target_ground_truth_recall": float(motif_target_recall),
            "sweet_spot": {
                "motif_confidence_threshold": 1.0,
                "graph_recall_ground_truth": gt_recall,
                **baseline_metrics,
                "high_confidence_alerts": 0,
                "broad_pattern_alerts": 0,
                "workload_reduction_pct": 0.0,
            },
            "executive_options": [],
            "tradeoff_curve": [],
        }

    q_grid = np.linspace(0.0, 1.0, max(10, int(motif_candidate_points)))
    threshold_candidates = np.quantile(positive_conf, q_grid)
    threshold_candidates = np.concatenate(
        [
            threshold_candidates,
            np.array([motif_min_threshold, motif_max_threshold, 0.60, 0.70, 0.80, 0.90], dtype=np.float32),
        ]
    )
    threshold_candidates = threshold_candidates[
        (threshold_candidates >= motif_min_threshold) & (threshold_candidates <= motif_max_threshold)
    ]
    threshold_candidates = np.unique(np.round(threshold_candidates.astype(np.float64), 6))
    threshold_candidates = np.sort(threshold_candidates)

    if threshold_candidates.size == 0:
        # Guard against empty candidate windows caused by strict range constraints.
        fallback_threshold = float(max(min(0.93, motif_max_threshold), motif_min_threshold))
        threshold_candidates = np.array([fallback_threshold], dtype=np.float64)

    rows: List[Dict] = []
    for motif_threshold in threshold_candidates:
        motif_pred = motif_candidate_mask & (confidence >= float(motif_threshold))
        graph_pred = xgb_pred | motif_pred
        pred_by_tx = pd.Series(graph_pred, index=tx)

        metrics = _compute_mask_metrics(labels, graph_pred)
        gt_recall = float(pred_by_tx.reindex(gt_ids).fillna(False).astype(bool).mean()) if gt_ids.size > 0 else 0.0

        high_conf_count = int(np.sum(motif_pred & (motif_tier == "high_confidence")))
        broad_count = int(np.sum(motif_pred & (motif_tier == "broad_pattern")))

        row = {
            "motif_confidence_threshold": float(motif_threshold),
            "graph_recall_ground_truth": float(gt_recall),
            **metrics,
            "xgb_alerts": int(np.sum(xgb_pred)),
            "motif_alerts": int(np.sum(motif_pred)),
            "high_confidence_alerts": high_conf_count,
            "broad_pattern_alerts": broad_count,
        }
        rows.append(row)

    if not rows:
        baseline_metrics = _compute_mask_metrics(labels, xgb_pred)
        pred_by_tx = pd.Series(xgb_pred, index=tx)
        gt_recall = float(pred_by_tx.reindex(gt_ids).fillna(False).astype(bool).mean()) if gt_ids.size > 0 else 0.0
        return {
            "selected_motif_confidence_threshold": float(motif_min_threshold),
            "target_ground_truth_recall": float(motif_target_recall),
            "sweet_spot": {
                "motif_confidence_threshold": float(motif_min_threshold),
                "graph_recall_ground_truth": gt_recall,
                **baseline_metrics,
                "high_confidence_alerts": 0,
                "broad_pattern_alerts": 0,
                "workload_reduction_pct": 0.0,
            },
            "executive_options": [],
            "tradeoff_curve": [],
        }

    curve_df = pd.DataFrame(rows).sort_values("motif_confidence_threshold").reset_index(drop=True)
    baseline_flagged_rate = float(curve_df.iloc[0]["flagged_rate"]) if not curve_df.empty else 0.0
    if baseline_flagged_rate > 0:
        curve_df["workload_reduction_pct"] = (1.0 - (curve_df["flagged_rate"] / baseline_flagged_rate)) * 100.0
    else:
        curve_df["workload_reduction_pct"] = 0.0

    feasible = curve_df[curve_df["graph_recall_ground_truth"] >= float(motif_target_recall)]
    if feasible.empty:
        feasible = curve_df

    max_precision = float(feasible["precision"].max()) if not feasible.empty else 0.0
    precision_floor = max_precision * 0.90
    balanced_candidates = feasible[feasible["precision"] >= precision_floor]
    if balanced_candidates.empty:
        balanced_candidates = feasible

    sweet_spot = balanced_candidates.sort_values(
        ["workload_reduction_pct", "graph_recall_ground_truth", "precision", "motif_confidence_threshold"],
        ascending=[False, False, False, False],
    ).iloc[0]

    executive_options = []
    high_band = curve_df[curve_df["graph_recall_ground_truth"] >= 0.95]
    if not high_band.empty:
        top_high = high_band.sort_values(["workload_reduction_pct", "precision"], ascending=[False, False]).iloc[0]
        executive_options.append(
            {
                "label": "high_recall_95_plus",
                "motif_confidence_threshold": float(top_high["motif_confidence_threshold"]),
                "graph_recall_ground_truth": float(top_high["graph_recall_ground_truth"]),
                "precision": float(top_high["precision"]),
                "fpr": float(top_high["fpr"]),
                "flagged_rate": float(top_high["flagged_rate"]),
                "workload_reduction_pct": float(top_high["workload_reduction_pct"]),
            }
        )

    balanced_band = curve_df[
        (curve_df["graph_recall_ground_truth"] >= 0.90) & (curve_df["graph_recall_ground_truth"] <= 0.95)
    ]
    if not balanced_band.empty:
        top_balanced = balanced_band.sort_values(["workload_reduction_pct", "precision"], ascending=[False, False]).iloc[0]
        executive_options.append(
            {
                "label": "balanced_recall_90_to_95",
                "motif_confidence_threshold": float(top_balanced["motif_confidence_threshold"]),
                "graph_recall_ground_truth": float(top_balanced["graph_recall_ground_truth"]),
                "precision": float(top_balanced["precision"]),
                "fpr": float(top_balanced["fpr"]),
                "flagged_rate": float(top_balanced["flagged_rate"]),
                "workload_reduction_pct": float(top_balanced["workload_reduction_pct"]),
            }
        )

    min_workload_above_target = curve_df[curve_df["graph_recall_ground_truth"] >= float(motif_target_recall)]
    if not min_workload_above_target.empty:
        top_min_workload = min_workload_above_target.sort_values(["flagged_rate", "precision"], ascending=[True, False]).iloc[0]
        executive_options.append(
            {
                "label": "min_workload_above_target",
                "motif_confidence_threshold": float(top_min_workload["motif_confidence_threshold"]),
                "graph_recall_ground_truth": float(top_min_workload["graph_recall_ground_truth"]),
                "precision": float(top_min_workload["precision"]),
                "fpr": float(top_min_workload["fpr"]),
                "flagged_rate": float(top_min_workload["flagged_rate"]),
                "workload_reduction_pct": float(top_min_workload["workload_reduction_pct"]),
            }
        )

    return {
        "selected_motif_confidence_threshold": float(sweet_spot["motif_confidence_threshold"]),
        "target_ground_truth_recall": float(motif_target_recall),
        "sweet_spot": {
            "motif_confidence_threshold": float(sweet_spot["motif_confidence_threshold"]),
            "graph_recall_ground_truth": float(sweet_spot["graph_recall_ground_truth"]),
            "precision": float(sweet_spot["precision"]),
            "fpr": float(sweet_spot["fpr"]),
            "flagged_rate": float(sweet_spot["flagged_rate"]),
            "flagged_count": int(sweet_spot["flagged_count"]),
            "high_confidence_alerts": int(sweet_spot["high_confidence_alerts"]),
            "broad_pattern_alerts": int(sweet_spot["broad_pattern_alerts"]),
            "workload_reduction_pct": float(sweet_spot["workload_reduction_pct"]),
        },
        "executive_options": executive_options,
        "tradeoff_curve": curve_df.to_dict(orient="records"),
    }


def run_threshold_optimization(base_dir: Optional[Path] = None, config_path: Optional[Path] = None) -> Dict:
    if base_dir is None:
        base_dir = Path(__file__).resolve().parents[2]
    data_dir = base_dir / "data"

    if config_path is None:
        config_path = data_dir / "graph_upgrade_config.json"

    alert_path = data_dir / "alert_table.parquet"
    if not alert_path.exists():
        raise FileNotFoundError(f"Missing alert table: {alert_path}")

    cfg = _load_threshold_config(config_path)
    th_cfg = cfg.get("thresholds", {})

    max_fpr = float(th_cfg.get("max_fpr_constraint", 0.20))
    min_precision = float(th_cfg.get("min_precision_constraint", 0.005))
    candidate_quantiles = int(th_cfg.get("candidate_quantiles", 400))
    min_threshold = float(th_cfg.get("min_threshold", 0.01))
    max_threshold = float(th_cfg.get("max_threshold", 0.99))
    motif_target_recall = float(th_cfg.get("motif_target_recall_constraint", cfg.get("targets", {}).get("min_recall_per_pattern", 0.85)))
    motif_candidate_points = int(th_cfg.get("motif_candidate_points", 120))
    motif_min_threshold = float(th_cfg.get("motif_min_threshold", cfg.get("motif", {}).get("broad_pattern_min_score", 0.55)))
    motif_max_threshold = float(th_cfg.get("motif_max_threshold", 0.99))

    alert_df = pd.read_parquet(alert_path)
    if "true_label" in alert_df.columns:
        labels = pd.to_numeric(alert_df["true_label"], errors="coerce").fillna(0).to_numpy(dtype=np.int8)
    elif "Is Laundering" in alert_df.columns:
        labels = pd.to_numeric(alert_df["Is Laundering"], errors="coerce").fillna(0).to_numpy(dtype=np.int8)
    else:
        raise ValueError("No label column found for optimization (expected true_label or Is Laundering)")

    if "predicted_prob" in alert_df.columns:
        probs = pd.to_numeric(alert_df["predicted_prob"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        score_col = "predicted_prob"
    elif "risk_score" in alert_df.columns:
        probs = pd.to_numeric(alert_df["risk_score"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        score_col = "risk_score"
    else:
        raise ValueError("No model score column found for optimization (expected predicted_prob or risk_score)")

    best = _choose_best_threshold(
        labels=labels,
        probs=probs,
        max_fpr=max_fpr,
        min_precision=min_precision,
        candidate_quantiles=candidate_quantiles,
        min_threshold=min_threshold,
        max_threshold=max_threshold,
    )

    motif_tradeoff = _build_scaled_motif_tradeoff(
        alert_df=alert_df,
        labels=labels,
        probs=probs,
        xgb_threshold=float(best["threshold"]),
        motif_target_recall=motif_target_recall,
        motif_candidate_points=motif_candidate_points,
        motif_min_threshold=motif_min_threshold,
        motif_max_threshold=motif_max_threshold,
        data_dir=data_dir,
    )

    selected_motif_threshold = float(motif_tradeoff.get("selected_motif_confidence_threshold", 1.0))

    cfg.setdefault("thresholds", {})
    cfg["thresholds"]["xgb_decision_threshold"] = float(best["threshold"])
    cfg["thresholds"]["motif_confidence_threshold"] = selected_motif_threshold
    cfg["thresholds"]["max_fpr_constraint"] = max_fpr
    cfg["thresholds"]["min_precision_constraint"] = min_precision
    cfg["thresholds"]["candidate_quantiles"] = candidate_quantiles
    cfg["thresholds"]["min_threshold"] = min_threshold
    cfg["thresholds"]["max_threshold"] = max_threshold
    cfg["thresholds"]["motif_target_recall_constraint"] = motif_target_recall
    cfg["thresholds"]["motif_candidate_points"] = motif_candidate_points
    cfg["thresholds"]["motif_min_threshold"] = motif_min_threshold
    cfg["thresholds"]["motif_max_threshold"] = motif_max_threshold
    cfg["thresholds"]["optimization_score_column"] = score_col
    cfg["thresholds"]["optimization_mode"] = "scaled_motif"
    cfg["thresholds"]["optimized_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    config_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    result_payload = {
        "optimized_at_utc": cfg["thresholds"]["optimized_at_utc"],
        "score_column": score_col,
        "selected_threshold": float(best["threshold"]),
        "metrics": {
            "recall": float(best["recall"]),
            "precision": float(best["precision"]),
            "fpr": float(best["fpr"]),
            "flagged_rate": float(best["flagged_rate"]),
            "tp": int(best["tp"]),
            "fp": int(best["fp"]),
            "tn": int(best["tn"]),
            "fn": int(best["fn"]),
        },
        "constraints": {
            "max_fpr": max_fpr,
            "min_precision": min_precision,
            "candidate_quantiles": candidate_quantiles,
            "min_threshold": min_threshold,
            "max_threshold": max_threshold,
            "motif_target_recall": motif_target_recall,
            "motif_candidate_points": motif_candidate_points,
            "motif_min_threshold": motif_min_threshold,
            "motif_max_threshold": motif_max_threshold,
        },
        "scaled_motif_calibration": {
            "selected_motif_confidence_threshold": selected_motif_threshold,
            "target_ground_truth_recall": motif_tradeoff.get("target_ground_truth_recall", motif_target_recall),
            "sweet_spot": motif_tradeoff.get("sweet_spot", {}),
            "executive_options": motif_tradeoff.get("executive_options", []),
        },
        "scaled_motif_tradeoff_curve": motif_tradeoff.get("tradeoff_curve", []),
        "config_path": str(config_path),
    }

    out_path = data_dir / "threshold_optimization_summary.json"
    out_path.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")

    return {
        "selected_threshold": float(best["threshold"]),
        "selected_motif_confidence_threshold": selected_motif_threshold,
        "threshold_optimization_summary": str(out_path),
        "graph_upgrade_config": str(config_path),
        "recall": float(best["recall"]),
        "precision": float(best["precision"]),
        "fpr": float(best["fpr"]),
    }


def main() -> None:
    result = run_threshold_optimization()
    print("Threshold optimization completed:")
    for key, value in result.items():
        print(f"- {key}: {value}")


if __name__ == "__main__":
    main()
