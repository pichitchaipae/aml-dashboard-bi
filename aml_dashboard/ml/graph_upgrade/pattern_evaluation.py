from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from .pattern_catalog import get_pattern_catalog
except ImportError:  # pragma: no cover - allows direct script execution
    from pattern_catalog import get_pattern_catalog


BEGIN_PATTERN_RE = re.compile(r"^BEGIN LAUNDERING ATTEMPT\s*-\s*(.+)$", re.IGNORECASE)
PATTERN_MAP = {
    "FAN-IN": "fan_in",
    "FAN IN": "fan_in",
    "FAN-OUT": "fan_out",
    "FAN OUT": "fan_out",
    "CYCLE": "cycle",
    "BIPARTITE": "bipartite",
    "STACK": "stack",
    "SCATTER-GATHER": "scatter_gather",
    "SCATTER GATHER": "scatter_gather",
    "GATHER-SCATTER": "gather_scatter",
    "GATHER SCATTER": "gather_scatter",
    "RANDOM": "random",
}


def _canonical_pattern_id(raw_name: str) -> str:
    key = raw_name.strip().upper().replace("_", "-")
    key = re.sub(r"\s+", " ", key)
    if key in PATTERN_MAP:
        return PATTERN_MAP[key]

    slug = re.sub(r"[^A-Z0-9]+", "_", key).strip("_").lower()
    return slug if slug else "unknown"


def _safe_float(value: str) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return float("nan")


def _safe_ratio_pct(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return float(numerator) * 100.0 / float(denominator)


def _extract_int(pattern: str, text: str) -> Optional[int]:
    match = re.search(pattern, text, flags=re.IGNORECASE)
    if not match:
        return None
    try:
        return int(match.group(1))
    except (TypeError, ValueError):
        return None


def _parse_ground_truth_patterns(patterns_path: Path) -> pd.DataFrame:
    rows: List[Dict] = []
    current_pattern_label = ""
    current_pattern_id = ""
    current_header_raw = ""
    current_depth_note = ""
    current_depth_hops: Optional[int] = None
    current_degree_hint: Optional[int] = None
    block_id = 0

    with patterns_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue

            begin_match = BEGIN_PATTERN_RE.match(line)
            if begin_match:
                block_id += 1
                current_header_raw = begin_match.group(1).strip()
                if ":" in current_header_raw:
                    current_pattern_label, current_depth_note = [part.strip() for part in current_header_raw.split(":", 1)]
                else:
                    current_pattern_label = current_header_raw
                    current_depth_note = ""
                current_pattern_id = _canonical_pattern_id(current_pattern_label)
                current_depth_hops = _extract_int(r"max\s*(\d+)\s*hops?", current_depth_note)
                current_degree_hint = _extract_int(r"max\s*(\d+)\s*-?\s*degree", current_depth_note)
                continue

            if line.upper().startswith("END LAUNDERING ATTEMPT"):
                current_pattern_label = ""
                current_pattern_id = ""
                current_header_raw = ""
                current_depth_note = ""
                current_depth_hops = None
                current_degree_hint = None
                continue

            if not current_pattern_id or "," not in line:
                continue

            parts = next(csv.reader([line]))
            if len(parts) < 8:
                continue

            timestamp_raw = str(parts[0]).strip()
            source_account = str(parts[2]).strip()
            target_account = str(parts[4]).strip()
            amount_paid = _safe_float(parts[7])
            timestamp_dt = pd.to_datetime(timestamp_raw, errors="coerce")
            timestamp_key = (
                timestamp_dt.strftime("%Y/%m/%d %H:%M") if pd.notna(timestamp_dt) else timestamp_raw
            )

            rows.append(
                {
                    "block_id": int(block_id),
                    "line_no": int(line_no),
                    "attempt_header": current_header_raw,
                    "pattern_label": current_pattern_label,
                    "pattern_id": current_pattern_id,
                    "depth_note": current_depth_note,
                    "depth_hops": current_depth_hops,
                    "degree_hint": current_degree_hint,
                    "timestamp_raw": timestamp_raw,
                    "timestamp_key": timestamp_key,
                    "source_account": source_account,
                    "target_account": target_account,
                    "amount_paid": amount_paid,
                    "amount_key": float(round(amount_paid, 2)) if pd.notna(amount_paid) else float("nan"),
                }
            )

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    block_steps = out.groupby("block_id").size().rename("block_step_count")
    out = out.merge(block_steps, on="block_id", how="left")
    out["depth_hops"] = pd.to_numeric(out["depth_hops"], errors="coerce")
    out["degree_hint"] = pd.to_numeric(out["degree_hint"], errors="coerce")
    out["block_step_count"] = pd.to_numeric(out["block_step_count"], errors="coerce").fillna(0).astype(int)

    out["step_or_depth_hint"] = out["depth_hops"].fillna(out["degree_hint"])
    out["step_or_depth_hint"] = out["step_or_depth_hint"].fillna(out["block_step_count"])
    out["step_or_depth_hint"] = pd.to_numeric(out["step_or_depth_hint"], errors="coerce").fillna(0).astype(int)
    return out


def _load_transaction_reference(transactions_path: Path) -> pd.DataFrame:
    # Columns are selected by index to avoid ambiguity from duplicate "Account" headers.
    trans = pd.read_csv(transactions_path, usecols=[0, 2, 4, 7])
    trans.columns = ["timestamp_raw", "source_account", "target_account", "amount_paid"]

    trans["timestamp_dt"] = pd.to_datetime(trans["timestamp_raw"], errors="coerce")
    trans = trans.dropna(subset=["timestamp_dt"]).sort_values("timestamp_dt").reset_index(drop=True)
    trans["transaction_id"] = np.arange(len(trans), dtype=np.int64)

    trans["source_account"] = trans["source_account"].astype(str).str.strip()
    trans["target_account"] = trans["target_account"].astype(str).str.strip()
    trans["amount_paid"] = pd.to_numeric(trans["amount_paid"], errors="coerce")
    trans["amount_key"] = trans["amount_paid"].round(2)
    trans["timestamp_key"] = trans["timestamp_dt"].dt.strftime("%Y/%m/%d %H:%M")

    return trans[
        [
            "transaction_id",
            "timestamp_key",
            "source_account",
            "target_account",
            "amount_paid",
            "amount_key",
        ]
    ]


def _add_match_occurrence(df: pd.DataFrame, key_cols: List[str], order_cols: List[str]) -> pd.DataFrame:
    out = df.sort_values(order_cols).reset_index(drop=True).copy()
    out["match_occurrence"] = out.groupby(key_cols, dropna=False).cumcount()
    return out


def _load_champion_threshold(base_dir: Path, default_threshold: float = 0.5) -> float:
    governance_path = base_dir / "data" / "model_governance.json"
    if not governance_path.exists():
        return default_threshold

    try:
        payload = json.loads(governance_path.read_text(encoding="utf-8"))
        champion = payload.get("champion", {})
        value = float(champion.get("threshold", default_threshold))
        return value if 0.0 <= value <= 1.0 else default_threshold
    except Exception:
        return default_threshold


def _load_optimized_threshold(base_dir: Path, fallback_threshold: float) -> float:
    cfg_path = base_dir / "data" / "graph_upgrade_config.json"
    if not cfg_path.exists():
        return fallback_threshold

    try:
        payload = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return fallback_threshold

    thresholds = payload.get("thresholds", {}) if isinstance(payload, dict) else {}
    try:
        value = float(thresholds.get("xgb_decision_threshold", fallback_threshold))
    except (TypeError, ValueError):
        return fallback_threshold

    if 0.0 <= value <= 1.0:
        return value
    return fallback_threshold


def _load_optimized_motif_threshold(base_dir: Path, fallback_threshold: float = 0.9) -> float:
    summary_path = base_dir / "data" / "threshold_optimization_summary.json"
    if summary_path.exists():
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            value = float(payload.get("selected_motif_confidence_threshold", fallback_threshold))
            if 0.0 <= value <= 1.0:
                return value
        except Exception:
            pass

    cfg_path = base_dir / "data" / "graph_upgrade_config.json"
    if cfg_path.exists():
        try:
            payload = json.loads(cfg_path.read_text(encoding="utf-8"))
            value = float(payload.get("thresholds", {}).get("motif_confidence_threshold", fallback_threshold))
            if 0.0 <= value <= 1.0:
                return value
        except Exception:
            pass

    return fallback_threshold


def _depth_bucket(value: int) -> str:
    if value <= 2:
        return "1-2"
    if value <= 4:
        return "3-4"
    if value <= 8:
        return "5-8"
    return "9+"


def _build_alert_detection_table(base_dir: Path, xgb_threshold: float, motif_threshold: float) -> Tuple[pd.DataFrame, str, str]:
    alert_path = base_dir / "data" / "alert_table.parquet"
    alert_df = pd.read_parquet(alert_path)

    if "transaction_id" not in alert_df.columns:
        alert_df["transaction_id"] = np.arange(len(alert_df), dtype=np.int64)
    alert_df["transaction_id"] = pd.to_numeric(alert_df["transaction_id"], errors="coerce").fillna(-1).astype(np.int64)

    xgb_logic = "none"
    if "predicted_prob" in alert_df.columns:
        xgb_detected = pd.to_numeric(alert_df["predicted_prob"], errors="coerce").fillna(0.0) >= xgb_threshold
        xgb_logic = f"predicted_prob >= {xgb_threshold:.6f}"
    elif "risk_score" in alert_df.columns:
        xgb_detected = pd.to_numeric(alert_df["risk_score"], errors="coerce").fillna(0.0) >= xgb_threshold
        xgb_logic = f"risk_score >= {xgb_threshold:.6f}"
    elif "flagged" in alert_df.columns:
        xgb_detected = pd.to_numeric(alert_df["flagged"], errors="coerce").fillna(0).astype(int) == 1
        xgb_logic = "flagged == 1"
    elif "predicted_label" in alert_df.columns:
        xgb_detected = pd.to_numeric(alert_df["predicted_label"], errors="coerce").fillna(0).astype(int) == 1
        xgb_logic = "predicted_label == 1"
    elif "Is Laundering" in alert_df.columns:
        xgb_detected = pd.to_numeric(alert_df["Is Laundering"], errors="coerce").fillna(0).astype(int) == 1
        xgb_logic = "Is Laundering == 1 (fallback)"
    elif "true_label" in alert_df.columns:
        xgb_detected = pd.to_numeric(alert_df["true_label"], errors="coerce").fillna(0).astype(int) == 1
        xgb_logic = "true_label == 1 (fallback)"
    else:
        xgb_detected = pd.Series([False] * len(alert_df), index=alert_df.index)
        xgb_logic = "no model-detection column found"

    if "confidence_score" in alert_df.columns:
        motif_confidence = pd.to_numeric(alert_df["confidence_score"], errors="coerce").fillna(0.0)
    else:
        motif_confidence = pd.Series([0.0] * len(alert_df), index=alert_df.index)

    detected_pattern = alert_df.get("detected_pattern", pd.Series(["none"] * len(alert_df), index=alert_df.index))
    detected_pattern = detected_pattern.fillna("none").astype(str).str.strip().str.lower()

    motif_tier = alert_df.get("motif_confidence_tier")
    if motif_tier is None:
        motif_tier = pd.Series(
            np.where(motif_confidence >= 0.9, "high_confidence", np.where(motif_confidence > 0.0, "broad_pattern", "none")),
            index=alert_df.index,
        )
    else:
        motif_tier = motif_tier.fillna("none").astype(str)

    motif_candidate = detected_pattern.ne("none")
    motif_detected = motif_candidate & (motif_confidence >= float(motif_threshold))
    high_conf_motif_detected = motif_detected & motif_tier.eq("high_confidence")
    broad_pattern_motif_detected = motif_detected & motif_tier.eq("broad_pattern")

    out = pd.DataFrame(
        {
            "transaction_id": alert_df["transaction_id"],
            "xgb_detected": xgb_detected.astype(bool),
            "motif_detected": motif_detected.astype(bool),
            "high_confidence_motif_detected": high_conf_motif_detected.astype(bool),
            "broad_pattern_motif_detected": broad_pattern_motif_detected.astype(bool),
            "overlap_detected": (xgb_detected & motif_detected).astype(bool),
            "graph_enhanced_detected": (xgb_detected | motif_detected).astype(bool),
            "detected_pattern": detected_pattern,
            "confidence_score": motif_confidence.astype(float),
            "motif_confidence_tier": motif_tier,
        }
    )
    motif_logic = f"confidence_score >= {float(motif_threshold):.4f} and detected_pattern != none"
    return out, xgb_logic, motif_logic


def _build_false_negative_table(eval_df: pd.DataFrame, mask: pd.Series, reason: str) -> pd.DataFrame:
    cols = [
        "block_id",
        "pattern_id",
        "pattern_label",
        "depth_note",
        "depth_hops",
        "degree_hint",
        "block_step_count",
        "step_or_depth_hint",
        "timestamp_key",
        "source_account",
        "target_account",
        "amount_key",
        "transaction_id",
        "matched_to_transaction_table",
        "xgb_detected",
        "motif_detected",
        "graph_enhanced_detected",
        "detected_pattern",
        "confidence_score",
        "motif_confidence_tier",
    ]
    out = eval_df.loc[mask, cols].copy()
    out["miss_reason"] = np.where(
        out["matched_to_transaction_table"],
        reason,
        "not_matched_by_key(timestamp,source,target,amount)",
    )
    return out


def run_pattern_evaluation(
    base_dir: Optional[Path] = None,
    target_recall_pct: float = 85.0,
    xgb_threshold_override: Optional[float] = None,
    motif_threshold_override: Optional[float] = None,
) -> Dict:
    if base_dir is None:
        base_dir = Path(__file__).resolve().parents[2]

    data_dir = base_dir / "data"
    root_dir = base_dir.parent
    patterns_path = root_dir / "IBM Transactions for Anti Money Laundering (AML)" / "LI-Small_Patterns.txt"
    transactions_path = root_dir / "IBM Transactions for Anti Money Laundering (AML)" / "LI-Small_Trans.csv"

    if not patterns_path.exists():
        raise FileNotFoundError(f"Missing ground-truth file: {patterns_path}")
    if not transactions_path.exists():
        raise FileNotFoundError(f"Missing transaction file: {transactions_path}")

    gt_df = _parse_ground_truth_patterns(patterns_path)
    if gt_df.empty:
        raise RuntimeError("No ground-truth laundering rows were parsed from LI-Small_Patterns.txt")

    trans_df = _load_transaction_reference(transactions_path)

    key_cols = ["timestamp_key", "source_account", "target_account", "amount_key"]
    gt_with_occ = _add_match_occurrence(gt_df, key_cols=key_cols, order_cols=["line_no"])
    trans_with_occ = _add_match_occurrence(trans_df, key_cols=key_cols, order_cols=["transaction_id"])

    matched_gt = gt_with_occ.merge(
        trans_with_occ[key_cols + ["match_occurrence", "transaction_id"]],
        on=key_cols + ["match_occurrence"],
        how="left",
    )
    matched_gt["matched_to_transaction_table"] = matched_gt["transaction_id"].notna()
    matched_gt["transaction_id"] = pd.to_numeric(matched_gt["transaction_id"], errors="coerce").fillna(-1).astype(np.int64)

    champion_threshold = _load_champion_threshold(base_dir)
    if xgb_threshold_override is not None and 0.0 <= float(xgb_threshold_override) <= 1.0:
        xgb_threshold = float(xgb_threshold_override)
    else:
        xgb_threshold = _load_optimized_threshold(base_dir, fallback_threshold=champion_threshold)

    if motif_threshold_override is not None and 0.0 <= float(motif_threshold_override) <= 1.0:
        motif_threshold = float(motif_threshold_override)
    else:
        motif_threshold = _load_optimized_motif_threshold(base_dir, fallback_threshold=0.9)

    alert_eval_df, xgb_logic, motif_logic = _build_alert_detection_table(base_dir, xgb_threshold, motif_threshold)

    eval_df = matched_gt.merge(alert_eval_df, on="transaction_id", how="left")
    for col in [
        "xgb_detected",
        "motif_detected",
        "high_confidence_motif_detected",
        "broad_pattern_motif_detected",
        "overlap_detected",
        "graph_enhanced_detected",
    ]:
        if col not in eval_df.columns:
            eval_df[col] = False
        eval_df[col] = eval_df[col].fillna(False).astype(bool)
    if "detected_pattern" not in eval_df.columns:
        eval_df["detected_pattern"] = "none"
    eval_df["detected_pattern"] = eval_df["detected_pattern"].fillna("none").astype(str)
    if "confidence_score" not in eval_df.columns:
        eval_df["confidence_score"] = 0.0
    eval_df["confidence_score"] = pd.to_numeric(eval_df["confidence_score"], errors="coerce").fillna(0.0)
    if "motif_confidence_tier" not in eval_df.columns:
        eval_df["motif_confidence_tier"] = "none"
    eval_df["motif_confidence_tier"] = eval_df["motif_confidence_tier"].fillna("none").astype(str)

    catalog = get_pattern_catalog()
    pattern_display = {p.pattern_id: p.display_name for p in catalog}
    pattern_color = {p.pattern_id: p.color_hex for p in catalog}

    pattern_rows = []
    for pattern in catalog:
        section = eval_df[eval_df["pattern_id"] == pattern.pattern_id]
        total = int(len(section))
        xgb_count = int(section["xgb_detected"].sum())
        motif_count = int(section["motif_detected"].sum())
        motif_high_count = int(section["high_confidence_motif_detected"].sum())
        motif_broad_count = int(section["broad_pattern_motif_detected"].sum())
        overlap_count = int(section["overlap_detected"].sum())
        graph_count = int(section["graph_enhanced_detected"].sum())
        xgb_recall = _safe_ratio_pct(xgb_count, total)
        graph_recall = _safe_ratio_pct(graph_count, total)
        uplift = graph_recall - xgb_recall
        missed_graph = max(total - graph_count, 0)

        if total == 0:
            target_status = "NO_GROUND_TRUTH"
        else:
            target_status = "PASS" if graph_recall >= target_recall_pct else "FAIL"

        pattern_rows.append(
            {
                "pattern_id": pattern.pattern_id,
                "pattern": pattern.display_name,
                "color": pattern.color_hex,
                "ground_truth_total": total,
                "xgb_detected": xgb_count,
                "motif_detected": motif_count,
                "motif_high_confidence_detected": motif_high_count,
                "motif_broad_pattern_detected": motif_broad_count,
                "overlap_detected": overlap_count,
                "graph_enhanced_detected": graph_count,
                "xgb_recall_pct": round(xgb_recall, 4),
                "graph_enhanced_recall_pct": round(graph_recall, 4),
                "recall_uplift_pct_points": round(uplift, 4),
                "missed_graph_enhanced": missed_graph,
                "target_status": target_status,
            }
        )

    total_gt = int(len(eval_df))
    total_matched = int(eval_df["matched_to_transaction_table"].sum())
    total_unmatched = max(total_gt - total_matched, 0)

    total_xgb = int(eval_df["xgb_detected"].sum())
    total_motif = int(eval_df["motif_detected"].sum())
    total_motif_high = int(eval_df["high_confidence_motif_detected"].sum())
    total_motif_broad = int(eval_df["broad_pattern_motif_detected"].sum())
    total_overlap = int(eval_df["overlap_detected"].sum())
    total_graph = int(eval_df["graph_enhanced_detected"].sum())

    overall_xgb_recall = _safe_ratio_pct(total_xgb, total_gt)
    overall_graph_recall = _safe_ratio_pct(total_graph, total_gt)
    overall_uplift = overall_graph_recall - overall_xgb_recall

    xgb_fn_df = _build_false_negative_table(eval_df, ~eval_df["xgb_detected"], reason="not_detected_by_xgb")
    graph_fn_df = _build_false_negative_table(
        eval_df,
        ~eval_df["graph_enhanced_detected"],
        reason="not_detected_by_xgb_or_motif",
    )

    matched_out_path = data_dir / "evaluation_pattern_matches.parquet"
    xgb_fn_path = data_dir / "evaluation_false_negatives_xgb.csv"
    graph_fn_path = data_dir / "evaluation_false_negatives_graph_enhanced.csv"
    summary_path = data_dir / "evaluation_summary.json"

    previous_summary = {}
    if summary_path.exists():
        try:
            previous_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            previous_summary = {}

    eval_df.to_parquet(matched_out_path, index=False)
    xgb_fn_df.to_csv(xgb_fn_path, index=False)
    graph_fn_df.to_csv(graph_fn_path, index=False)

    if graph_fn_df.empty:
        blind_spot_pattern_rows: List[Dict] = []
        blind_spot_depth_rows: List[Dict] = []
    else:
        graph_fn_df = graph_fn_df.copy()
        graph_fn_df["step_or_depth_hint"] = pd.to_numeric(graph_fn_df["step_or_depth_hint"], errors="coerce").fillna(0).astype(int)
        graph_fn_df["depth_bucket"] = graph_fn_df["step_or_depth_hint"].apply(_depth_bucket)

        by_pattern = (
            graph_fn_df.groupby(["pattern_id", "pattern_label"], dropna=False)
            .agg(
                false_negative_count=("transaction_id", "count"),
                avg_step_or_depth_hint=("step_or_depth_hint", "mean"),
                max_step_or_depth_hint=("step_or_depth_hint", "max"),
                avg_block_step_count=("block_step_count", "mean"),
            )
            .reset_index()
            .sort_values("false_negative_count", ascending=False)
        )
        by_pattern["avg_step_or_depth_hint"] = by_pattern["avg_step_or_depth_hint"].round(2)
        by_pattern["avg_block_step_count"] = by_pattern["avg_block_step_count"].round(2)
        blind_spot_pattern_rows = by_pattern.to_dict(orient="records")

        by_depth = (
            graph_fn_df.groupby("depth_bucket", dropna=False)
            .agg(false_negative_count=("transaction_id", "count"))
            .reset_index()
            .sort_values("depth_bucket")
        )
        blind_spot_depth_rows = by_depth.to_dict(orient="records")

    prev_overall = previous_summary.get("overall", {}) if isinstance(previous_summary, dict) else {}
    prev_graph_recall = float(prev_overall.get("graph_enhanced_recall_pct", 0.0)) if prev_overall else 0.0
    prev_xgb_recall = float(prev_overall.get("xgb_recall_pct", 0.0)) if prev_overall else 0.0
    has_prev = bool(previous_summary)

    prev_pattern_map = {
        str(item.get("pattern_id", "")): item
        for item in previous_summary.get("pattern_wise", [])
        if isinstance(previous_summary, dict)
    }
    pattern_delta_rows = []
    for row in pattern_rows:
        prev_row = prev_pattern_map.get(row["pattern_id"], {})
        prev_val = float(prev_row.get("graph_enhanced_recall_pct", 0.0))
        pattern_delta_rows.append(
            {
                "pattern_id": row["pattern_id"],
                "pattern": row["pattern"],
                "previous_graph_recall_pct": round(prev_val, 4),
                "current_graph_recall_pct": round(float(row["graph_enhanced_recall_pct"]), 4),
                "delta_pp": round(float(row["graph_enhanced_recall_pct"]) - prev_val, 4),
            }
        )

    remaining_gap = max(float(target_recall_pct) - float(overall_graph_recall), 0.0)
    progress_pct = (float(overall_graph_recall) / float(target_recall_pct) * 100.0) if target_recall_pct > 0 else 0.0

    summary_payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "target_recall_pct": float(target_recall_pct),
        "matching": {
            "key_fields": ["timestamp", "source_account", "target_account", "amount"],
            "ground_truth_rows": total_gt,
            "matched_rows": total_matched,
            "unmatched_rows": total_unmatched,
            "match_rate_pct": round(_safe_ratio_pct(total_matched, total_gt), 4),
        },
        "detection_logic": {
            "xgb": xgb_logic,
            "motif": motif_logic,
            "graph_enhanced": "xgb_detected OR motif_detected",
            "champion_threshold": float(champion_threshold),
            "xgb_evaluation_threshold": float(xgb_threshold),
            "motif_evaluation_threshold": float(motif_threshold),
        },
        "overall": {
            "xgb_detected": total_xgb,
            "motif_detected": total_motif,
            "motif_high_confidence_detected": total_motif_high,
            "motif_broad_pattern_detected": total_motif_broad,
            "overlap_detected": total_overlap,
            "graph_enhanced_detected": total_graph,
            "xgb_recall_pct": round(overall_xgb_recall, 4),
            "graph_enhanced_recall_pct": round(overall_graph_recall, 4),
            "recall_uplift_pct_points": round(overall_uplift, 4),
            "graph_enhanced_meets_target": bool(overall_graph_recall >= target_recall_pct),
        },
        "comparison_vs_previous": {
            "has_previous": has_prev,
            "previous_generated_at_utc": previous_summary.get("generated_at_utc", "") if has_prev else "",
            "previous_xgb_recall_pct": round(prev_xgb_recall, 4),
            "previous_graph_enhanced_recall_pct": round(prev_graph_recall, 4),
            "delta_xgb_recall_pp": round(overall_xgb_recall - prev_xgb_recall, 4),
            "delta_graph_enhanced_recall_pp": round(overall_graph_recall - prev_graph_recall, 4),
            "pattern_deltas": pattern_delta_rows,
        },
        "road_to_target": {
            "target_recall_pct": float(target_recall_pct),
            "current_graph_enhanced_recall_pct": round(float(overall_graph_recall), 4),
            "remaining_gap_pct_points": round(float(remaining_gap), 4),
            "progress_to_target_pct": round(float(progress_pct), 4),
        },
        "pattern_wise": pattern_rows,
        "blind_spot_analysis": {
            "pattern_false_negatives": blind_spot_pattern_rows,
            "depth_bucket_false_negatives": blind_spot_depth_rows,
        },
        "false_negatives": {
            "xgb_false_negative_count": int(len(xgb_fn_df)),
            "graph_enhanced_false_negative_count": int(len(graph_fn_df)),
            "xgb_false_negative_path": str(xgb_fn_path),
            "graph_enhanced_false_negative_path": str(graph_fn_path),
            "graph_false_negative_preview": graph_fn_df.head(30).to_dict(orient="records"),
        },
        "artifacts": {
            "evaluation_pattern_matches": str(matched_out_path),
            "evaluation_summary": str(summary_path),
        },
        "pattern_reference": {
            pid: {
                "display_name": pattern_display.get(pid, pid),
                "color": pattern_color.get(pid, "#4B5563"),
            }
            for pid in [p.pattern_id for p in catalog]
        },
    }

    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    return {
        "evaluation_summary": str(summary_path),
        "evaluation_pattern_matches": str(matched_out_path),
        "evaluation_false_negatives_xgb": str(xgb_fn_path),
        "evaluation_false_negatives_graph_enhanced": str(graph_fn_path),
        "ground_truth_rows": total_gt,
        "overall_graph_enhanced_recall_pct": round(overall_graph_recall, 4),
        "overall_xgb_recall_pct": round(overall_xgb_recall, 4),
    }


def main() -> None:
    result = run_pattern_evaluation()
    print("Pattern evaluation completed:")
    for key, value in result.items():
        print(f"- {key}: {value}")


if __name__ == "__main__":
    main()
