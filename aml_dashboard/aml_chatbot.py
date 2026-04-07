import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

try:
    from ml.graph_upgrade.pattern_catalog import (
        FATF_PATTERNS,
        get_pattern_color_lookup,
        get_pattern_display_lookup,
    )
except ImportError:  # pragma: no cover - fallback for alternate execution paths
    FATF_PATTERNS = []

    def get_pattern_display_lookup() -> Dict[str, str]:
        return {}

    def get_pattern_color_lookup() -> Dict[str, str]:
        return {}


INTENT_QUERY_KPI = "QUERY_KPI"
INTENT_REQUEST_RECOMMENDATION = "REQUEST_RECOMMENDATION"
INTENT_SCENARIO_ANALYSIS = "SCENARIO_ANALYSIS"
INTENT_ALERT_INVESTIGATION = "ALERT_INVESTIGATION"
INTENT_PATTERN_QUERY = "PATTERN_QUERY"
INTENT_EXPORT_REPORT = "EXPORT_REPORT"
INTENT_MODEL_GOVERNANCE = "MODEL_GOVERNANCE"
INTENT_UNKNOWN = "UNKNOWN"


PATTERN_IDS = [p.pattern_id for p in FATF_PATTERNS] if FATF_PATTERNS else [
    "cycle",
    "fan_in",
    "fan_out",
    "bipartite",
    "stack",
    "scatter_gather",
    "gather_scatter",
    "random",
]
PATTERN_DISPLAY = get_pattern_display_lookup() if FATF_PATTERNS else {
    pattern_id: pattern_id.replace("_", " ").title() for pattern_id in PATTERN_IDS
}
PATTERN_COLORS = get_pattern_color_lookup() if FATF_PATTERNS else {
    "cycle": "#0E7A0D",
    "fan_in": "#1D4ED8",
    "fan_out": "#DC2626",
    "bipartite": "#7C3AED",
    "stack": "#C2410C",
    "scatter_gather": "#0891B2",
    "gather_scatter": "#BE185D",
    "random": "#4B5563",
}


def _read_json(path: Path) -> Dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _mock_governance() -> Dict:
    return {
        "dataset": {
            "total_rows": 1_000_000,
            "train_rows": 900_000,
            "test_rows": 100_000,
            "feature_count": 27,
            "positive_rate_train": 0.001,
        },
        "models": {
            "RandomForest": {
                "threshold": 0.2691,
                "recall": 0.8503,
                "fpr": 0.1790,
                "precision": 0.0034,
                "f1": 0.0069,
            },
            "XGBoost": {
                "threshold": 0.5619,
                "recall": 0.8503,
                "fpr": 0.1274,
                "precision": 0.0048,
                "f1": 0.0096,
            },
        },
        "champion": {
            "name": "XGBoost",
            "threshold": 0.5619,
        },
        "architecture_notes": {
            "core": "Tabular ML with RandomForest and XGBoost only; no GNN and no Spark/GraphFrames motif finding.",
            "feature_approach": "Uses proxy features (degree/ratio/velocity) as approximations of graph behavior.",
            "limitations": [
                "Model scores one transaction at a time (1-hop view), so multi-hop structures are only partially represented.",
                "CYCLE/BIPARTITE can be lower-recall because cycle_participation and in_out_amount_ratio are approximate signals, not exact graph motif detection.",
                "High out_degree/fan_out_ratio can also come from legitimate payroll/operational hubs, which can increase false positives.",
            ],
        },
        "feature_importance_top15": [
            {"feature": "time_to_forward_hours", "importance": 0.1183},
            {"feature": "in_degree", "importance": 0.1083},
            {"feature": "out_degree", "importance": 0.0947},
        ],
    }


def _mock_alert_table() -> pd.DataFrame:
    rng = np.random.default_rng(42)

    pos_count = 100
    neg_count = 10_000

    pos_high = rng.uniform(0.62, 0.98, size=85)
    pos_low = rng.uniform(0.01, 0.55, size=15)
    neg_high = rng.uniform(0.62, 0.95, size=1_274)
    neg_low = rng.uniform(0.0001, 0.55, size=neg_count - 1_274)

    probs = np.concatenate([pos_high, pos_low, neg_high, neg_low]).astype(np.float32)
    labels = np.concatenate([
        np.ones(pos_count, dtype=np.int8),
        np.zeros(neg_count, dtype=np.int8),
    ])

    shuffled_idx = rng.permutation(len(probs))
    probs = probs[shuffled_idx]
    labels = labels[shuffled_idx]

    threshold = 0.5619
    flagged = (probs >= threshold).astype(np.int8)

    detected_pattern = np.where(
        labels == 1,
        "bipartite",
        np.where(probs >= 0.8, "cycle", "none"),
    )
    confidence_score = np.where(detected_pattern == "none", 0.0, 1.0).astype(np.float32)

    return pd.DataFrame(
        {
            "transaction_id": np.arange(len(probs), dtype=np.int64),
            "true_label": labels,
            "predicted_prob": probs,
            "risk_score": probs,
            "flagged": flagged,
            "detected_pattern": detected_pattern,
            "confidence_score": confidence_score,
        }
    )


def _normalize_alert_schema(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            {
                "transaction_id": [],
                "true_label": [],
                "predicted_prob": [],
                "risk_score": [],
                "flagged": [],
                "detected_pattern": [],
                "confidence_score": [],
            }
        )

    out = df.copy()

    if "true_label" not in out.columns and "Is Laundering" in out.columns:
        out["true_label"] = out["Is Laundering"]
    if "predicted_prob" not in out.columns:
        if "risk_score" in out.columns:
            out["predicted_prob"] = out["risk_score"]
        elif "Risk Score" in out.columns:
            out["predicted_prob"] = out["Risk Score"]
        else:
            out["predicted_prob"] = 0.0
    if "risk_score" not in out.columns:
        out["risk_score"] = out["predicted_prob"]
    if "transaction_id" not in out.columns:
        out["transaction_id"] = np.arange(len(out), dtype=np.int64)

    out["true_label"] = pd.to_numeric(out["true_label"], errors="coerce").fillna(0).astype(np.int8)
    out["predicted_prob"] = pd.to_numeric(out["predicted_prob"], errors="coerce").fillna(0.0).astype(np.float32)
    out["risk_score"] = pd.to_numeric(out["risk_score"], errors="coerce").fillna(0.0).astype(np.float32)
    out["transaction_id"] = pd.to_numeric(out["transaction_id"], errors="coerce").fillna(-1).astype(np.int64)

    if "flagged" not in out.columns:
        out["flagged"] = 0
    out["flagged"] = pd.to_numeric(out["flagged"], errors="coerce").fillna(0).astype(np.int8)

    if "detected_pattern" not in out.columns:
        out["detected_pattern"] = "none"
    out["detected_pattern"] = out["detected_pattern"].fillna("none").astype(str).str.strip().str.lower()

    if "confidence_score" not in out.columns:
        out["confidence_score"] = 0.0
    out["confidence_score"] = pd.to_numeric(out["confidence_score"], errors="coerce").fillna(0.0).astype(np.float32)

    return out[
        [
            "transaction_id",
            "true_label",
            "predicted_prob",
            "risk_score",
            "flagged",
            "detected_pattern",
            "confidence_score",
        ]
    ]


@st.cache_data(show_spinner=False)
def load_chatbot_data(data_dir: str) -> Tuple[Dict, pd.DataFrame, Dict]:
    data_path = Path(data_dir)
    governance_candidates = [
        data_path / "model_governance.json",
        data_path / "model_registry.json",
    ]

    governance = {}
    governance_source = "mock"
    for candidate in governance_candidates:
        if candidate.exists():
            with open(candidate, "r", encoding="utf-8") as f:
                governance = json.load(f)
            governance_source = candidate.name
            break

    if not governance:
        governance = _mock_governance()

    alert_path = data_path / "alert_table.parquet"
    alert_source = "mock"
    if alert_path.exists():
        try:
            alert_df = pd.read_parquet(alert_path)
            alert_source = alert_path.name
        except Exception:
            alert_df = _mock_alert_table()
    else:
        alert_df = _mock_alert_table()

    alert_df = _normalize_alert_schema(alert_df)

    meta = {
        "using_mock_governance": governance_source == "mock",
        "using_mock_alert": alert_source == "mock",
        "governance_source": governance_source,
        "alert_source": alert_source,
    }
    return governance, alert_df, meta


def classify_intent(user_input: str) -> str:
    text = user_input.lower().strip()

    if "pattern" in text or "รูปแบบ" in text:
        return INTENT_PATTERN_QUERY

    if _extract_requested_pattern(user_input) is not None:
        return INTENT_PATTERN_QUERY

    if any(k in text for k in ["threshold", "scenario", "simulate", "what if", "จำลอง", "ปรับ"]):
        if re.search(r"\d+(?:\.\d+)?\s*%?", text):
            return INTENT_SCENARIO_ANALYSIS

    if any(k in text for k in ["governance", "champion", "challenger", "architecture", "model"]):
        return INTENT_MODEL_GOVERNANCE

    if any(k in text for k in ["export", "report", "download", "ส่งออก", "รายงาน"]):
        return INTENT_EXPORT_REPORT

    if any(k in text for k in ["investigate", "investigation", "alert", "case", "flagged", "สืบสวน", "เตือน"]):
        return INTENT_ALERT_INVESTIGATION

    if any(k in text for k in ["recommend", "recommendation", "action", "แนะนำ", "ควรทำ"]):
        return INTENT_REQUEST_RECOMMENDATION

    if any(k in text for k in ["kpi", "recall", "fpr", "precision", "f1", "performance", "ผลลัพธ์"]):
        return INTENT_QUERY_KPI

    return INTENT_UNKNOWN


def _extract_requested_pattern(user_input: str) -> Optional[str]:
    text = user_input.lower().strip()

    alias_map = {
        "fan out": "fan_out",
        "fan-out": "fan_out",
        "fanout": "fan_out",
        "fan in": "fan_in",
        "fan-in": "fan_in",
        "fanin": "fan_in",
        "scatter gather": "scatter_gather",
        "scatter-gather": "scatter_gather",
        "gather scatter": "gather_scatter",
        "gather-scatter": "gather_scatter",
    }
    for alias, canonical in alias_map.items():
        if alias in text:
            return canonical

    for pattern_id in PATTERN_IDS:
        if pattern_id in text:
            return pattern_id

    return None


def _extract_threshold_from_text(user_input: str, fallback: float) -> float:
    matches = re.findall(r"(\d+(?:\.\d+)?)\s*(%)?", user_input)
    if not matches:
        return fallback

    for raw_value, pct in reversed(matches):
        value = float(raw_value)
        if pct == "%":
            value = value / 100.0
        elif value > 1.0 and value <= 100.0:
            value = value / 100.0

        if 0.0 <= value <= 1.0:
            return value

    return fallback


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
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    flagged_rate = float(np.mean(pred)) if len(pred) > 0 else 0.0

    return {
        "threshold": float(threshold),
        "recall": float(recall),
        "fpr": float(fpr),
        "precision": float(precision),
        "f1": float(f1),
        "flagged_rate": float(flagged_rate),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


@st.cache_data(show_spinner=False)
def _load_transaction_account_map(data_dir: str) -> pd.DataFrame:
    data_path = Path(data_dir)
    root_dir = data_path.parent.parent
    trans_csv = root_dir / "IBM Transactions for Anti Money Laundering (AML)" / "LI-Small_Trans.csv"

    if not trans_csv.exists():
        return pd.DataFrame({"transaction_id": [], "From Account": []})

    trans = pd.read_csv(trans_csv, usecols=["Timestamp", "Account", "Account.1"])
    trans["Timestamp"] = pd.to_datetime(trans["Timestamp"], errors="coerce")
    trans = trans.dropna(subset=["Timestamp"]).sort_values("Timestamp").reset_index(drop=True)
    trans["transaction_id"] = np.arange(len(trans), dtype=np.int64)
    trans = trans.rename(columns={"Account": "From Account", "Account.1": "To Account"})
    trans["From Account"] = trans["From Account"].astype(str)
    return trans[["transaction_id", "From Account"]]


def _derive_pattern_label(risk_score: float, true_label: int) -> str:
    if int(true_label) == 1:
        return "BIPARTITE/CYCLE"
    if risk_score >= 0.85:
        return "BIPARTITE Proxy"
    if risk_score >= 0.65:
        return "CYCLE Proxy"
    return "Layering Proxy"


def _prepare_sar_high_risk_rows(alert_df: pd.DataFrame, data_dir: Path, top_n: int = 5) -> pd.DataFrame:
    ranked = alert_df.sort_values("predicted_prob", ascending=False).head(top_n).copy()

    if "From Account" in ranked.columns:
        ranked["Account ID"] = ranked["From Account"].astype(str)
    elif "transaction_id" in ranked.columns:
        account_map = _load_transaction_account_map(str(data_dir))
        if not account_map.empty:
            ranked = ranked.merge(account_map, on="transaction_id", how="left")
            ranked["Account ID"] = ranked["From Account"].fillna("UNKNOWN").astype(str)
        else:
            ranked["Account ID"] = ranked["transaction_id"].astype(str)
    else:
        ranked["Account ID"] = "UNKNOWN"

    ranked["Risk Score"] = ranked["predicted_prob"].astype(float)

    if "detected_pattern" not in ranked.columns:
        ranked["detected_pattern"] = "none"
    if "confidence_score" not in ranked.columns:
        ranked["confidence_score"] = 0.0

    ranked["Pattern ID"] = ranked["detected_pattern"].fillna("none").astype(str).str.strip().str.lower()
    ranked["Pattern"] = ranked["Pattern ID"].map(PATTERN_DISPLAY).fillna("None")
    ranked["Pattern Color"] = ranked["Pattern ID"].map(PATTERN_COLORS).fillna("#4B5563")
    ranked["Pattern Confidence"] = pd.to_numeric(ranked["confidence_score"], errors="coerce").fillna(0.0).astype(float)

    if "motif_confidence_tier" not in ranked.columns:
        ranked["motif_confidence_tier"] = np.where(
            ranked["Pattern Confidence"] >= 0.9,
            "high_confidence",
            np.where(ranked["Pattern Confidence"] > 0.0, "broad_pattern", "none"),
        )
    ranked["motif_confidence_tier"] = ranked["motif_confidence_tier"].fillna("none").astype(str)
    ranked["Motif Tier"] = ranked["motif_confidence_tier"].str.replace("_", " ").str.title()
    ranked["Review Priority"] = ranked["motif_confidence_tier"].map(
        {
            "high_confidence": "P1 - Immediate Review",
            "broad_pattern": "P2 - Secondary Queue",
            "none": "P3 - Model-Only",
        }
    ).fillna("P3 - Model-Only")

    ranked["Deterministic Confirmation"] = ranked.apply(
        lambda row: (
            "Confirmed by High-Confidence Motif Logic"
            if (str(row["Pattern ID"]) != "none" and str(row["motif_confidence_tier"]) == "high_confidence")
            else (
                "Matched by Broad-Pattern Motif (secondary queue)"
                if str(row["Pattern ID"]) != "none"
                else "Not confirmed by deterministic motif logic"
            )
        ),
        axis=1,
    )

    return ranked[
        [
            "Account ID",
            "Risk Score",
            "Pattern",
            "Pattern Color",
            "Pattern Confidence",
            "Motif Tier",
            "Review Priority",
            "Deterministic Confirmation",
        ]
    ]


def _build_sar_pdf(
    governance: Dict,
    alert_df: pd.DataFrame,
    labels: np.ndarray,
    probs: np.ndarray,
    data_dir: Path,
) -> Tuple[Optional[bytes], Optional[str], Optional[Path], Optional[str]]:
    try:
        from fpdf import FPDF
    except Exception:
        return None, None, None, "Missing dependency: install fpdf using command pip install fpdf"

    champion_name, champion_metrics, champion_threshold = _get_champion_context(governance)
    current = _compute_metrics(labels, probs, champion_threshold)
    recall = float(champion_metrics.get("recall", current["recall"]))
    fpr = float(champion_metrics.get("fpr", current["fpr"]))

    threshold_summary = _read_json(data_dir / "threshold_optimization_summary.json")
    evaluation_summary = _read_json(data_dir / "evaluation_summary.json")
    scaled_motif_cal = threshold_summary.get("scaled_motif_calibration", {}) if threshold_summary else {}
    sweet_spot = scaled_motif_cal.get("sweet_spot", {}) if scaled_motif_cal else {}
    executive_options = scaled_motif_cal.get("executive_options", []) if scaled_motif_cal else []

    top_rows = _prepare_sar_high_risk_rows(alert_df, data_dir, top_n=5)

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, "SUSPICIOUS ACTIVITY REPORT (SAR)", 0, 1, "C")
    pdf.set_font("Arial", "", 10)
    pdf.cell(0, 6, f"Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC", 0, 1, "R")

    pdf.ln(2)
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Section I: Governance", 0, 1)
    pdf.set_font("Arial", "", 11)
    pdf.multi_cell(
        0,
        7,
        (
            f"Active Model: {champion_name}\n"
            f"Recall: {recall:.2%}\n"
            f"FPR: {fpr:.2%}\n"
            f"Threshold: {champion_threshold:.4f}"
        ),
    )

    pdf.ln(1)
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Section II: Narrative", 0, 1)
    pdf.set_font("Arial", "", 11)
    narrative = (
        "This report detected suspicious behavior aligned with FATF Typology "
        "(Bipartite/Cycle) where observed risk is above the configured threshold. "
        "The flagged activities require analyst review for potential SAR escalation."
    )
    pdf.multi_cell(0, 7, narrative)

    pdf.ln(1)
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Section III: High-Risk Table", 0, 1)

    col_widths = [40, 22, 58, 28, 32]
    headers = ["Account ID", "Risk", "Pattern", "Motif Tier", "Priority"]
    pdf.set_font("Arial", "B", 10)
    for width, header in zip(col_widths, headers):
        pdf.cell(width, 8, header, 1, 0, "C")
    pdf.ln(8)

    pdf.set_font("Arial", "", 10)
    for _, row in top_rows.iterrows():
        account_id = str(row["Account ID"])[:22]
        risk_score = f"{float(row['Risk Score']):.4f}"
        pattern = f"{str(row['Pattern'])} ({float(row['Pattern Confidence']):.2f})"[:30]
        motif_tier = str(row["Motif Tier"])[:16]
        priority = str(row["Review Priority"])[:20]

        pdf.cell(col_widths[0], 8, account_id, 1, 0)
        pdf.cell(col_widths[1], 8, risk_score, 1, 0, "R")
        pdf.cell(col_widths[2], 8, pattern, 1, 0)
        pdf.cell(col_widths[3], 8, motif_tier, 1, 0)
        pdf.cell(col_widths[4], 8, priority, 1, 1)

    pdf.ln(1)
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Section IV: Deterministic Confirmation", 0, 1)
    pdf.set_font("Arial", "", 10)
    for _, row in top_rows.iterrows():
        account_id = str(row["Account ID"])[:24]
        confirmation = str(row["Deterministic Confirmation"])
        pdf.multi_cell(0, 6, f"- {account_id}: {confirmation}")

    pdf.ln(1)
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Section V: Final Calibration Sweet Spot", 0, 1)
    pdf.set_font("Arial", "", 10)

    if sweet_spot:
        pdf.multi_cell(
            0,
            6,
            (
                f"XGB Threshold: {float(threshold_summary.get('selected_threshold', champion_threshold)):.4f}\n"
                f"Motif Confidence Threshold: {float(sweet_spot.get('motif_confidence_threshold', 0.9)):.4f}\n"
                f"Ground-Truth Recall (Graph-Enhanced): {float(sweet_spot.get('graph_recall_ground_truth', 0.0)):.2%}\n"
                f"Operational Precision: {float(sweet_spot.get('precision', 0.0)):.2%}\n"
                f"Workload (Flagged Rate): {float(sweet_spot.get('flagged_rate', 0.0)):.2%}\n"
                f"High-Confidence Queue: {int(sweet_spot.get('high_confidence_alerts', 0)):,} alerts\n"
                f"Broad-Pattern Queue: {int(sweet_spot.get('broad_pattern_alerts', 0)):,} alerts"
            ),
        )
    else:
        overall_eval = evaluation_summary.get("overall", {}) if evaluation_summary else {}
        pdf.multi_cell(
            0,
            6,
            (
                f"Current Recall: {float(overall_eval.get('graph_enhanced_recall_pct', 0.0)) / 100.0:.2%}\n"
                f"Current Precision: {current['precision']:.2%}\n"
                f"Current Workload (Flagged Rate): {current['flagged_rate']:.2%}"
            ),
        )

    if executive_options:
        pdf.ln(1)
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, "Section VI: Executive Tradeoff Options", 0, 1)
        pdf.set_font("Arial", "", 10)
        for option in executive_options[:3]:
            pdf.multi_cell(
                0,
                6,
                (
                    f"- {str(option.get('label', 'option')).replace('_', ' ').title()}: "
                    f"Threshold {float(option.get('motif_confidence_threshold', 0.0)):.4f}, "
                    f"Recall {float(option.get('graph_recall_ground_truth', 0.0)):.2%}, "
                    f"Workload {float(option.get('flagged_rate', 0.0)):.2%}, "
                    f"Precision {float(option.get('precision', 0.0)):.2%}, "
                    f"Workload Reduction {float(option.get('workload_reduction_pct', 0.0)):.2f}%"
                ),
            )

    pdf.set_y(-15)
    pdf.set_font("Arial", "I", 8)
    pdf.cell(0, 8, "CONFIDENTIAL: Unauthorized disclosure is prohibited", 0, 0, "C")

    raw = pdf.output(dest="S")
    if isinstance(raw, str):
        pdf_bytes = raw.encode("latin-1", errors="replace")
    elif isinstance(raw, bytearray):
        pdf_bytes = bytes(raw)
    else:
        pdf_bytes = raw

    file_name = f"SAR_Report_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.pdf"
    out_path = data_dir / file_name
    out_path.write_bytes(pdf_bytes)
    return pdf_bytes, file_name, out_path, None


def _get_champion_context(governance: Dict) -> Tuple[str, Dict, float]:
    models = governance.get("models", {})
    champion = governance.get("champion", {})
    champion_name = champion.get("name", "Unknown")
    if champion_name not in models and len(models) > 0:
        champion_name = next(iter(models.keys()))
    champion_metrics = models.get(champion_name, {})
    champion_threshold = float(champion.get("threshold", champion_metrics.get("threshold", 0.50)))
    return champion_name, champion_metrics, champion_threshold


def _status_label(metric_name: str, value: float) -> str:
    if metric_name == "recall":
        return "Pass" if value >= 0.85 else "Below Target"
    if metric_name == "fpr":
        return "Pass" if value <= 0.20 else "Below Target"
    return "Informational"


def _format_metric_table(metrics: Dict[str, float]) -> str:
    return (
        "| KPI | Value | Target | Status |\n"
        "|---|---:|---:|---|\n"
        f"| Recall | {metrics['recall']:.2%} | >= 85% | {_status_label('recall', metrics['recall'])} |\n"
        f"| FPR | {metrics['fpr']:.2%} | <= 20% | {_status_label('fpr', metrics['fpr'])} |\n"
        f"| Precision | {metrics['precision']:.2%} | Higher is better | Informational |\n"
        f"| F1 Score | {metrics['f1']:.2%} | Higher is better | Informational |\n"
        f"| Flagged Rate | {metrics['flagged_rate']:.2%} | <= 15% (workload guide) | Informational |"
    )


def _handle_query_kpi(governance: Dict, labels: np.ndarray, probs: np.ndarray) -> str:
    champion_name, champion_metrics, champion_threshold = _get_champion_context(governance)
    current = _compute_metrics(labels, probs, champion_threshold)

    baseline_recall = float(champion_metrics.get("recall", current["recall"]))
    baseline_fpr = float(champion_metrics.get("fpr", current["fpr"]))

    return (
        f"### รายงานดัชนีชี้วัดประสิทธิภาพ ({champion_name})\n"
        f"ค่าธรณีตัดสินใจอ้างอิงปัจจุบัน: **{champion_threshold:.4f}**\n\n"
        f"{_format_metric_table(current)}\n\n"
        "สรุปตามทะเบียนโมเดล:\n"
        f"- Recall อ้างอิง: **{baseline_recall:.2%}** ({_status_label('recall', baseline_recall)})\n"
        f"- FPR อ้างอิง: **{baseline_fpr:.2%}** ({_status_label('fpr', baseline_fpr)})"
    )


def _handle_recommendation(governance: Dict, labels: np.ndarray, probs: np.ndarray) -> str:
    _, _, champion_threshold = _get_champion_context(governance)
    current = _compute_metrics(labels, probs, champion_threshold)

    lines: List[str] = ["### ข้อเสนอแนะเชิงกำกับดูแล"]

    if current["recall"] < 0.85:
        lines.append(
            "- ค่า Recall ต่ำกว่าเป้าหมาย FATF (85%): แนะนำให้ **ลด threshold ทีละ 0.01-0.03** และติดตาม FPR ทุกครั้ง"
        )
        lines.append(
            "- พบ Pattern Gap ด้าน BIPARTITE: ค่าการตรวจจับอาจต่ำกว่า pattern อื่น เนื่องจากใช้ proxy features แทน motif traversal แบบตรงตัว"
        )
    elif current["fpr"] > 0.20:
        lines.append(
            "- ค่า FPR สูงเกิน 20%: แนะนำให้ **เพิ่ม threshold ทีละ 0.01-0.02** เพื่อลด false positives และภาระการตรวจสอบ"
        )
    else:
        lines.append("- Recall และ FPR อยู่ในกรอบเป้าหมาย แนะนำให้คง threshold ปัจจุบันเป็นค่าอ้างอิงหลัก")

    if current["precision"] < 0.005:
        lines.append("- Precision ยังอยู่ในระดับต่ำ: พิจารณาเพิ่ม threshold เล็กน้อย โดยคงเงื่อนไข Recall ไม่ต่ำกว่า 85%")

    lines.append(
        "- หมายเหตุเชิงสถาปัตยกรรม: ระบบเป็น Tabular Proxy (1-hop view) จึงอาจครอบคลุมสัญญาณ multi-hop CYCLE/BIPARTITE ได้ไม่ครบถ้วน"
    )
    return "\n".join(lines)


def _handle_scenario(user_input: str, governance: Dict, labels: np.ndarray, probs: np.ndarray) -> str:
    _, _, champion_threshold = _get_champion_context(governance)
    test_threshold = _extract_threshold_from_text(user_input, champion_threshold)

    baseline = _compute_metrics(labels, probs, champion_threshold)
    scenario = _compute_metrics(labels, probs, test_threshold)

    delta_recall = scenario["recall"] - baseline["recall"]
    delta_fpr = scenario["fpr"] - baseline["fpr"]

    return (
        "### รายงานการจำลองสถานการณ์ (Scenario Analysis)\n"
        f"Threshold อ้างอิง: **{champion_threshold:.4f}**\n"
        f"Threshold ที่ร้องขอ: **{test_threshold:.4f}**\n\n"
        "| Metric | Baseline | Scenario | Delta |\n"
        "|---|---:|---:|---:|\n"
        f"| Recall | {baseline['recall']:.2%} | {scenario['recall']:.2%} | {delta_recall:+.2%} |\n"
        f"| FPR | {baseline['fpr']:.2%} | {scenario['fpr']:.2%} | {delta_fpr:+.2%} |\n"
        f"| Precision | {baseline['precision']:.2%} | {scenario['precision']:.2%} | {scenario['precision'] - baseline['precision']:+.2%} |\n"
        f"| Flagged Rate | {baseline['flagged_rate']:.2%} | {scenario['flagged_rate']:.2%} | {scenario['flagged_rate'] - baseline['flagged_rate']:+.2%} |\n\n"
        "ผลการจำลองคำนวณจาก alert_table.parquet โดยตรงภายใต้กฎเชิงระบบ (rule-based, no external API)."
    )


def _handle_pattern_query(user_input: str, alert_df: pd.DataFrame) -> str:
    requested = _extract_requested_pattern(user_input)

    pattern_series = alert_df["detected_pattern"].fillna("none").astype(str).str.strip().str.lower()
    matched = pattern_series[pattern_series.isin(PATTERN_IDS)]
    total_detected = int(matched.shape[0])

    if requested is not None:
        count = int((pattern_series == requested).sum())
        confidence_mean = float(
            alert_df.loc[pattern_series == requested, "confidence_score"].astype(float).mean()
            if count > 0
            else 0.0
        )
        pattern_color = PATTERN_COLORS.get(requested, "#4B5563")
        return (
            "### รายงานผลการตรวจจับ Pattern แบบ Deterministic\n"
            f"Pattern ที่ร้องขอ: **{PATTERN_DISPLAY.get(requested, requested)}**\n"
            f"Pattern Color: **{pattern_color}**\n"
            f"จำนวนเคสที่ตรวจพบ: **{count:,}** รายการ\n"
            f"Confidence Score เฉลี่ย: **{confidence_mean:.2f}**\n\n"
            "หมายเหตุ: Scaled Motif Mode แยกเป็น High-Confidence และ Broad-Pattern เพื่อนำไปจัดลำดับการตรวจสอบ"
        )

    rows = []
    for pattern_id in PATTERN_IDS:
        count = int((pattern_series == pattern_id).sum())
        rows.append((pattern_id, count))

    lines = [
        "### รายงานการกระจาย Pattern (8 FATF Patterns)",
        f"จำนวนเคสที่ตรวจพบรวม: **{total_detected:,}** รายการ",
        "",
        "| Pattern | Color | Cases |",
        "|---|---|---:|",
    ]
    for pattern_id, count in rows:
        lines.append(
            f"| {PATTERN_DISPLAY.get(pattern_id, pattern_id)} | {PATTERN_COLORS.get(pattern_id, '#4B5563')} | {count:,} |"
        )

    return "\n".join(lines)


def _handle_alert_investigation(
    governance: Dict,
    alert_df: pd.DataFrame,
    labels: np.ndarray,
    probs: np.ndarray,
    selected_pattern: str = "all",
) -> str:
    _, _, champion_threshold = _get_champion_context(governance)
    metrics = _compute_metrics(labels, probs, champion_threshold)

    work = alert_df[["transaction_id", "true_label", "predicted_prob"]].copy()
    work["flagged_now"] = (work["predicted_prob"] >= champion_threshold).astype(np.int8)

    if selected_pattern != "all" and "detected_pattern" in alert_df.columns:
        pattern_mask = alert_df["detected_pattern"].fillna("none").astype(str).str.lower() == selected_pattern.lower()
        work = work.loc[pattern_mask.values].copy()

    flagged = work[work["flagged_now"] == 1]
    top_cases = flagged.sort_values("predicted_prob", ascending=False).head(5)

    lines = [
        "### สรุปการตรวจสอบรายการแจ้งเตือน",
        f"- Pattern Filter: **{PATTERN_DISPLAY.get(selected_pattern, selected_pattern) if selected_pattern != 'all' else 'All Patterns'}**",
        f"- Threshold ที่ใช้งาน: **{champion_threshold:.4f}**",
        f"- จำนวนธุรกรรมที่ถูกแจ้งเตือน: **{int(flagged.shape[0]):,}**",
        f"- True Positives (ประมาณการ): **{metrics['tp']:,}**",
        f"- False Positives (ประมาณการ): **{metrics['fp']:,}**",
        "",
        "รายการเสี่ยงสูง 5 อันดับแรก:",
    ]

    if top_cases.empty:
        lines.append("- ไม่พบรายการแจ้งเตือนใน threshold ปัจจุบัน")
    else:
        lines.append("| transaction_id | predicted_prob | true_label |")
        lines.append("|---:|---:|---:|")
        for _, row in top_cases.iterrows():
            lines.append(
                f"| {int(row['transaction_id'])} | {float(row['predicted_prob']):.4f} | {int(row['true_label'])} |"
            )

    return "\n".join(lines)


def _handle_export_report(
    governance: Dict,
    alert_df: pd.DataFrame,
    labels: np.ndarray,
    probs: np.ndarray,
    data_dir: Path,
) -> Tuple[str, Optional[Dict[str, Any]]]:
    champion_name, _, champion_threshold = _get_champion_context(governance)
    metrics = _compute_metrics(labels, probs, champion_threshold)

    pdf_bytes, file_name, out_path, error_message = _build_sar_pdf(
        governance, alert_df, labels, probs, data_dir
    )

    if error_message is not None:
        return (
            "### Export Report\n"
            "ไม่สามารถสร้าง SAR PDF ได้ในตอนนี้\n\n"
            f"เหตุผล: {error_message}\n"
            "โปรดติดตั้งไลบรารีก่อน แล้วลองใหม่: pip install fpdf",
            None,
        )

    pattern_series = alert_df.get("detected_pattern", pd.Series(["none"] * len(alert_df), index=alert_df.index))
    pattern_series = pattern_series.fillna("none").astype(str).str.strip().str.lower()
    confidence_series = pd.to_numeric(alert_df.get("confidence_score", 0.0), errors="coerce").fillna(0.0)
    tier_series = alert_df.get("motif_confidence_tier")
    if tier_series is None:
        tier_series = pd.Series(
            np.where(confidence_series >= 0.9, "high_confidence", np.where(confidence_series > 0.0, "broad_pattern", "none")),
            index=alert_df.index,
        )
    else:
        tier_series = tier_series.fillna("none").astype(str)

    deterministic_confirmed = int(((pattern_series != "none") & (tier_series == "high_confidence")).sum())
    broad_pattern_count = int(((pattern_series != "none") & (tier_series == "broad_pattern")).sum())

    threshold_summary = _read_json(data_dir / "threshold_optimization_summary.json")
    scaled_motif_cal = threshold_summary.get("scaled_motif_calibration", {}) if threshold_summary else {}
    sweet_spot = scaled_motif_cal.get("sweet_spot", {}) if scaled_motif_cal else {}

    response_text = (
        "### Export Report\n"
        "SAR PDF ถูกสร้างเรียบร้อยแล้ว\n\n"
        f"- File: **{out_path}**\n"
        f"- Champion: **{champion_name}**\n"
        f"- Threshold: **{champion_threshold:.4f}**\n"
        f"- Recall: **{metrics['recall']:.2%}**\n"
        f"- FPR: **{metrics['fpr']:.2%}**\n"
        f"- High-Confidence Motif Queue: **{deterministic_confirmed:,}**\n"
        f"- Broad-Pattern Queue: **{broad_pattern_count:,}**\n"
        f"- Sweet Spot Motif Threshold: **{float(sweet_spot.get('motif_confidence_threshold', threshold_summary.get('selected_motif_confidence_threshold', 0.9))):.4f}**\n"
        f"- Sweet Spot GT Recall: **{float(sweet_spot.get('graph_recall_ground_truth', 0.0)):.2%}**\n"
        f"- Sweet Spot Workload: **{float(sweet_spot.get('flagged_rate', 0.0)):.2%}**"
    )

    download_payload = {
        "label": "Download SAR PDF",
        "file_name": file_name,
        "mime": "application/pdf",
        "data": pdf_bytes,
    }
    return response_text, download_payload


def _handle_model_governance(governance: Dict) -> str:
    models = governance.get("models", {})
    champion_name, _, champion_threshold = _get_champion_context(governance)

    lines = [
        "### รายงาน Model Governance",
        f"Champion Model: **{champion_name}** (Threshold **{champion_threshold:.4f}**)",
        "",
        "| Model | Threshold | Recall | FPR | Precision | F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for model_name, metric in models.items():
        lines.append(
            f"| {model_name} | {float(metric.get('threshold', 0.0)):.4f} | "
            f"{float(metric.get('recall', 0.0)):.2%} | {float(metric.get('fpr', 0.0)):.2%} | "
            f"{float(metric.get('precision', 0.0)):.2%} | {float(metric.get('f1', 0.0)):.2%} |"
        )

    arch = governance.get("architecture_notes", {})
    lines.append("")
    lines.append("**Architecture Limitations: Tabular Proxy vs Graph Motif**")
    if arch.get("core"):
        lines.append(f"- {arch['core']}")
    if arch.get("feature_approach"):
        lines.append(f"- {arch['feature_approach']}")
    for item in arch.get("limitations", []):
        lines.append(f"- {item}")

    return "\n".join(lines)


def generate_response_payload(
    user_input: str,
    governance: Dict,
    alert_df: pd.DataFrame,
    data_dir: Path,
    selected_pattern: str = "all",
) -> Dict[str, Any]:
    intent = classify_intent(user_input)
    labels = alert_df["true_label"].to_numpy(dtype=np.int8)
    probs = alert_df["predicted_prob"].to_numpy(dtype=np.float32)

    if intent == INTENT_QUERY_KPI:
        return {"text": _handle_query_kpi(governance, labels, probs)}
    if intent == INTENT_REQUEST_RECOMMENDATION:
        return {"text": _handle_recommendation(governance, labels, probs)}
    if intent == INTENT_SCENARIO_ANALYSIS:
        return {"text": _handle_scenario(user_input, governance, labels, probs)}
    if intent == INTENT_PATTERN_QUERY:
        return {"text": _handle_pattern_query(user_input, alert_df)}
    if intent == INTENT_ALERT_INVESTIGATION:
        return {
            "text": _handle_alert_investigation(
                governance,
                alert_df,
                labels,
                probs,
                selected_pattern=selected_pattern,
            )
        }
    if intent == INTENT_EXPORT_REPORT:
        text, download = _handle_export_report(governance, alert_df, labels, probs, data_dir)
        payload = {"text": text}
        if download is not None:
            payload["download"] = download
        return payload
    if intent == INTENT_MODEL_GOVERNANCE:
        return {"text": _handle_model_governance(governance)}

    return {
        "text": (
            "ฉันตอบได้เฉพาะข้อมูลในระบบ (No-API) ตามขอบเขตโครงการ:\n"
            "- KPI / Recall / FPR\n"
            "- Recommendations\n"
            "- Scenario Analysis (ใส่ threshold ได้)\n"
            "- Pattern Intelligence (8 FATF Patterns)\n"
            "- Alert Investigation\n"
            "- Export Report\n"
            "- Model Governance"
        )
    }


def generate_response(
    user_input: str,
    governance: Dict,
    alert_df: pd.DataFrame,
    data_dir: Path,
    selected_pattern: str = "all",
) -> str:
    payload = generate_response_payload(
        user_input,
        governance,
        alert_df,
        data_dir,
        selected_pattern=selected_pattern,
    )
    return str(payload.get("text", ""))


def run_chatbot_ui(base_dir: Optional[str] = None, in_sidebar: bool = False, selected_pattern: str = "all") -> None:
    if base_dir is None:
        app_dir = Path(__file__).resolve().parent
    else:
        app_dir = Path(base_dir)
    data_dir = app_dir / "data"

    governance, alert_df, meta = load_chatbot_data(str(data_dir))

    ui = st.sidebar if in_sidebar else st

    if in_sidebar:
        ui.divider()
        ui.subheader("AML Assistant Chatbot")
        ui.caption("AML Decision Support System พร้อมให้ข้อมูลสำหรับงานกำกับดูแลและการตรวจสอบภายใน")
        active_color = PATTERN_COLORS.get(selected_pattern, "#4B5563")
        ui.caption(
            f"Active Pattern Filter: {PATTERN_DISPLAY.get(selected_pattern, selected_pattern)} ({active_color})"
        )

    if meta["using_mock_governance"] or meta["using_mock_alert"]:
        ui.warning(
            "ระบบกำลังใช้ข้อมูลจำลองบางส่วน เนื่องจากไม่พบไฟล์จริงครบถ้วน"
            f" (governance={meta['governance_source']}, alert={meta['alert_source']})."
        )

    session_key = "aml_chat_messages"
    if session_key not in st.session_state:
        st.session_state[session_key] = [
            {
                "role": "assistant",
                "content": (
                    "ระบบสนับสนุนการตัดสินใจ AML (AML Decision Support System) พร้อมให้ข้อมูล\n\n"
                    "ตัวอย่างคำถามที่รองรับ:\n"
                    "- KPI ล่าสุดเป็นอย่างไร\n"
                    "- ขอข้อเสนอแนะการปรับ threshold\n"
                    "- จำลอง threshold 0.58\n"
                    "- สรุป model governance\n"
                    "- export report"
                ),
            }
        ]

    if in_sidebar:
        history_box = ui.container(height=420, border=True)
        with history_box:
            for idx, message in enumerate(st.session_state[session_key]):
                role_label = "User" if message["role"] == "user" else "AML Assistant"
                st.markdown(f"**{role_label}**")
                st.markdown(message["content"])
                download = message.get("download")
                if download:
                    st.download_button(
                        label=download.get("label", "Download file"),
                        data=download.get("data", b""),
                        file_name=download.get("file_name", "report.pdf"),
                        mime=download.get("mime", "application/octet-stream"),
                        key=f"chat_download_sidebar_{idx}_{download.get('file_name', 'file')}",
                    )
                if idx < len(st.session_state[session_key]) - 1:
                    st.divider()

        with ui.form(key="chat_form", clear_on_submit=True):
            user_input = st.text_input("ระบุคำถามด้าน AML/KPI/Governance:")
            submit_button = st.form_submit_button(label="Submit")

        if submit_button:
            cleaned_input = user_input.strip()
            if not cleaned_input:
                ui.warning("กรุณาระบุคำถามก่อนส่งแบบฟอร์ม")
                return

            st.session_state[session_key].append({"role": "user", "content": cleaned_input})
            payload = generate_response_payload(
                cleaned_input,
                governance,
                alert_df,
                data_dir,
                selected_pattern=selected_pattern,
            )

            assistant_message: Dict[str, Any] = {
                "role": "assistant",
                "content": payload.get("text", ""),
            }
            if "download" in payload:
                assistant_message["download"] = payload["download"]
            st.session_state[session_key].append(assistant_message)
            st.rerun()
        return

    for idx, message in enumerate(st.session_state[session_key]):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            download = message.get("download")
            if download:
                st.download_button(
                    label=download.get("label", "Download file"),
                    data=download.get("data", b""),
                    file_name=download.get("file_name", "report.pdf"),
                    mime=download.get("mime", "application/octet-stream"),
                    key=f"chat_download_main_{idx}_{download.get('file_name', 'file')}",
                )

    prompt = st.chat_input("พิมพ์คำถาม AML ที่ต้องการ...")
    if not prompt:
        return

    st.session_state[session_key].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    payload = generate_response_payload(
        prompt,
        governance,
        alert_df,
        data_dir,
        selected_pattern=selected_pattern,
    )
    assistant_message: Dict[str, Any] = {"role": "assistant", "content": payload.get("text", "")}
    if "download" in payload:
        assistant_message["download"] = payload["download"]

    st.session_state[session_key].append(assistant_message)

    with st.chat_message("assistant"):
        st.markdown(assistant_message["content"])
        if "download" in assistant_message:
            download = assistant_message["download"]
            st.download_button(
                label=download.get("label", "Download file"),
                data=download.get("data", b""),
                file_name=download.get("file_name", "report.pdf"),
                mime=download.get("mime", "application/octet-stream"),
                key=f"chat_download_main_live_{len(st.session_state[session_key])}",
            )