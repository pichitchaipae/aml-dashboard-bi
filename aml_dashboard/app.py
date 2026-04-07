import streamlit as st
import pandas as pd
import numpy as np
import os
import json
from datetime import datetime
from pathlib import Path
import streamlit.components.v1 as components
import aml_chatbot
from ml import graph_viz
from ml.graph_upgrade.pattern_catalog import FATF_PATTERNS
from ml.graph_upgrade.gnn_ready_features import build_gnn_ready_features
from ml.graph_upgrade.motif_scoring import run_motif_scoring
from ml.graph_upgrade.optimize_thresholds import run_threshold_optimization
from ml.graph_upgrade.pattern_evaluation import run_pattern_evaluation
from ml.rule_engine import AMLRuleEngine, load_alert_data

st.set_page_config(page_title="AML Management Dashboard", layout="wide")


@st.cache_data(show_spinner=False)
def load_governance_data(governance_path: str) -> dict:
    if not os.path.exists(governance_path):
        return {}
    with open(governance_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


PATTERN_OPTIONS = ["all"] + [p.pattern_id for p in FATF_PATTERNS]
PATTERN_LABELS = {"all": "All Patterns"}
PATTERN_LABELS.update({p.pattern_id: p.display_name for p in FATF_PATTERNS})
PATTERN_COLORS = {p.pattern_id: p.color_hex for p in FATF_PATTERNS}

DEPLOYMENT_MODE_OPTIONS = [
    "Balanced (Recommended)",
    "High Recall (95%+)",
    "Minimum Workload (>=85% Recall)",
    "Auto Sweet Spot",
]


def _select_motif_threshold_from_mode(threshold_payload: dict, deployment_mode: str) -> tuple[float, str]:
    base_threshold = _safe_float(threshold_payload.get("selected_motif_confidence_threshold", 0.93), 0.93)
    scaled_cal = threshold_payload.get("scaled_motif_calibration", {}) if isinstance(threshold_payload, dict) else {}
    options = scaled_cal.get("executive_options", []) if isinstance(scaled_cal, dict) else []

    option_lookup = {}
    for item in options:
        if isinstance(item, dict) and item.get("label"):
            option_lookup[str(item.get("label"))] = item

    target_label = None
    if deployment_mode == "Balanced (Recommended)":
        target_label = "balanced_recall_90_to_95"
    elif deployment_mode == "High Recall (95%+)":
        target_label = "high_recall_95_plus"
    elif deployment_mode == "Minimum Workload (>=85% Recall)":
        target_label = "min_workload_above_target"

    if target_label and target_label in option_lookup:
        option = option_lookup[target_label]
        threshold = _safe_float(option.get("motif_confidence_threshold", base_threshold), base_threshold)
        return threshold, target_label

    return base_threshold, "sweet_spot"


def _pattern_label(pattern_id: str) -> str:
    return PATTERN_LABELS.get(pattern_id, pattern_id.replace("_", " ").title())


def _format_utc_display(value: str) -> str:
    if not value:
        return "N/A"
    try:
        parsed = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
        return parsed.strftime("%Y-%m-%d %H:%M:%S UTC")
    except ValueError:
        return value


@st.cache_data(show_spinner=False)
def load_json_file(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


@st.cache_data(show_spinner=False)
def load_csv_file(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_curve_source(parquet_path: str, sample_frac: float = 0.2, sample_trigger: int = 400000) -> tuple[pd.DataFrame, int]:
    if not os.path.exists(parquet_path):
        return pd.DataFrame({"true_label": [], "predicted_prob": []}), 0

    try:
        curve_df = pd.read_parquet(parquet_path, columns=["true_label", "predicted_prob"])
    except Exception:
        raw_df = pd.read_parquet(parquet_path)
        if {"true_label", "predicted_prob"}.issubset(raw_df.columns):
            curve_df = raw_df[["true_label", "predicted_prob"]].copy()
        elif {"Is Laundering", "Risk Score"}.issubset(raw_df.columns):
            curve_df = raw_df[["Is Laundering", "Risk Score"]].rename(
                columns={"Is Laundering": "true_label", "Risk Score": "predicted_prob"}
            )
        else:
            return pd.DataFrame({"true_label": [], "predicted_prob": []}), 0

    total_rows = len(curve_df)
    if total_rows > sample_trigger:
        curve_df = curve_df.sample(frac=sample_frac, random_state=42)

    curve_df["true_label"] = curve_df["true_label"].astype(np.int8)
    curve_df["predicted_prob"] = curve_df["predicted_prob"].astype(np.float32)
    curve_df = curve_df.reset_index(drop=True)
    return curve_df, total_rows


def compute_threshold_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    flagged = probs >= threshold
    positive = labels == 1
    negative = ~positive

    tp = int(np.sum(flagged & positive))
    fp = int(np.sum(flagged & negative))
    fn = int(np.sum((~flagged) & positive))
    tn = int(np.sum((~flagged) & negative))

    recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    flagged_rate = float(np.mean(flagged)) if len(labels) > 0 else 0.0
    fpr = (fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "recall": float(recall),
        "precision": float(precision),
        "f1": float(f1),
        "fpr": float(fpr),
        "flagged_rate": float(flagged_rate),
    }


@st.cache_data(show_spinner=False)
def build_operating_curve(parquet_path: str, sample_frac: float = 0.2, points: int = 120) -> tuple[pd.DataFrame, int, int]:
    curve_source, total_rows = load_curve_source(parquet_path, sample_frac=sample_frac)
    if curve_source.empty:
        return pd.DataFrame(), 0, total_rows

    labels = curve_source["true_label"].to_numpy(dtype=np.int8)
    probs = curve_source["predicted_prob"].to_numpy(dtype=np.float32)
    thresholds = np.unique(np.quantile(probs, np.linspace(0.01, 0.99, points)))

    rows = []
    for threshold in thresholds:
        rows.append(compute_threshold_metrics(labels, probs, float(threshold)))

    curve_df = pd.DataFrame(rows).sort_values("flagged_rate").reset_index(drop=True)
    return curve_df, len(curve_source), total_rows

# Cached loading of the 6.9M rows
base_dir = os.path.dirname(os.path.abspath(__file__))
parquet_path = os.path.join(base_dir, "data", "alert_table.parquet")
governance_path = os.path.join(base_dir, "data", "model_governance.json")
graph_upgrade_config_path = os.path.join(base_dir, "data", "graph_upgrade_config.json")
motif_summary_path = os.path.join(base_dir, "data", "motif_pattern_summary.json")
motif_result_path = os.path.join(base_dir, "data", "motif_matching_result.json")
evaluation_summary_path = os.path.join(base_dir, "data", "evaluation_summary.json")
threshold_optimization_path = os.path.join(base_dir, "data", "threshold_optimization_summary.json")
gnn_ready_summary_path = os.path.join(base_dir, "data", "gnn_ready_features_summary.json")
df = load_alert_data(parquet_path)
governance = load_governance_data(governance_path)

models = governance.get("models", {})
champion = governance.get("champion", {})
champion_name = champion.get("name", "Unknown")
if champion_name not in models and models:
    champion_name = next(iter(models.keys()))
champion_metrics = models.get(champion_name, {})
champion_threshold = _safe_float(champion.get("threshold", 0.50), 0.50)

challenger_name = next((name for name in models.keys() if name != champion_name), "N/A")
challenger_metrics = models.get(challenger_name, {})

if "engine" not in st.session_state:
    st.session_state.engine = AMLRuleEngine()
engine = st.session_state.engine

if "decision_threshold" not in st.session_state:
    st.session_state["decision_threshold"] = champion_threshold

# Attach the currently loaded reactive data safely
engine.df = df

st.title("🛡️ AML Decision Support Dashboard")

# Cache Control
col_title, col_btn = st.columns([4, 1])
with col_btn:
    if st.button("🔄 Clear Cache & Reload"):
        load_alert_data.clear()
        load_governance_data.clear()
        load_curve_source.clear()
        build_operating_curve.clear()
        load_json_file.clear()
        load_csv_file.clear()
        aml_chatbot.load_chatbot_data.clear()
        st.rerun()

# Sidebar Assistant
st.sidebar.header("Control Panel")
st.sidebar.caption("AML dashboard utilities and assistant access")

motif_result = load_json_file(motif_result_path)
motif_summary = load_json_file(motif_summary_path)
threshold_summary_sidebar = load_json_file(threshold_optimization_path)

if "deployment_mode" not in st.session_state:
    st.session_state["deployment_mode"] = "Balanced (Recommended)"

deployment_mode = st.sidebar.selectbox(
    "Deployment Mode",
    options=DEPLOYMENT_MODE_OPTIONS,
    index=DEPLOYMENT_MODE_OPTIONS.index(st.session_state.get("deployment_mode", "Balanced (Recommended)")),
)
st.session_state["deployment_mode"] = deployment_mode

mode_motif_threshold, mode_threshold_source = _select_motif_threshold_from_mode(threshold_summary_sidebar, deployment_mode)
st.sidebar.caption(
    f"Active Deployment: {deployment_mode} | Motif Threshold={mode_motif_threshold:.4f} ({mode_threshold_source})"
)

last_execution = motif_result.get("executed_at_utc") or motif_summary.get("executed_at_utc", "")
engine_name = motif_result.get("engine") or motif_summary.get("engine", "unknown")
engine_status = motif_result.get("engine_status") or motif_summary.get("engine_status", "unknown")

if st.sidebar.button("🔄 Re-run Motif Matching", use_container_width=True):
    with st.spinner("Running deterministic motif matching pipeline..."):
        config_payload = load_json_file(graph_upgrade_config_path)
        motif_cfg = config_payload.get("motif", {})
        motif_threshold = float(motif_cfg.get("matching_risk_threshold", 0.30))
        motif_max_edges = int(motif_cfg.get("evaluation_max_edges", 80000))
        rerun_result = run_motif_scoring(base_dir=Path(base_dir), risk_threshold=motif_threshold, max_edges=motif_max_edges)

        threshold_result = run_threshold_optimization(base_dir=Path(base_dir), config_path=Path(graph_upgrade_config_path))
        selected_threshold = float(threshold_result.get("selected_threshold", 0.5))
        deployment_mode = st.session_state.get("deployment_mode", "Balanced (Recommended)")
        selected_motif_threshold, selected_mode_source = _select_motif_threshold_from_mode(
            threshold_result,
            deployment_mode,
        )

        gnn_cfg = config_payload.get("gnn_foundation", {})
        gnn_result = build_gnn_ready_features(
            base_dir=Path(base_dir),
            risk_threshold=selected_threshold,
            embedding_dim=int(gnn_cfg.get("embedding_dim", 16)),
            walk_length=int(gnn_cfg.get("walk_length", 8)),
            walks_per_node=int(gnn_cfg.get("walks_per_node", 4)),
            max_edges=int(gnn_cfg.get("max_edges_for_feature_build", 200000)),
        )

        evaluation_result = run_pattern_evaluation(
            base_dir=Path(base_dir),
            xgb_threshold_override=selected_threshold,
            motif_threshold_override=selected_motif_threshold,
        )
        with open(motif_result_path, "w", encoding="utf-8") as f:
            json.dump(rerun_result, f, indent=2)

        load_alert_data.clear()
        load_governance_data.clear()
        load_curve_source.clear()
        build_operating_curve.clear()
        load_json_file.clear()
        load_csv_file.clear()
        aml_chatbot.load_chatbot_data.clear()
        st.session_state["graph_last_pattern"] = ""

    st.sidebar.success(
        "Threshold optimization + motif matching + GNN-ready feature build + evaluation completed "
        f"({rerun_result.get('engine', 'unknown')}, {rerun_result.get('engine_status', 'unknown')}; "
        f"Mode={deployment_mode}; XGB Threshold={selected_threshold:.4f}; "
        f"Motif Score Threshold={selected_motif_threshold:.4f} ({selected_mode_source}); "
        f"Graph Recall={evaluation_result.get('overall_graph_enhanced_recall_pct', 0.0):.2f}%; "
        f"GNN rows={gnn_result.get('rows', 0):,})."
    )
    st.rerun()

st.sidebar.caption(f"Last Motif Run: {_format_utc_display(str(last_execution))}")
st.sidebar.caption(f"Motif Engine: {engine_name} ({engine_status})")

if "selected_pattern" not in st.session_state:
    st.session_state["selected_pattern"] = "all"

selected_pattern = st.sidebar.selectbox(
    "Pattern Filter",
    options=PATTERN_OPTIONS,
    index=PATTERN_OPTIONS.index(st.session_state.get("selected_pattern", "all")),
    format_func=_pattern_label,
)
st.session_state["selected_pattern"] = selected_pattern
if selected_pattern != "all":
    st.sidebar.caption(f"Pattern Color: {PATTERN_COLORS.get(selected_pattern, '#4B5563')}")

aml_chatbot.run_chatbot_ui(base_dir=base_dir, in_sidebar=True, selected_pattern=selected_pattern)

# 2-3. Main Tabs
tab_overview, tab_governance = st.tabs(["📊 Risk Overview", "⚖️ Model Governance"])

with tab_overview:
    st.subheader(f"Active Model: {champion_name}")
    st.caption(f"**Total Transactions Analyzed: {len(df):,} records**")
    st.caption(f"**Champion Threshold (from governance): {champion_threshold:.4f}**")

    cols = st.columns(4)
    kpi_rows = [
        ("Recall", _safe_float(champion_metrics.get("recall", engine.recall)), "≥ 85%"),
        ("FPR", _safe_float(champion_metrics.get("fpr", engine.fpr)), "≤ 20%"),
        ("Precision", _safe_float(champion_metrics.get("precision", engine.precision)), "Optimize"),
        ("F1", _safe_float(champion_metrics.get("f1", 0.0)), "Optimize"),
    ]

    for col, (name, val, target) in zip(cols, kpi_rows):
        if name == "Recall":
            color = engine.get_kpi_color("recall", val)
        elif name == "FPR":
            color = engine.get_kpi_color("fpr", val)
        else:
            color = "🟢" if val >= 0.01 else "🟡" if val >= 0.005 else "🔴"
        col.metric(label=f"{name} (Target: {target})", value=f"{color} {val:.2%}")

    st.divider()
    st.markdown("### Threshold Adjustment")
    col_slider, col_result = st.columns([1, 2])

    with col_slider:
        new_threshold = st.slider(
            "Adjust Decision Threshold",
            min_value=0.00,
            max_value=1.00,
            value=float(st.session_state.get("decision_threshold", champion_threshold)),
            step=0.01,
            key="decision_threshold",
        )

    engine.update_threshold(new_threshold)
    current_f1 = (
        (2 * engine.precision * engine.recall / (engine.precision + engine.recall))
        if (engine.precision + engine.recall) > 0
        else 0.0
    )

    with col_result:
        st.markdown(f"**Calculated Metrics at Threshold {new_threshold:.4f}:**")
        st.write(f"🔹 **Recall:** {engine.recall:.1%} ({engine.get_kpi_color('recall', engine.recall)})")
        st.write(f"🔹 **FPR:** {engine.fpr:.1%} ({engine.get_kpi_color('fpr', engine.fpr)})")
        st.write(f"🔹 **Precision:** {engine.precision:.2%}")
        st.write(f"🔹 **F1 Score:** {current_f1:.2%}")
        st.write(f"🔹 **Flagged Rate:** {engine.flagged_rate:.1%}")

    st.markdown("### Operating Curve (Recall vs Flagged Rate)")
    curve_df, sampled_rows, total_rows = build_operating_curve(parquet_path, sample_frac=0.2, points=120)

    if not curve_df.empty:
        curve_source_df, _ = load_curve_source(parquet_path, sample_frac=0.2)
        current_marker = compute_threshold_metrics(
            curve_source_df["true_label"].to_numpy(dtype=np.int8),
            curve_source_df["predicted_prob"].to_numpy(dtype=np.float32),
            float(new_threshold),
        )

        plot_df = curve_df[["threshold", "recall", "flagged_rate", "precision"]].copy()
        plot_df["series"] = "curve"
        marker_df = pd.DataFrame(
            [
                {
                    "threshold": float(current_marker["threshold"]),
                    "recall": float(current_marker["recall"]),
                    "flagged_rate": float(current_marker["flagged_rate"]),
                    "precision": float(current_marker["precision"]),
                    "series": "current",
                }
            ]
        )
        plot_df = pd.concat([plot_df, marker_df], ignore_index=True)

        st.vega_lite_chart(
            plot_df,
            {
                "layer": [
                    {
                        "transform": [{"filter": "datum.series == 'curve'"}],
                        "mark": {"type": "line", "strokeWidth": 3, "interpolate": "monotone", "color": "#1f77b4"},
                        "encoding": {
                            "x": {"field": "flagged_rate", "type": "quantitative", "title": "Flagged Rate"},
                            "y": {"field": "recall", "type": "quantitative", "title": "Recall"},
                            "tooltip": [
                                {"field": "threshold", "type": "quantitative", "title": "Threshold", "format": ".4f"},
                                {"field": "recall", "type": "quantitative", "title": "Recall", "format": ".2%"},
                                {"field": "flagged_rate", "type": "quantitative", "title": "Flagged Rate", "format": ".2%"},
                                {"field": "precision", "type": "quantitative", "title": "Precision", "format": ".2%"},
                            ],
                        },
                    },
                    {
                        "transform": [{"filter": "datum.series == 'current'"}],
                        "mark": {"type": "point", "filled": True, "size": 220, "color": "#d62728"},
                        "encoding": {
                            "x": {"field": "flagged_rate", "type": "quantitative"},
                            "y": {"field": "recall", "type": "quantitative"},
                            "tooltip": [
                                {"field": "threshold", "type": "quantitative", "title": "Current Threshold", "format": ".4f"},
                                {"field": "recall", "type": "quantitative", "title": "Recall", "format": ".2%"},
                                {"field": "flagged_rate", "type": "quantitative", "title": "Flagged Rate", "format": ".2%"},
                                {"field": "precision", "type": "quantitative", "title": "Precision", "format": ".2%"},
                            ],
                        },
                    },
                ]
            },
            use_container_width=True,
        )

        if total_rows > sampled_rows:
            st.caption(
                f"Operating curve uses sampled data for speed: {sampled_rows:,} / {total_rows:,} rows (20%)."
            )
    else:
        st.info("ยังไม่สามารถสร้าง Operating Curve ได้ กรุณาตรวจสอบไฟล์ alert_table.parquet")

    st.markdown("### Top 15 Feature Importances")
    top15 = governance.get("feature_importance_top15", [])
    if top15:
        fi_df = pd.DataFrame(top15).sort_values("importance", ascending=True)
        st.vega_lite_chart(
            fi_df,
            {
                "mark": {"type": "bar", "cornerRadiusEnd": 4, "color": "#2a9d8f"},
                "encoding": {
                    "x": {"field": "importance", "type": "quantitative", "title": "Importance"},
                    "y": {"field": "feature", "type": "nominal", "title": "Feature", "sort": "-x"},
                    "tooltip": [
                        {"field": "feature", "type": "nominal", "title": "Feature"},
                        {"field": "importance", "type": "quantitative", "title": "Importance", "format": ".4f"},
                    ],
                },
            },
            use_container_width=True,
        )
    else:
        st.info("ยังไม่พบ feature_importance_top15 ใน model_governance.json")

with tab_governance:
    st.subheader("Champion vs Challenger")
    if models:
        governance_rows = []
        if champion_metrics:
            governance_rows.append(
                {
                    "Role": "Champion",
                    "Model": champion_name,
                    "Threshold": round(_safe_float(champion_metrics.get("threshold", champion_threshold)), 4),
                    "Recall": f"{_safe_float(champion_metrics.get('recall', 0.0)):.2%}",
                    "FPR": f"{_safe_float(champion_metrics.get('fpr', 0.0)):.2%}",
                    "Precision": f"{_safe_float(champion_metrics.get('precision', 0.0)):.2%}",
                    "F1": f"{_safe_float(champion_metrics.get('f1', 0.0)):.2%}",
                }
            )

        if challenger_name != "N/A" and challenger_metrics:
            governance_rows.append(
                {
                    "Role": "Challenger",
                    "Model": challenger_name,
                    "Threshold": round(_safe_float(challenger_metrics.get("threshold", 0.0)), 4),
                    "Recall": f"{_safe_float(challenger_metrics.get('recall', 0.0)):.2%}",
                    "FPR": f"{_safe_float(challenger_metrics.get('fpr', 0.0)):.2%}",
                    "Precision": f"{_safe_float(challenger_metrics.get('precision', 0.0)):.2%}",
                    "F1": f"{_safe_float(challenger_metrics.get('f1', 0.0)):.2%}",
                }
            )

        if governance_rows:
            st.dataframe(pd.DataFrame(governance_rows), use_container_width=True, hide_index=True)

        arch = governance.get("architecture_notes", {})
        limitation_lines = []
        if arch.get("core"):
            limitation_lines.append(f"- Core: {arch.get('core')}")
        if arch.get("feature_approach"):
            limitation_lines.append(f"- Proxy Feature Approach: {arch.get('feature_approach')}")
        for item in arch.get("limitations", []):
            limitation_lines.append(f"- {item}")

        if limitation_lines:
            st.info(
                "**Architecture Limitations: Tabular Proxy vs Graph Motif**\n\n"
                + "\n".join(limitation_lines)
            )
    else:
        st.info("ยังไม่พบไฟล์ model_governance.json กรุณารัน phase7_tabular_train.py ก่อน")

    st.divider()
    st.subheader("Graph Intelligence Summary")

    motif_summary = load_json_file(motif_summary_path)
    pattern_counts = motif_summary.get("pattern_counts", [])
    count_lookup = {}
    for item in pattern_counts:
        pattern_id = str(item.get("pattern", "")).strip().lower()
        count_lookup[pattern_id] = int(item.get("count", 0))

    distribution_rows = []
    total_pattern_cases = 0
    for pattern in FATF_PATTERNS:
        count = int(count_lookup.get(pattern.pattern_id, 0))
        total_pattern_cases += count
        distribution_rows.append(
            {
                "Pattern": pattern.display_name,
                "Pattern ID": pattern.pattern_id,
                "Color": pattern.color_hex,
                "Cases": count,
            }
        )

    if distribution_rows:
        distribution_df = pd.DataFrame(distribution_rows)
        denominator = total_pattern_cases if total_pattern_cases > 0 else 1
        distribution_df["Share"] = distribution_df["Cases"] / denominator
        st.markdown("**Pattern Match Distribution**")
        st.dataframe(
            distribution_df[["Pattern", "Pattern ID", "Color", "Cases", "Share"]],
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            f"Engine: {motif_summary.get('engine', 'unknown')} ({motif_summary.get('engine_status', 'unknown')}) | "
            f"Last Run: {_format_utc_display(str(motif_summary.get('executed_at_utc', '')))}"
        )
    else:
        st.info("ยังไม่พบ motif pattern summary กรุณารัน deterministic motif matching ก่อน")

    pred_col = "predicted_prob" if "predicted_prob" in df.columns else "risk_score"
    active_threshold = float(st.session_state.get("decision_threshold", champion_threshold))
    if pred_col in df.columns:
        pred_series = pd.to_numeric(df[pred_col], errors="coerce").fillna(0.0)
    else:
        pred_series = pd.Series([0.0] * len(df), index=df.index, dtype="float64")
    model_flagged_mask = pred_series >= active_threshold

    if "detected_pattern" in df.columns:
        pattern_series = df["detected_pattern"].fillna("none").astype(str).str.strip().str.lower()
    else:
        pattern_series = pd.Series(["none"] * len(df), index=df.index, dtype="object")

    deterministic_mask = pattern_series.ne("none")
    overlap_mask = model_flagged_mask & deterministic_mask

    model_flagged_count = int(model_flagged_mask.sum())
    deterministic_count = int(deterministic_mask.sum())
    overlap_count = int(overlap_mask.sum())

    st.markdown("**Model Prediction vs Deterministic Match Gap Analysis**")
    gap_overview = pd.DataFrame(
        [
            {"Category": "Model Flagged", "Count": model_flagged_count},
            {"Category": "Deterministic Matched", "Count": deterministic_count},
            {"Category": "Overlap", "Count": overlap_count},
            {"Category": "Model Only", "Count": max(model_flagged_count - overlap_count, 0)},
            {"Category": "Motif Only", "Count": max(deterministic_count - overlap_count, 0)},
        ]
    )
    st.dataframe(gap_overview, use_container_width=True, hide_index=True)

    by_pattern_rows = []
    for pattern in FATF_PATTERNS:
        pattern_mask = pattern_series.eq(pattern.pattern_id)
        cases = int(pattern_mask.sum())
        flagged_in_pattern = int((pattern_mask & model_flagged_mask).sum())
        coverage = (flagged_in_pattern / cases) if cases > 0 else 0.0
        by_pattern_rows.append(
            {
                "Pattern": pattern.display_name,
                "Pattern ID": pattern.pattern_id,
                "Color": pattern.color_hex,
                "Deterministic Cases": cases,
                "Model Flagged": flagged_in_pattern,
                "Gap": max(cases - flagged_in_pattern, 0),
                "Model Coverage": coverage,
            }
        )

    st.dataframe(pd.DataFrame(by_pattern_rows), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Pattern-Wise Evaluation")
    evaluation_summary = load_json_file(evaluation_summary_path)
    threshold_summary = load_json_file(threshold_optimization_path)
    gnn_ready_summary = load_json_file(gnn_ready_summary_path)
    pattern_eval_rows = evaluation_summary.get("pattern_wise", [])

    if threshold_summary:
        active_mode = st.session_state.get("deployment_mode", "Balanced (Recommended)")
        selected_motif_threshold, selected_mode_source = _select_motif_threshold_from_mode(
            threshold_summary,
            active_mode,
        )
        st.caption(
            f"Optimized Threshold: {threshold_summary.get('selected_threshold', 0.0):.4f} | "
            f"Deployment Mode: {active_mode} | "
            f"Motif Score Threshold: {selected_motif_threshold:.4f} ({selected_mode_source}) | "
            f"Recall: {threshold_summary.get('metrics', {}).get('recall', 0.0) * 100.0:.2f}% | "
            f"Precision: {threshold_summary.get('metrics', {}).get('precision', 0.0) * 100.0:.2f}% | "
            f"FPR: {threshold_summary.get('metrics', {}).get('fpr', 0.0) * 100.0:.2f}%"
        )

        scaled_motif_cal = threshold_summary.get("scaled_motif_calibration", {})
        sweet_spot = scaled_motif_cal.get("sweet_spot", {})
        if sweet_spot:
            st.caption(
                f"Sweet Spot (Scaled Motif): GT Recall={sweet_spot.get('graph_recall_ground_truth', 0.0) * 100.0:.2f}% | "
                f"Workload={sweet_spot.get('flagged_rate', 0.0) * 100.0:.2f}% | "
                f"Precision={sweet_spot.get('precision', 0.0) * 100.0:.2f}% | "
                f"High-Confidence Alerts={int(sweet_spot.get('high_confidence_alerts', 0)):,} | "
                f"Broad-Pattern Alerts={int(sweet_spot.get('broad_pattern_alerts', 0)):,}"
            )

    if gnn_ready_summary:
        st.caption(
            f"GNN Ready Features: {gnn_ready_summary.get('rows', 0):,} rows | "
            f"Embedding: {gnn_ready_summary.get('embedding_method', 'deepwalk_proxy')} "
            f"(dim={gnn_ready_summary.get('embedding_dim', 0)})"
        )

    if pattern_eval_rows:
        eval_df = pd.DataFrame(pattern_eval_rows)
        rename_map = {
            "pattern": "Pattern",
            "pattern_id": "Pattern ID",
            "color": "Color",
            "ground_truth_total": "Ground Truth",
            "xgb_detected": "XGBoost Detected",
            "motif_detected": "Motif Detected",
            "motif_high_confidence_detected": "Motif High-Conf",
            "motif_broad_pattern_detected": "Motif Broad",
            "overlap_detected": "Overlap",
            "graph_enhanced_detected": "Graph Enhanced Detected",
            "xgb_recall_pct": "XGBoost Recall (%)",
            "graph_enhanced_recall_pct": "Graph Enhanced Recall (%)",
            "recall_uplift_pct_points": "Recall Uplift (pp)",
            "missed_graph_enhanced": "False Negatives",
            "target_status": "Target Status",
        }
        eval_df = eval_df.rename(columns=rename_map)
        display_columns = [
            "Pattern",
            "Pattern ID",
            "Color",
            "Ground Truth",
            "XGBoost Detected",
            "Motif Detected",
            "Motif High-Conf",
            "Motif Broad",
            "Overlap",
            "Graph Enhanced Detected",
            "XGBoost Recall (%)",
            "Graph Enhanced Recall (%)",
            "Recall Uplift (pp)",
            "False Negatives",
            "Target Status",
        ]

        # Backward compatibility for older evaluation summaries that do not include tiered motif columns.
        for col in display_columns:
            if col not in eval_df.columns:
                if col in ["Motif High-Conf", "Motif Broad"]:
                    eval_df[col] = 0
                else:
                    eval_df[col] = np.nan

        st.dataframe(
            eval_df[display_columns],
            use_container_width=True,
            hide_index=True,
        )

        overall_eval = evaluation_summary.get("overall", {})
        matching_eval = evaluation_summary.get("matching", {})
        road_eval = evaluation_summary.get("road_to_target", {})
        comparison_eval = evaluation_summary.get("comparison_vs_previous", {})
        st.caption(
            f"Ground Truth Rows: {matching_eval.get('ground_truth_rows', 0):,} | "
            f"Matched by Key: {matching_eval.get('matched_rows', 0):,} "
            f"({matching_eval.get('match_rate_pct', 0.0):.2f}%) | "
            f"Overall XGBoost Recall: {overall_eval.get('xgb_recall_pct', 0.0):.2f}% | "
            f"Overall Graph-Enhanced Recall: {overall_eval.get('graph_enhanced_recall_pct', 0.0):.2f}% | "
            f"Recall Uplift: {overall_eval.get('recall_uplift_pct_points', 0.0):.2f} pp"
        )

        st.markdown("**Road to 85%**")
        progress_pct = float(road_eval.get("progress_to_target_pct", 0.0))
        progress_ratio = max(0.0, min(progress_pct / 100.0, 1.0))
        st.progress(progress_ratio)
        st.caption(
            f"Target: {road_eval.get('target_recall_pct', 85.0):.2f}% | "
            f"Current: {road_eval.get('current_graph_enhanced_recall_pct', 0.0):.2f}% | "
            f"Remaining Gap: {road_eval.get('remaining_gap_pct_points', 0.0):.2f} pp"
        )

        if comparison_eval.get("has_previous", False):
            st.markdown("**New vs Old (Previous Run Comparison)**")
            st.caption(
                f"Previous Graph Recall: {comparison_eval.get('previous_graph_enhanced_recall_pct', 0.0):.2f}% | "
                f"Current Delta: {comparison_eval.get('delta_graph_enhanced_recall_pp', 0.0):+.2f} pp"
            )

            pattern_deltas = comparison_eval.get("pattern_deltas", [])
            if pattern_deltas:
                delta_df = pd.DataFrame(pattern_deltas).rename(
                    columns={
                        "pattern": "Pattern",
                        "pattern_id": "Pattern ID",
                        "previous_graph_recall_pct": "Previous Recall (%)",
                        "current_graph_recall_pct": "Current Recall (%)",
                        "delta_pp": "Delta (pp)",
                    }
                )
                st.dataframe(
                    delta_df[["Pattern", "Pattern ID", "Previous Recall (%)", "Current Recall (%)", "Delta (pp)"]],
                    use_container_width=True,
                    hide_index=True,
                )

        fn_info = evaluation_summary.get("false_negatives", {})
        st.caption(
            f"False Negatives (XGBoost): {fn_info.get('xgb_false_negative_count', 0):,} | "
            f"False Negatives (Graph-Enhanced): {fn_info.get('graph_enhanced_false_negative_count', 0):,}"
        )

        st.divider()
        st.subheader("Blind Spot Analysis")
        blind_spot = evaluation_summary.get("blind_spot_analysis", {})

        blind_pattern_rows = blind_spot.get("pattern_false_negatives", [])
        if blind_pattern_rows:
            blind_pattern_df = pd.DataFrame(blind_pattern_rows).rename(
                columns={
                    "pattern_id": "Pattern ID",
                    "pattern_label": "Pattern",
                    "false_negative_count": "False Negatives",
                    "avg_step_or_depth_hint": "Avg Depth/Step",
                    "max_step_or_depth_hint": "Max Depth/Step",
                    "avg_block_step_count": "Avg Block Steps",
                }
            )
            st.markdown("**False Negatives by Pattern**")
            st.dataframe(
                blind_pattern_df[
                    ["Pattern", "Pattern ID", "False Negatives", "Avg Depth/Step", "Max Depth/Step", "Avg Block Steps"]
                ],
                use_container_width=True,
                hide_index=True,
            )

        depth_rows = blind_spot.get("depth_bucket_false_negatives", [])
        if depth_rows:
            depth_df = pd.DataFrame(depth_rows).rename(
                columns={
                    "depth_bucket": "Depth Bucket",
                    "false_negative_count": "False Negatives",
                }
            )
            st.markdown("**False Negatives by Depth/Step Bucket**")
            st.dataframe(depth_df, use_container_width=True, hide_index=True)

        graph_fn_path = fn_info.get("graph_enhanced_false_negative_path", "")
        if graph_fn_path:
            graph_fn_df = load_csv_file(graph_fn_path)
            if not graph_fn_df.empty:
                graph_fn_df = graph_fn_df.copy()
                if "pattern_id" in graph_fn_df.columns:
                    available_patterns = sorted(graph_fn_df["pattern_id"].dropna().astype(str).unique().tolist())
                else:
                    available_patterns = []

                if available_patterns:
                    fn_pattern_option = st.selectbox(
                        "Blind Spot Pattern Filter",
                        options=["all"] + available_patterns,
                        key="blind_spot_pattern_filter",
                    )
                else:
                    fn_pattern_option = "all"

                if fn_pattern_option != "all" and "pattern_id" in graph_fn_df.columns:
                    graph_fn_df = graph_fn_df[graph_fn_df["pattern_id"].astype(str) == fn_pattern_option].copy()

                show_cols = [
                    col
                    for col in [
                        "pattern_id",
                        "depth_note",
                        "step_or_depth_hint",
                        "block_step_count",
                        "timestamp_key",
                        "source_account",
                        "target_account",
                        "amount_key",
                        "transaction_id",
                        "detected_pattern",
                        "confidence_score",
                        "miss_reason",
                    ]
                    if col in graph_fn_df.columns
                ]
                st.markdown("**False-Negative Detail (Graph-Enhanced Misses)**")
                st.dataframe(graph_fn_df[show_cols].head(300), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Workload vs Recall Tradeoff (Scaled Motif)")
        tradeoff_curve = threshold_summary.get("scaled_motif_tradeoff_curve", []) if threshold_summary else []
        scaled_motif_cal = threshold_summary.get("scaled_motif_calibration", {}) if threshold_summary else {}
        sweet_spot = scaled_motif_cal.get("sweet_spot", {})
        executive_options = scaled_motif_cal.get("executive_options", [])

        if tradeoff_curve:
            tradeoff_df = pd.DataFrame(tradeoff_curve)
            tradeoff_df["series"] = "curve"

            marker_rows = []
            if sweet_spot:
                marker_rows.append(
                    {
                        "motif_confidence_threshold": sweet_spot.get("motif_confidence_threshold", 0.0),
                        "graph_recall_ground_truth": sweet_spot.get("graph_recall_ground_truth", 0.0),
                        "flagged_rate": sweet_spot.get("flagged_rate", 0.0),
                        "precision": sweet_spot.get("precision", 0.0),
                        "label": "sweet_spot",
                    }
                )

            for option in executive_options:
                marker_rows.append(
                    {
                        "motif_confidence_threshold": option.get("motif_confidence_threshold", 0.0),
                        "graph_recall_ground_truth": option.get("graph_recall_ground_truth", 0.0),
                        "flagged_rate": option.get("flagged_rate", 0.0),
                        "precision": option.get("precision", 0.0),
                        "label": option.get("label", "option"),
                    }
                )

            marker_df = pd.DataFrame(marker_rows).drop_duplicates(
                subset=["motif_confidence_threshold", "graph_recall_ground_truth", "flagged_rate", "label"]
            ) if marker_rows else pd.DataFrame(columns=["motif_confidence_threshold", "graph_recall_ground_truth", "flagged_rate", "precision", "label"])

            st.vega_lite_chart(
                {
                    "datasets": {
                        "curve": tradeoff_df.to_dict(orient="records"),
                        "markers": marker_df.to_dict(orient="records"),
                    },
                    "layer": [
                        {
                            "data": {"name": "curve"},
                            "mark": {"type": "line", "strokeWidth": 3, "color": "#0b7285", "interpolate": "monotone"},
                            "encoding": {
                                "x": {"field": "flagged_rate", "type": "quantitative", "title": "Workload (Flagged Rate)", "axis": {"format": ".0%"}},
                                "y": {"field": "graph_recall_ground_truth", "type": "quantitative", "title": "Ground-Truth Recall", "axis": {"format": ".0%"}},
                                "tooltip": [
                                    {"field": "motif_confidence_threshold", "type": "quantitative", "title": "Motif Threshold", "format": ".4f"},
                                    {"field": "graph_recall_ground_truth", "type": "quantitative", "title": "GT Recall", "format": ".2%"},
                                    {"field": "flagged_rate", "type": "quantitative", "title": "Workload", "format": ".2%"},
                                    {"field": "precision", "type": "quantitative", "title": "Precision", "format": ".2%"},
                                    {"field": "workload_reduction_pct", "type": "quantitative", "title": "Workload Reduction", "format": ".2f"},
                                ],
                            },
                        },
                        {
                            "data": {"name": "markers"},
                            "mark": {"type": "point", "filled": True, "size": 200, "color": "#c92a2a"},
                            "encoding": {
                                "x": {"field": "flagged_rate", "type": "quantitative"},
                                "y": {"field": "graph_recall_ground_truth", "type": "quantitative"},
                                "tooltip": [
                                    {"field": "label", "type": "nominal", "title": "Scenario"},
                                    {"field": "motif_confidence_threshold", "type": "quantitative", "title": "Motif Threshold", "format": ".4f"},
                                    {"field": "graph_recall_ground_truth", "type": "quantitative", "title": "GT Recall", "format": ".2%"},
                                    {"field": "flagged_rate", "type": "quantitative", "title": "Workload", "format": ".2%"},
                                    {"field": "precision", "type": "quantitative", "title": "Precision", "format": ".2%"},
                                ],
                            },
                        },
                    ],
                },
                use_container_width=True,
            )

            st.caption(
                "กราฟนี้ใช้สำหรับตัดสินใจเชิงผู้บริหาร: เลือกจุดที่ Recall อยู่ช่วง 90-95% เพื่อลด Workload ลงใกล้ 50% "
                "หรือเลือก Sweet Spot เพื่อรักษา Recall > 85% พร้อมเพิ่ม Precision"
            )

            if executive_options:
                option_df = pd.DataFrame(executive_options).rename(
                    columns={
                        "label": "Scenario",
                        "motif_confidence_threshold": "Motif Threshold",
                        "graph_recall_ground_truth": "GT Recall",
                        "precision": "Precision",
                        "fpr": "FPR",
                        "flagged_rate": "Workload",
                        "workload_reduction_pct": "Workload Reduction (%)",
                    }
                )
                st.dataframe(option_df, use_container_width=True, hide_index=True)
        else:
            st.info("ยังไม่พบข้อมูล scaled_motif_tradeoff_curve ใน threshold_optimization_summary.json")
    else:
        st.info("ยังไม่พบ evaluation_summary.json กรุณารัน prepare_graph_upgrade.py หรือกด Re-run Motif Matching")

st.divider()

# 4. Actionable Insights System
st.subheader("💡 Actionable Recommendations")
alerts = engine.evaluate_all_rules()

if not alerts:
    st.success("✅ ระบบทำงานได้ตามเกณฑ์มาตรฐาน FATF ทั้งหมด ไม่มี Action เร่งด่วน")
else:
    for alert in alerts:
        if alert.status == "RED":
            st.error(f"**[HIGH PRIORITY] {alert.rule_name}:** {alert.message}")
        elif alert.status == "YELLOW":
            st.warning(f"**[MEDIUM PRIORITY] {alert.rule_name}:** {alert.message}")

st.divider()
st.subheader("🕸️ FATF Typology: Bipartite Network Exploration")
selected_pattern_color = PATTERN_COLORS.get(selected_pattern, "#4B5563")
st.markdown(
    f"Pattern ที่เลือก: **{_pattern_label(selected_pattern)}** "
    f"<span style='display:inline-block;padding:2px 8px;border-radius:999px;background:{selected_pattern_color};color:#ffffff;font-size:12px;'>"
    f"{selected_pattern_color}</span>",
    unsafe_allow_html=True,
)
st.markdown("กราฟด้านล่างแสดงเครือข่ายความสัมพันธ์ของบัญชีที่ถูกแจ้งเตือน (เส้นสีแดงคือธุรกรรมฟอกเงิน)")

html_path = "dashboard_assets/bipartite_sample.html"

if "graph_last_pattern" not in st.session_state:
    st.session_state["graph_last_pattern"] = ""

should_refresh_graph = (
    st.session_state.get("graph_last_pattern") != selected_pattern
    or not os.path.exists(html_path)
)

if should_refresh_graph:
    with st.spinner("กำลังอัปเดตกราฟตาม Pattern ที่เลือก..."):
        graph_viz.build_graph(pattern_filter=selected_pattern)
    st.session_state["graph_last_pattern"] = selected_pattern

if os.path.exists(html_path):
    with open(html_path, "r", encoding="utf-8") as f:
        components.html(f.read(), height=650)
else:
    st.info("กำลังรอการประมวลผล Graph Visualization... กรุณารันสคริปต์ graph_viz.py ก่อน")

