import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from pyvis.network import Network

try:
    from graph_upgrade.pattern_catalog import FATF_PATTERNS
except ImportError:  # pragma: no cover - package-mode fallback
    from ml.graph_upgrade.pattern_catalog import FATF_PATTERNS


RISK_THRESHOLD = 0.5
EDGE_LIMIT = 500
PATTERN_IDS = [p.pattern_id for p in FATF_PATTERNS]
PATTERN_FILTER_OPTIONS = ["all"] + PATTERN_IDS
PATTERN_DISPLAY = {p.pattern_id: p.display_name for p in FATF_PATTERNS}
PATTERN_COLORS = {p.pattern_id: p.color_hex for p in FATF_PATTERNS}


def _normalize_alert_schema(df_alert: pd.DataFrame, base_dir: Path) -> pd.DataFrame:
    """Normalize alert table to graph_viz required columns."""
    required_old = {"From Account", "To Account", "Risk Score", "Is Laundering"}
    if required_old.issubset(df_alert.columns):
        out = df_alert.copy()
        out["From Account"] = out["From Account"].astype(str)
        out["To Account"] = out["To Account"].astype(str)
        out["Risk Score"] = pd.to_numeric(out["Risk Score"], errors="coerce").fillna(0.0)
        out["Is Laundering"] = pd.to_numeric(out["Is Laundering"], errors="coerce").fillna(0).astype(int)

        if "Amount Paid" in out.columns:
            out["Amount Paid"] = pd.to_numeric(out["Amount Paid"], errors="coerce").fillna(0.0)
        elif "amount_paid" in out.columns:
            out["Amount Paid"] = pd.to_numeric(out["amount_paid"], errors="coerce").fillna(0.0)
        else:
            out["Amount Paid"] = 0.0

        if "transaction_id" not in out.columns:
            out["transaction_id"] = np.arange(len(out), dtype=np.int64)
        out["transaction_id"] = pd.to_numeric(out["transaction_id"], errors="coerce").fillna(-1).astype(np.int64)

        if "detected_pattern" not in out.columns:
            out["detected_pattern"] = "none"
        out["detected_pattern"] = out["detected_pattern"].fillna("none").astype(str).str.strip().str.lower()

        if "confidence_score" not in out.columns:
            out["confidence_score"] = 0.0
        out["confidence_score"] = pd.to_numeric(out["confidence_score"], errors="coerce").fillna(0.0)

        return out[
            [
                "transaction_id",
                "From Account",
                "To Account",
                "Risk Score",
                "Is Laundering",
                "Amount Paid",
                "detected_pattern",
                "confidence_score",
            ]
        ]

    required_new = {"transaction_id", "true_label"}
    if not required_new.issubset(df_alert.columns):
        raise ValueError(
            "Unsupported alert_table schema. Expected either old graph columns or phase7 transaction_id/true_label columns."
        )

    if "risk_score" in df_alert.columns:
        score_col = "risk_score"
    elif "predicted_prob" in df_alert.columns:
        score_col = "predicted_prob"
    else:
        score_col = None

    root_dir = base_dir.parent
    trans_csv = root_dir / "IBM Transactions for Anti Money Laundering (AML)" / "LI-Small_Trans.csv"

    print("Detected Phase 7 schema. Reconstructing account endpoints from LI-Small_Trans.csv...")
    trans = pd.read_csv(trans_csv, usecols=["Timestamp", "Account", "Account.1", "Amount Paid"])
    trans["Timestamp"] = pd.to_datetime(trans["Timestamp"], errors="coerce")
    trans = trans.dropna(subset=["Timestamp"]).sort_values("Timestamp").reset_index(drop=True)
    trans["transaction_id"] = np.arange(len(trans), dtype=np.int64)
    trans = trans.rename(columns={"Account": "From Account", "Account.1": "To Account"})
    trans["Amount Paid"] = pd.to_numeric(trans["Amount Paid"], errors="coerce").fillna(0.0)

    merge_cols = ["transaction_id", "true_label"] + ([score_col] if score_col else [])
    if "detected_pattern" in df_alert.columns:
        merge_cols.append("detected_pattern")
    if "confidence_score" in df_alert.columns:
        merge_cols.append("confidence_score")

    merged = df_alert[merge_cols].merge(
        trans[["transaction_id", "From Account", "To Account", "Amount Paid"]],
        on="transaction_id",
        how="left",
    )

    merged["From Account"] = merged["From Account"].fillna("UNKNOWN").astype(str)
    merged["To Account"] = merged["To Account"].fillna("UNKNOWN").astype(str)
    merged["Is Laundering"] = pd.to_numeric(merged["true_label"], errors="coerce").fillna(0).astype(int)
    if score_col:
        merged["Risk Score"] = pd.to_numeric(merged[score_col], errors="coerce").fillna(0.0)
    else:
        merged["Risk Score"] = 0.0
    merged["Amount Paid"] = pd.to_numeric(merged["Amount Paid"], errors="coerce").fillna(0.0)

    if "detected_pattern" not in merged.columns:
        merged["detected_pattern"] = "none"
    merged["detected_pattern"] = merged["detected_pattern"].fillna("none").astype(str).str.strip().str.lower()

    if "confidence_score" not in merged.columns:
        merged["confidence_score"] = 0.0
    merged["confidence_score"] = pd.to_numeric(merged["confidence_score"], errors="coerce").fillna(0.0)

    return merged[
        [
            "transaction_id",
            "From Account",
            "To Account",
            "Risk Score",
            "Is Laundering",
            "Amount Paid",
            "detected_pattern",
            "confidence_score",
        ]
    ]


def _build_global_high_risk_network(
    df: pd.DataFrame,
    risk_threshold: float = RISK_THRESHOLD,
    edge_limit: int = EDGE_LIMIT,
) -> pd.DataFrame:
    candidate_edges = df[(df["Risk Score"] >= risk_threshold) | (df["Is Laundering"] == 1)].copy()

    if candidate_edges.empty:
        candidate_edges = df.sort_values("Risk Score", ascending=False).head(edge_limit).copy()

    if len(candidate_edges) <= edge_limit:
        return candidate_edges.sort_values(["Is Laundering", "Risk Score"], ascending=[False, False]).reset_index(
            drop=True
        )

    laundering_edges = candidate_edges[candidate_edges["Is Laundering"] == 1].sort_values(
        "Risk Score", ascending=False
    )
    normal_edges = candidate_edges[candidate_edges["Is Laundering"] == 0].sort_values("Risk Score", ascending=False)

    if laundering_edges.empty or normal_edges.empty:
        return candidate_edges.sort_values(["Is Laundering", "Risk Score"], ascending=[False, False]).head(edge_limit)

    laundering_quota = min(len(laundering_edges), int(edge_limit * 0.6))
    normal_quota = min(len(normal_edges), edge_limit - laundering_quota)

    selected_edges = pd.concat(
        [laundering_edges.head(laundering_quota), normal_edges.head(normal_quota)],
        ignore_index=True,
    )

    used_slots = len(selected_edges)
    if used_slots < edge_limit:
        remaining_slots = edge_limit - used_slots
        remaining_pool = pd.concat(
            [laundering_edges.iloc[laundering_quota:], normal_edges.iloc[normal_quota:]],
            ignore_index=True,
        ).sort_values(["Is Laundering", "Risk Score"], ascending=[False, False])
        selected_edges = pd.concat([selected_edges, remaining_pool.head(remaining_slots)], ignore_index=True)

    return selected_edges.sort_values(["Is Laundering", "Risk Score"], ascending=[False, False]).reset_index(
        drop=True
    )


def _build_pattern_options_html(pattern_options: List[str]) -> str:
    options = ['<option value="all">All</option>']
    for pattern_id in pattern_options:
        label = PATTERN_DISPLAY.get(pattern_id, pattern_id.replace("_", " ").title())
        color = PATTERN_COLORS.get(pattern_id, "#4B5563")
        label = f"{label} ({color})"
        options.append(f'<option value="{pattern_id}">{label}</option>')
    return "\n".join(options)


def _inject_filter_ui(html_path: Path, pattern_options: List[str], selected_pattern: str = "all") -> None:
    html = html_path.read_text(encoding="utf-8")

    options_html = _build_pattern_options_html(pattern_options)

    panel_html = f"""
            <div id="aml-filter-panel" style="padding: 12px 12px 0 12px; border-bottom: 1px solid #e5e7eb; background: #f8fafc;">
                <div style="display: flex; flex-wrap: wrap; gap: 12px; align-items: center;">
                    <label style="font-size: 13px; color: #111827; display: inline-flex; gap: 6px; align-items: center;">
                        <input type="checkbox" id="filter-laundering-only" />
                        Show Laundering Edges Only
                    </label>
                    <label style="font-size: 13px; color: #111827; display: inline-flex; gap: 6px; align-items: center;">
                        Pattern
                        <select id="filter-pattern" style="font-size: 13px; padding: 2px 6px;">
                            {options_html}
                        </select>
                    </label>
                    <label style="font-size: 13px; color: #111827; display: inline-flex; gap: 6px; align-items: center;">
                        Min Risk Score
                        <input type="range" id="filter-risk" min="0" max="1" step="0.01" value="0" />
                        <span id="filter-risk-value">0.00</span>
                    </label>
                    <label style="font-size: 13px; color: #111827; display: inline-flex; gap: 6px; align-items: center;">
                        <input type="checkbox" id="filter-physics" checked />
                        Physics Enabled
                    </label>
                    <span id="filter-visible-count" style="font-size: 13px; color: #1f2937;"></span>
                </div>
                <p style="margin: 8px 0 0 0; font-size: 12px; color: #4b5563;">
                    Advanced controls are also available in the built-in Configure panel (nodes, edges, physics).
                </p>
            </div>
    """

    filter_script = f"""
              function initializeAmlFilterPanel() {{
                  var defaultPattern = "{selected_pattern}";
                  var launderingToggle = document.getElementById("filter-laundering-only");
                  var patternSelect = document.getElementById("filter-pattern");
                  var riskSlider = document.getElementById("filter-risk");
                  var riskValue = document.getElementById("filter-risk-value");
                  var physicsToggle = document.getElementById("filter-physics");
                  var visibleCount = document.getElementById("filter-visible-count");

                  if (!launderingToggle || !patternSelect || !riskSlider || !physicsToggle || !network || !edges || !nodes) {{
                      return;
                  }}

                  if (defaultPattern && patternSelect.querySelector('option[value="' + defaultPattern + '"]')) {{
                      patternSelect.value = defaultPattern;
                  }}

                  var originalEdges = edges.get();
                  var originalNodes = nodes.get();

                  function applyAmlFilters() {{
                      var launderingOnly = launderingToggle.checked;
                      var selectedPattern = patternSelect.value;
                      var minRisk = Number(riskSlider.value || 0);
                      var physicsEnabled = physicsToggle.checked;

                      riskValue.textContent = minRisk.toFixed(2);

                      var filteredEdges = originalEdges.filter(function(edge) {{
                          var isLaundering = Number(edge.is_laundering || 0) === 1;
                          var patternType = String(edge.pattern_type || "none").toLowerCase();
                          var riskScore = Number(edge.risk_score || 0);

                          var launderingMatch = !launderingOnly || isLaundering;
                          var patternMatch = selectedPattern === "all" || patternType === selectedPattern;
                          var riskMatch = riskScore >= minRisk;

                          return launderingMatch && patternMatch && riskMatch;
                      }});

                      var visibleEdgeIds = new Set(filteredEdges.map(function(edge) {{ return edge.id; }}));
                      var visibleNodeIds = new Set();
                      filteredEdges.forEach(function(edge) {{
                          visibleNodeIds.add(edge.from);
                          visibleNodeIds.add(edge.to);
                      }});

                      var edgeUpdates = originalEdges.map(function(edge) {{
                          return {{ id: edge.id, hidden: !visibleEdgeIds.has(edge.id) }};
                      }});
                      var nodeUpdates = originalNodes.map(function(node) {{
                          return {{ id: node.id, hidden: !visibleNodeIds.has(node.id) }};
                      }});

                      edges.update(edgeUpdates);
                      nodes.update(nodeUpdates);
                      network.setOptions({{ physics: {{ enabled: physicsEnabled }} }});

                      if (visibleCount) {{
                          visibleCount.textContent = filteredEdges.length.toString() + " edges visible";
                      }}
                  }}

                  launderingToggle.addEventListener("change", applyAmlFilters);
                  patternSelect.addEventListener("change", applyAmlFilters);
                  riskSlider.addEventListener("input", applyAmlFilters);
                  physicsToggle.addEventListener("change", applyAmlFilters);

                  applyAmlFilters();
              }}
    """

    if "id=\"aml-filter-panel\"" not in html:
        network_div = '<div id="mynetwork" class="card-body"></div>'
        if network_div in html:
            html = html.replace(network_div, panel_html + "\n            " + network_div)

    if "function initializeAmlFilterPanel()" not in html and "drawGraph();" in html:
        html = html.replace(
            "              drawGraph();",
            filter_script + "\n              drawGraph();\n              initializeAmlFilterPanel();",
        )

    html_path.write_text(html, encoding="utf-8")


def build_graph(pattern_filter: str = "all", risk_threshold: float = RISK_THRESHOLD, edge_limit: int = EDGE_LIMIT) -> Path:
    base_dir = Path(__file__).resolve().parent.parent
    data_dir = base_dir / "data"
    edges_path = data_dir / "alert_table.parquet"
    assets_dir = base_dir / "dashboard_assets"
    assets_dir.mkdir(exist_ok=True, parents=True)

    selected_pattern = (pattern_filter or "all").strip().lower()
    if selected_pattern not in PATTERN_FILTER_OPTIONS:
        print(f"Unknown pattern_filter={selected_pattern}. Fallback to all.")
        selected_pattern = "all"

    print("Loading edges data from alert_table.parquet...")
    raw_alert = pd.read_parquet(edges_path)
    df = _normalize_alert_schema(raw_alert, base_dir)

    print("Selecting Global High-Risk Network...")
    sub_edges = _build_global_high_risk_network(df, risk_threshold=risk_threshold, edge_limit=edge_limit)

    if sub_edges.empty:
        print("No high-risk or laundering edges found. Exiting.")
        return assets_dir / "bipartite_sample.html"

    print(f"Global High-Risk candidates selected: {len(sub_edges)} edges (limit={edge_limit})")

    sub_edges = sub_edges.copy()
    sub_edges["From Account"] = sub_edges["From Account"].fillna("UNKNOWN").astype(str)
    sub_edges["To Account"] = sub_edges["To Account"].fillna("UNKNOWN").astype(str)
    sub_edges["Amount Paid"] = pd.to_numeric(sub_edges["Amount Paid"], errors="coerce").fillna(0.0)
    sub_edges["Risk Score"] = pd.to_numeric(sub_edges["Risk Score"], errors="coerce").fillna(0.0)
    sub_edges["Is Laundering"] = pd.to_numeric(sub_edges["Is Laundering"], errors="coerce").fillna(0).astype(int)
    sub_edges["confidence_score"] = pd.to_numeric(sub_edges["confidence_score"], errors="coerce").fillna(0.0)

    directed_pairs = set(zip(sub_edges["From Account"], sub_edges["To Account"]))

    def classify_pattern(row: pd.Series) -> str:
        src = row["From Account"]
        dst = row["To Account"]
        if (dst, src) in directed_pairs:
            return "cycle"
        if int(row["Is Laundering"]) == 1:
            return "bipartite"
        return "random"

    sub_edges["Pattern Type"] = sub_edges["detected_pattern"].fillna("none").astype(str).str.strip().str.lower()
    fallback_mask = sub_edges["Pattern Type"].isin(["", "none", "nan"])
    if fallback_mask.any():
        sub_edges.loc[fallback_mask, "Pattern Type"] = sub_edges.loc[fallback_mask].apply(classify_pattern, axis=1)

    if selected_pattern != "all":
        sub_edges = sub_edges[sub_edges["Pattern Type"] == selected_pattern].copy()
        print(f"Applied pattern filter: {selected_pattern}. Remaining edges: {len(sub_edges)}")

    net = Network(height="600px", width="100%", directed=True, notebook=False)
    net.toggle_physics(True)
    net.set_options(
        """
        var options = {
            "configure": {
                "enabled": true,
                "filter": ["nodes", "edges", "physics"],
                "showButton": true
            },
            "edges": {
                "color": {
                    "inherit": false
                },
                "smooth": {
                    "enabled": true,
                    "type": "dynamic"
                }
            },
            "interaction": {
                "dragNodes": true,
                "hideEdgesOnDrag": false,
                "hideNodesOnDrag": false
            },
            "physics": {
                "enabled": true,
                "stabilization": {
                    "enabled": true,
                    "fit": true,
                    "iterations": 1000,
                    "onlyDynamicEdges": false,
                    "updateInterval": 50
                }
            }
        }
        """
    )

    if not sub_edges.empty:
        anomalies = sub_edges[sub_edges["Is Laundering"] == 1].sort_values("Risk Score", ascending=False)
        seed_tx = anomalies.iloc[0] if len(anomalies) > 0 else sub_edges.sort_values("Risk Score", ascending=False).iloc[0]
        seed_src_str = str(seed_tx["From Account"])
        seed_dst_str = str(seed_tx["To Account"])
        print(f"Seed accounts retained for visual consistency: {seed_src_str}, {seed_dst_str}")

        sent_stats = sub_edges.groupby("From Account")["Amount Paid"].agg(total_sent="sum", sent_txn="count")
        recv_stats = sub_edges.groupby("To Account")["Amount Paid"].agg(total_received="sum", recv_txn="count")
        node_stats = sent_stats.join(recv_stats, how="outer").fillna(0.0)
        node_stats["total_txn"] = node_stats["sent_txn"] + node_stats["recv_txn"]

        laundering_edges = sub_edges[sub_edges["Is Laundering"] == 1]
        laundering_out = laundering_edges.groupby("From Account").size().rename("laundering_out")
        laundering_in = laundering_edges.groupby("To Account").size().rename("laundering_in")
        node_stats = node_stats.join(laundering_out, how="left").join(laundering_in, how="left").fillna(0.0)
        node_stats["laundering_related_txn"] = node_stats["laundering_out"] + node_stats["laundering_in"]

        unique_nodes = set(sub_edges["From Account"]).union(set(sub_edges["To Account"]))
        for node_id in unique_nodes:
            stat = node_stats.loc[node_id] if node_id in node_stats.index else None
            total_sent = float(stat["total_sent"]) if stat is not None else 0.0
            total_received = float(stat["total_received"]) if stat is not None else 0.0
            total_txn = int(stat["total_txn"]) if stat is not None else 0
            laundering_related = int(stat["laundering_related_txn"]) if stat is not None else 0

            node_title = (
                f"Account: {node_id}\n"
                f"Total Sent: {total_sent:,.2f}\n"
                f"Total Received: {total_received:,.2f}\n"
                f"Total Transactions: {total_txn:,}\n"
                f"Laundering-linked Txn: {laundering_related:,}"
            )

            if node_id in [seed_src_str, seed_dst_str]:
                net.add_node(node_id, label=node_id, color="orange", title=f"Role: Key Suspect\n{node_title}")
            else:
                net.add_node(node_id, label=node_id, color="lightblue", title=node_title)

        for edge_idx, (_, row) in enumerate(sub_edges.iterrows()):
            src = row["From Account"]
            dst = row["To Account"]
            is_laundering = int(row["Is Laundering"])
            amount_paid = float(row["Amount Paid"])
            risk_score = float(row["Risk Score"])
            pattern_type = str(row["Pattern Type"]).strip().lower()
            pattern_display = PATTERN_DISPLAY.get(pattern_type, pattern_type.replace("_", " ").title())
            pattern_color = PATTERN_COLORS.get(pattern_type, "#4B5563")
            confidence_score = float(row["confidence_score"])

            if is_laundering == 1:
                edge_color = "red"
                edge_width = 3
            else:
                edge_color = "#cccccc"
                edge_width = 1

            edge_status = "Laundering" if is_laundering == 1 else "Normal"
            edge_title = (
                f"Status: {edge_status}\n"
                f"Pattern: {pattern_display} ({pattern_color})\n"
                f"Confidence: {confidence_score:.2f}\n"
                f"Amount: {amount_paid:,.2f}\n"
                f"Risk Score: {risk_score:.4f}"
            )

            net.add_edge(
                src,
                dst,
                id=f"edge_{edge_idx}",
                color=edge_color,
                width=edge_width,
                label=f"{amount_paid:,.0f}",
                title=edge_title,
                font={"size": 10, "align": "top"},
                group=pattern_type,
                pattern_type=pattern_type,
                is_laundering=is_laundering,
                risk_score=risk_score,
                confidence_score=confidence_score,
            )

    print("Saving Pyvis HTML...")
    out_path = assets_dir / "bipartite_sample.html"
    net.save_graph(str(out_path))
    _inject_filter_ui(out_path, pattern_options=PATTERN_IDS, selected_pattern=selected_pattern)
    print(f"Graph saved to {out_path} successfully.")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate AML graph visualization with optional pattern filter")
    parser.add_argument("--pattern", default="all", help="Pattern id filter (or 'all')")
    parser.add_argument("--edge-limit", type=int, default=EDGE_LIMIT, help="Maximum edges to render")
    args = parser.parse_args()

    build_graph(pattern_filter=args.pattern, edge_limit=args.edge_limit)


if __name__ == "__main__":
    main()
