from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd


def _load_transaction_lookup() -> pd.DataFrame | None:
    """Load LI-Small transaction table for phase7 transaction_id reconstruction."""
    base_dir = Path(__file__).resolve().parents[2]
    root_dir = base_dir.parent
    trans_path = root_dir / "IBM Transactions for Anti Money Laundering (AML)" / "LI-Small_Trans.csv"
    if not trans_path.exists():
        return None

    trans = pd.read_csv(trans_path, usecols=["Timestamp", "Account", "Account.1", "Amount Paid"])
    trans["Timestamp"] = pd.to_datetime(trans["Timestamp"], errors="coerce")
    trans = trans.dropna(subset=["Timestamp"]).sort_values("Timestamp").reset_index(drop=True)
    trans["transaction_id"] = np.arange(len(trans), dtype=np.int64)
    trans = trans.rename(columns={"Account": "src", "Account.1": "dst", "Amount Paid": "amount"})
    trans["amount"] = pd.to_numeric(trans["amount"], errors="coerce").fillna(0.0)
    trans["src"] = trans["src"].astype(str)
    trans["dst"] = trans["dst"].astype(str)
    return trans[["transaction_id", "src", "dst", "amount"]]


def _normalize_edge_schema(edges_df: pd.DataFrame) -> pd.DataFrame:
    out = edges_df.copy()

    # Phase7 schema support: recover src/dst from transaction_id.
    if "transaction_id" in out.columns and "src" not in out.columns and "From Account" not in out.columns:
        lookup = _load_transaction_lookup()
        if lookup is None:
            raise ValueError(
                "Found transaction_id schema but LI-Small_Trans.csv is missing; cannot reconstruct src/dst edges."
            )
        if "predicted_prob" in out.columns and "risk_score" not in out.columns:
            out = out.rename(columns={"predicted_prob": "risk_score"})
        if "true_label" in out.columns:
            out = out.rename(columns={"true_label": "label"})
        out = out.merge(lookup, on="transaction_id", how="left")

    rename_map = {}
    if "From Account" in out.columns:
        rename_map["From Account"] = "src"
    if "To Account" in out.columns:
        rename_map["To Account"] = "dst"
    if "Amount Paid" in out.columns:
        rename_map["Amount Paid"] = "amount"

    out = out.rename(columns=rename_map).copy()
    required = {"src", "dst"}
    if not required.issubset(out.columns):
        raise ValueError(
            f"Expected edge columns src/dst (or From Account/To Account). Found: {list(edges_df.columns)}"
        )

    out["src"] = out["src"].astype(str)
    out["dst"] = out["dst"].astype(str)
    if "amount" not in out.columns:
        out["amount"] = 1.0
    out["amount"] = pd.to_numeric(out["amount"], errors="coerce").fillna(0.0)
    return out


def _degree_features(edges: pd.DataFrame) -> pd.DataFrame:
    out_degree = edges.groupby("src").size().rename("out_degree")
    in_degree = edges.groupby("dst").size().rename("in_degree")

    amount_out = edges.groupby("src")["amount"].sum().rename("amount_out_sum")
    amount_in = edges.groupby("dst")["amount"].sum().rename("amount_in_sum")

    deg = (
        pd.concat([out_degree, in_degree, amount_out, amount_in], axis=1)
        .fillna(0.0)
        .reset_index()
        .rename(columns={"index": "node_id"})
    )
    deg["total_degree"] = deg["out_degree"] + deg["in_degree"]
    return deg.rename(columns={deg.columns[0]: "node_id"})


def _networkx_available() -> bool:
    try:
        import networkx as _  # noqa: F401

        return True
    except Exception:
        return False


def _centrality_features(edges: pd.DataFrame) -> pd.DataFrame:
    if not _networkx_available():
        nodes = sorted(set(edges["src"]).union(set(edges["dst"])))
        return pd.DataFrame(
            {
                "node_id": nodes,
                "pagerank": np.zeros(len(nodes), dtype=np.float32),
                "betweenness": np.zeros(len(nodes), dtype=np.float32),
                "centrality_backend": ["missing_networkx"] * len(nodes),
            }
        )

    import networkx as nx

    graph = nx.DiGraph()
    for row in edges[["src", "dst", "amount"]].itertuples(index=False):
        graph.add_edge(row.src, row.dst, weight=float(row.amount))

    pagerank = nx.pagerank(graph, weight="weight")

    # Approximate betweenness for scalability on larger graphs.
    node_count = graph.number_of_nodes()
    k = min(200, node_count) if node_count > 0 else None
    betweenness = nx.betweenness_centrality(graph, k=k, weight="weight", normalized=True)

    nodes = sorted(graph.nodes())
    return pd.DataFrame(
        {
            "node_id": nodes,
            "pagerank": [float(pagerank.get(n, 0.0)) for n in nodes],
            "betweenness": [float(betweenness.get(n, 0.0)) for n in nodes],
            "centrality_backend": ["networkx"] * len(nodes),
        }
    )


def _stable_node2vec_proxy(node_id: str, dim: int) -> np.ndarray:
    digest = hashlib.sha256(node_id.encode("utf-8")).digest()
    values = []
    cursor = 0
    while len(values) < dim:
        if cursor >= len(digest):
            digest = hashlib.sha256(digest).digest()
            cursor = 0
        values.append((digest[cursor] / 255.0) * 2 - 1)
        cursor += 1
    return np.array(values, dtype=np.float32)


def _node2vec_proxy_features(nodes: pd.Series, dim: int = 32) -> pd.DataFrame:
    matrix = np.vstack([_stable_node2vec_proxy(str(node), dim=dim) for node in nodes])
    columns = [f"node2vec_{i:02d}" for i in range(dim)]
    df_vec = pd.DataFrame(matrix, columns=columns)
    df_vec.insert(0, "node_id", nodes.values)
    return df_vec


def build_structural_feature_table(edges_df: pd.DataFrame, node2vec_dim: int = 32) -> pd.DataFrame:
    """Build structural feature table for graph-based AML modeling.

    Output columns include:
    - degree and weighted amount features
    - PageRank and Betweenness (or zero fallback if networkx is absent)
    - deterministic node2vec proxy embeddings (contract placeholder)
    """
    edges = _normalize_edge_schema(edges_df)

    degree_df = _degree_features(edges)
    centrality_df = _centrality_features(edges)

    all_nodes = pd.Series(sorted(set(edges["src"]).union(set(edges["dst"]))), name="node_id")
    embedding_df = _node2vec_proxy_features(all_nodes, dim=node2vec_dim)

    out = degree_df.merge(centrality_df, on="node_id", how="outer").merge(embedding_df, on="node_id", how="left")
    return out.fillna(0.0)


def summarize_structural_features(feature_df: pd.DataFrame) -> Dict[str, Tuple[float, float]]:
    summary: Dict[str, Tuple[float, float]] = {}
    numeric_cols = feature_df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        summary[col] = (float(feature_df[col].min()), float(feature_df[col].max()))
    return summary
