from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd


def _load_transaction_lookup(root_dir: Path) -> pd.DataFrame:
    trans_path = root_dir / "IBM Transactions for Anti Money Laundering (AML)" / "LI-Small_Trans.csv"
    if not trans_path.exists():
        raise FileNotFoundError(f"Missing transaction file: {trans_path}")

    trans = pd.read_csv(trans_path, usecols=["Timestamp", "Account", "Account.1", "Amount Paid"])
    trans["Timestamp"] = pd.to_datetime(trans["Timestamp"], errors="coerce")
    trans = trans.dropna(subset=["Timestamp"]).sort_values("Timestamp").reset_index(drop=True)
    trans["transaction_id"] = np.arange(len(trans), dtype=np.int64)
    trans = trans.rename(columns={"Account": "src", "Account.1": "dst", "Amount Paid": "amount_paid"})
    trans["src"] = trans["src"].astype(str)
    trans["dst"] = trans["dst"].astype(str)
    trans["amount_paid"] = pd.to_numeric(trans["amount_paid"], errors="coerce").fillna(0.0)
    trans["timestamp_key"] = trans["Timestamp"].dt.strftime("%Y/%m/%d %H:%M")
    return trans[["transaction_id", "src", "dst", "amount_paid", "timestamp_key"]]


def _hash_seed(text: str) -> int:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little", signed=False) % (2**32 - 1)


def _hash_index(text: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    idx = int.from_bytes(digest[:4], "little", signed=False) % dim
    sign = 1.0 if (digest[4] & 1) == 0 else -1.0
    return idx, sign


def _build_deepwalk_proxy(
    edges: pd.DataFrame,
    embedding_dim: int,
    walk_length: int,
    walks_per_node: int,
) -> Dict[str, np.ndarray]:
    adjacency: Dict[str, list[str]] = {}
    for src, dst in edges[["src", "dst"]].itertuples(index=False):
        adjacency.setdefault(str(src), []).append(str(dst))

    all_nodes = sorted(set(edges["src"]).union(set(edges["dst"])))
    for node in all_nodes:
        adjacency.setdefault(str(node), [])

    embeddings: Dict[str, np.ndarray] = {}
    for node in all_nodes:
        node_key = str(node)
        rng = np.random.default_rng(_hash_seed(node_key))
        vec = np.zeros(embedding_dim, dtype=np.float32)

        for _ in range(max(1, walks_per_node)):
            current = node_key
            for step in range(max(1, walk_length)):
                neighbors = adjacency.get(current, [])
                if neighbors:
                    current = neighbors[int(rng.integers(0, len(neighbors)))]
                idx, sign = _hash_index(f"{node_key}|{current}|{step}", embedding_dim)
                vec[idx] += sign

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm
        embeddings[node_key] = vec

    return embeddings


def build_gnn_ready_features(
    base_dir: Optional[Path] = None,
    risk_threshold: float = 0.5,
    embedding_dim: int = 16,
    walk_length: int = 8,
    walks_per_node: int = 4,
    max_edges: int = 200000,
) -> Dict:
    if base_dir is None:
        base_dir = Path(__file__).resolve().parents[2]

    data_dir = base_dir / "data"
    root_dir = base_dir.parent
    alert_path = data_dir / "alert_table.parquet"
    if not alert_path.exists():
        raise FileNotFoundError(f"Missing alert table: {alert_path}")

    alert_df = pd.read_parquet(alert_path)
    if "transaction_id" not in alert_df.columns:
        alert_df["transaction_id"] = np.arange(len(alert_df), dtype=np.int64)
    alert_df["transaction_id"] = pd.to_numeric(alert_df["transaction_id"], errors="coerce").fillna(-1).astype(np.int64)

    if "risk_score" in alert_df.columns:
        risk = pd.to_numeric(alert_df["risk_score"], errors="coerce").fillna(0.0)
    else:
        risk = pd.to_numeric(alert_df.get("predicted_prob", 0.0), errors="coerce").fillna(0.0)

    labels = pd.to_numeric(alert_df.get("true_label", 0), errors="coerce").fillna(0).astype(np.int8)
    selected_mask = (risk >= float(risk_threshold)) | (labels == 1)
    selected_alert = alert_df.loc[selected_mask, ["transaction_id"]].copy()
    if selected_alert.empty:
        selected_alert = alert_df[["transaction_id"]].copy()

    if len(selected_alert) > max_edges:
        ranked = alert_df.copy()
        ranked["risk_rank"] = risk
        ranked = ranked.sort_values("risk_rank", ascending=False)
        selected_alert = ranked.head(max_edges)[["transaction_id"]]

    trans = _load_transaction_lookup(root_dir)
    edges = selected_alert.merge(trans, on="transaction_id", how="inner")
    edges = edges.dropna(subset=["src", "dst"]).copy()
    edges["src"] = edges["src"].astype(str)
    edges["dst"] = edges["dst"].astype(str)

    if edges.empty:
        raise RuntimeError("No edges available after filtering for GNN readiness feature generation")

    embeddings = _build_deepwalk_proxy(
        edges=edges,
        embedding_dim=int(embedding_dim),
        walk_length=int(walk_length),
        walks_per_node=int(walks_per_node),
    )

    src_mat = np.vstack([embeddings[str(node)] for node in edges["src"]])
    dst_mat = np.vstack([embeddings[str(node)] for node in edges["dst"]])

    dot = np.sum(src_mat * dst_mat, axis=1)
    src_norm = np.linalg.norm(src_mat, axis=1)
    dst_norm = np.linalg.norm(dst_mat, axis=1)
    cosine = np.divide(dot, (src_norm * dst_norm + 1e-9))
    l2_dist = np.linalg.norm(src_mat - dst_mat, axis=1)

    ready_df = edges[["transaction_id", "src", "dst", "amount_paid", "timestamp_key"]].copy()
    ready_df = ready_df.rename(columns={"src": "source_account", "dst": "target_account"})

    for idx in range(src_mat.shape[1]):
        ready_df[f"src_dw_{idx:02d}"] = src_mat[:, idx]
        ready_df[f"dst_dw_{idx:02d}"] = dst_mat[:, idx]

    ready_df["dw_cosine_similarity"] = cosine.astype(np.float32)
    ready_df["dw_l2_distance"] = l2_dist.astype(np.float32)
    ready_df["dw_dot_product"] = dot.astype(np.float32)

    out_path = data_dir / "gnn_ready_features.parquet"
    summary_path = data_dir / "gnn_ready_features_summary.json"
    ready_df.to_parquet(out_path, index=False)

    summary_payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "embedding_method": "deepwalk_proxy",
        "embedding_dim": int(embedding_dim),
        "walk_length": int(walk_length),
        "walks_per_node": int(walks_per_node),
        "risk_threshold": float(risk_threshold),
        "max_edges": int(max_edges),
        "rows": int(len(ready_df)),
        "unique_nodes": int(len(set(edges["src"]).union(set(edges["dst"])))),
        "output": str(out_path),
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    return {
        "gnn_ready_features": str(out_path),
        "gnn_ready_features_summary": str(summary_path),
        "rows": int(len(ready_df)),
        "embedding_dim": int(embedding_dim),
    }


def main() -> None:
    result = build_gnn_ready_features()
    print("GNN ready feature build completed:")
    for key, value in result.items():
        print(f"- {key}: {value}")


if __name__ == "__main__":
    main()
