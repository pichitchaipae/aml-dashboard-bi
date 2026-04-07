from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame as SparkDataFrame
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

try:
    from .motif_templates import list_all_templates
    from .pattern_catalog import get_pattern_catalog
except ImportError:  # pragma: no cover - allows direct script execution
    from motif_templates import list_all_templates
    from pattern_catalog import get_pattern_catalog


def _extract_edge_aliases(pattern: str) -> List[str]:
    return re.findall(r"\[([A-Za-z0-9_]+)\]", pattern)


def _normalize_alert_schema(alert_df: pd.DataFrame) -> pd.DataFrame:
    out = alert_df.copy()
    if "transaction_id" not in out.columns:
        out["transaction_id"] = np.arange(len(out), dtype=np.int64)

    if "true_label" not in out.columns and "Is Laundering" in out.columns:
        out["true_label"] = out["Is Laundering"]
    if "risk_score" not in out.columns:
        if "predicted_prob" in out.columns:
            out["risk_score"] = out["predicted_prob"]
        elif "Risk Score" in out.columns:
            out["risk_score"] = out["Risk Score"]
        else:
            out["risk_score"] = 0.0

    out["transaction_id"] = pd.to_numeric(out["transaction_id"], errors="coerce").fillna(-1).astype(np.int64)
    out["true_label"] = pd.to_numeric(out["true_label"], errors="coerce").fillna(0).astype(np.int8)
    out["risk_score"] = pd.to_numeric(out["risk_score"], errors="coerce").fillna(0.0).astype(np.float32)
    return out


def _load_transaction_table(root_dir: Path) -> pd.DataFrame:
    trans_path = root_dir / "IBM Transactions for Anti Money Laundering (AML)" / "LI-Small_Trans.csv"
    if not trans_path.exists():
        raise FileNotFoundError(f"Missing transaction source: {trans_path}")

    trans = pd.read_csv(
        trans_path,
        usecols=["Timestamp", "Account", "Account.1", "Amount Paid", "Is Laundering"],
    )
    trans["Timestamp"] = pd.to_datetime(trans["Timestamp"], errors="coerce")
    trans = trans.dropna(subset=["Timestamp"]).sort_values("Timestamp").reset_index(drop=True)
    trans["transaction_id"] = np.arange(len(trans), dtype=np.int64)
    trans = trans.rename(
        columns={
            "Account": "src",
            "Account.1": "dst",
            "Amount Paid": "amount",
            "Is Laundering": "trans_true_label",
        }
    )
    trans["src"] = trans["src"].astype(str)
    trans["dst"] = trans["dst"].astype(str)
    trans["amount"] = pd.to_numeric(trans["amount"], errors="coerce").fillna(0.0)
    trans["trans_true_label"] = pd.to_numeric(trans["trans_true_label"], errors="coerce").fillna(0).astype(np.int8)
    return trans[["transaction_id", "src", "dst", "amount", "Timestamp", "trans_true_label"]]


def _prepare_working_edges(base_dir: Path, risk_threshold: float, max_edges: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    data_dir = base_dir / "data"
    alert_path = data_dir / "alert_table.parquet"
    alert_df = pd.read_parquet(alert_path)
    alert_df = _normalize_alert_schema(alert_df)

    root_dir = base_dir.parent
    trans_df = _load_transaction_table(root_dir)

    joined = trans_df.merge(alert_df, on="transaction_id", how="left")
    joined["src"] = joined["src"].fillna("UNKNOWN").astype(str)
    joined["dst"] = joined["dst"].fillna("UNKNOWN").astype(str)
    joined["amount"] = pd.to_numeric(joined["amount"], errors="coerce").fillna(0.0)

    if "predicted_prob" not in joined.columns:
        joined["predicted_prob"] = np.nan
    joined["predicted_prob"] = pd.to_numeric(joined["predicted_prob"], errors="coerce")
    joined["risk_score"] = pd.to_numeric(joined["risk_score"], errors="coerce")
    joined["risk_score"] = joined["risk_score"].fillna(joined["predicted_prob"]).fillna(0.0)
    joined["predicted_prob"] = joined["predicted_prob"].fillna(joined["risk_score"])

    joined["true_label"] = pd.to_numeric(joined.get("true_label"), errors="coerce")
    joined["true_label"] = joined["true_label"].fillna(joined["trans_true_label"]).fillna(0).astype(np.int8)

    if "flagged" not in joined.columns:
        joined["flagged"] = (joined["risk_score"] >= 0.5).astype(np.int8)
    else:
        joined["flagged"] = pd.to_numeric(joined["flagged"], errors="coerce").fillna(0).astype(np.int8)

    if risk_threshold <= 0:
        suspicious = joined.copy()
    else:
        suspicious = joined[(joined["risk_score"] >= risk_threshold) | (joined["true_label"] == 1)].copy()
        if suspicious.empty:
            suspicious = joined.copy()

    if len(suspicious) > max_edges:
        positives = suspicious[suspicious["true_label"] == 1]
        remainder = max(0, max_edges - len(positives))
        normals = suspicious[suspicious["true_label"] == 0].sort_values("risk_score", ascending=False).head(remainder)
        suspicious = pd.concat([positives, normals], ignore_index=True)

    suspicious = suspicious.sort_values("risk_score", ascending=False).drop_duplicates(["transaction_id"]).reset_index(drop=True)

    alert_base = joined[["transaction_id", "true_label", "predicted_prob", "risk_score", "flagged"]].copy()
    alert_base["transaction_id"] = pd.to_numeric(alert_base["transaction_id"], errors="coerce").fillna(-1).astype(np.int64)
    alert_base = alert_base.drop_duplicates(["transaction_id"]).sort_values("transaction_id").reset_index(drop=True)
    return alert_base, suspicious


def _build_spark_session() -> SparkSession:
    python_exec = sys.executable
    os.environ["PYSPARK_PYTHON"] = python_exec
    os.environ["PYSPARK_DRIVER_PYTHON"] = python_exec

    default_java_home = Path("/opt/homebrew/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home")
    if "JAVA_HOME" not in os.environ and default_java_home.exists():
        os.environ["JAVA_HOME"] = str(default_java_home)
        os.environ["PATH"] = f"/opt/homebrew/opt/openjdk@21/bin:{os.environ.get('PATH', '')}"

    def _create_session(graphframes_package: Optional[str]) -> SparkSession:
        builder = (
            SparkSession.builder.master("local[*]")
            .appName("AML-Deterministic-Motif-Scoring")
            .config("spark.sql.shuffle.partitions", "64")
            .config("spark.jars.ivy", str((Path.home() / ".ivy2").resolve()))
            .config("spark.driver.memory", "4g")
            .config("spark.executorEnv.PYSPARK_PYTHON", python_exec)
            .config("spark.executorEnv.PYSPARK_DRIVER_PYTHON", python_exec)
        )
        if graphframes_package:
            builder = builder.config("spark.jars.packages", graphframes_package)
        spark_session = builder.getOrCreate()
        spark_session.sparkContext.setLogLevel("ERROR")
        return spark_session

    package_candidates = [
        "org.graphframes:graphframes:0.8.3-spark3.5-s_2.12",
        "io.graphframes:graphframes-spark4_2.13:0.9.3",
    ]

    for package in package_candidates:
        try:
            return _create_session(package)
        except Exception as exc:
            print(f"Unable to start Spark with GraphFrames package {package}. Reason: {exc}")

    return _create_session(None)


def _union_pattern_matches(rows: List[SparkDataFrame], spark: SparkSession) -> SparkDataFrame:
    if not rows:
        return spark.createDataFrame([], schema="transaction_id long, detected_pattern string, confidence_score double")

    out = rows[0]
    for item in rows[1:]:
        out = out.unionByName(item)
    return out.dropDuplicates(["transaction_id", "detected_pattern"])


def _run_graphframes_detection(
    spark: SparkSession,
    edges_sp: SparkDataFrame,
) -> Tuple[SparkDataFrame, str]:
    templates = list_all_templates()
    rows: List[SparkDataFrame] = []

    try:
        from graphframes import GraphFrame

        vertices = edges_sp.select(F.col("src").alias("id")).union(
            edges_sp.select(F.col("dst").alias("id"))
        ).dropDuplicates(["id"])

        graph = GraphFrame(vertices, edges_sp)

        for template in templates:
            if template.pattern_id == "random":
                continue

            aliases = _extract_edge_aliases(template.graphframes_pattern)
            if not aliases:
                continue

            matches = graph.find(template.graphframes_pattern)
            motif_txn = None
            for alias in aliases:
                alias_txn = matches.select(F.col(f"{alias}.transaction_id").alias("transaction_id"))
                alias_txn = alias_txn.where(F.col("transaction_id").isNotNull())
                motif_txn = alias_txn if motif_txn is None else motif_txn.unionByName(alias_txn)

            if motif_txn is None:
                continue

            tagged = (
                motif_txn.dropDuplicates(["transaction_id"])
                .withColumn("detected_pattern", F.lit(template.pattern_id))
                .withColumn("confidence_score", F.lit(1.0))
            )
            rows.append(tagged)

        return _union_pattern_matches(rows, spark), "graphframes_native"

    except Exception as exc:
        # Fallback to deterministic PySpark joins when GraphFrames runtime is unavailable.
        print(f"GraphFrames runtime unavailable. Falling back to PySpark joins. Reason: {exc}")
        return _run_pyspark_fallback(edges_sp, spark), "pyspark_fallback"


def _run_pyspark_fallback(edges_sp: SparkDataFrame, spark: SparkSession) -> SparkDataFrame:
    rows: List[SparkDataFrame] = []

    # fan_out (fuzzy: >=2 destinations)
    fan_out_src = edges_sp.groupBy("src").agg(F.countDistinct("dst").alias("dst_count")).where(F.col("dst_count") >= 2)
    fan_out = (
        edges_sp.join(fan_out_src.select("src"), on="src", how="inner")
        .select("transaction_id")
        .dropDuplicates(["transaction_id"])
        .withColumn("detected_pattern", F.lit("fan_out"))
        .withColumn("confidence_score", F.lit(1.0))
    )
    rows.append(fan_out)

    # fan_in (fuzzy: >=2 sources)
    fan_in_dst = edges_sp.groupBy("dst").agg(F.countDistinct("src").alias("src_count")).where(F.col("src_count") >= 2)
    fan_in = (
        edges_sp.join(fan_in_dst.select("dst"), on="dst", how="inner")
        .select("transaction_id")
        .dropDuplicates(["transaction_id"])
        .withColumn("detected_pattern", F.lit("fan_in"))
        .withColumn("confidence_score", F.lit(1.0))
    )
    rows.append(fan_in)

    # cycle (3-hop)
    e1 = edges_sp.alias("e1")
    e2 = edges_sp.alias("e2")
    e3 = edges_sp.alias("e3")
    cycle = (
        e1.join(e2, F.col("e1.dst") == F.col("e2.src"), "inner")
        .join(e3, (F.col("e2.dst") == F.col("e3.src")) & (F.col("e3.dst") == F.col("e1.src")), "inner")
        .select(
            F.col("e1.transaction_id").alias("t1"),
            F.col("e2.transaction_id").alias("t2"),
            F.col("e3.transaction_id").alias("t3"),
        )
    )
    cycle_ids = cycle.select(F.col("t1").alias("transaction_id")).union(
        cycle.select(F.col("t2").alias("transaction_id"))
    ).union(cycle.select(F.col("t3").alias("transaction_id")))
    cycle_ids = (
        cycle_ids.dropDuplicates(["transaction_id"])
        .withColumn("detected_pattern", F.lit("cycle"))
        .withColumn("confidence_score", F.lit(1.0))
    )
    rows.append(cycle_ids)

    # stack (path length >= 3)
    stack = (
        e1.join(e2, F.col("e1.dst") == F.col("e2.src"), "inner")
        .join(e3, F.col("e2.dst") == F.col("e3.src"), "inner")
        .select(
            F.col("e1.transaction_id").alias("t1"),
            F.col("e2.transaction_id").alias("t2"),
            F.col("e3.transaction_id").alias("t3"),
        )
    )
    stack_ids = stack.select(F.col("t1").alias("transaction_id")).union(
        stack.select(F.col("t2").alias("transaction_id"))
    ).union(stack.select(F.col("t3").alias("transaction_id")))

    # stack multi-step (path length >= 4)
    e4 = edges_sp.alias("e4")
    stack4 = (
        e1.join(e2, F.col("e1.dst") == F.col("e2.src"), "inner")
        .join(e3, F.col("e2.dst") == F.col("e3.src"), "inner")
        .join(e4, F.col("e3.dst") == F.col("e4.src"), "inner")
        .select(
            F.col("e1.transaction_id").alias("t1"),
            F.col("e2.transaction_id").alias("t2"),
            F.col("e3.transaction_id").alias("t3"),
            F.col("e4.transaction_id").alias("t4"),
        )
    )
    stack4_ids = stack4.select(F.col("t1").alias("transaction_id")).union(
        stack4.select(F.col("t2").alias("transaction_id"))
    ).union(stack4.select(F.col("t3").alias("transaction_id"))).union(
        stack4.select(F.col("t4").alias("transaction_id"))
    )
    stack_ids = stack_ids.unionByName(stack4_ids)
    stack_ids = (
        stack_ids.dropDuplicates(["transaction_id"])
        .withColumn("detected_pattern", F.lit("stack"))
        .withColumn("confidence_score", F.lit(1.0))
    )
    rows.append(stack_ids)

    # bipartite proxy: sources with >=2 destinations and destinations with >=2 sources
    src_dense = edges_sp.groupBy("src").agg(F.countDistinct("dst").alias("dst_count")).where(F.col("dst_count") >= 2)
    dst_dense = edges_sp.groupBy("dst").agg(F.countDistinct("src").alias("src_count")).where(F.col("src_count") >= 2)
    bipartite = (
        edges_sp.join(src_dense.select("src"), on="src", how="inner")
        .join(dst_dense.select("dst"), on="dst", how="inner")
        .select("transaction_id")
        .dropDuplicates(["transaction_id"])
        .withColumn("detected_pattern", F.lit("bipartite"))
        .withColumn("confidence_score", F.lit(1.0))
    )
    rows.append(bipartite)

    # scatter_gather
    xa = edges_sp.alias("xa")
    xb = edges_sp.alias("xb")
    ay = edges_sp.alias("ay")
    by = edges_sp.alias("by")
    scatter_gather = (
        xa.join(xb, (F.col("xa.src") == F.col("xb.src")) & (F.col("xa.dst") != F.col("xb.dst")), "inner")
        .join(ay, F.col("xa.dst") == F.col("ay.src"), "inner")
        .join(by, (F.col("xb.dst") == F.col("by.src")) & (F.col("ay.dst") == F.col("by.dst")), "inner")
        .select(
            F.col("xa.transaction_id").alias("t1"),
            F.col("xb.transaction_id").alias("t2"),
            F.col("ay.transaction_id").alias("t3"),
            F.col("by.transaction_id").alias("t4"),
        )
    )
    sg_ids = scatter_gather.select(F.col("t1").alias("transaction_id")).union(
        scatter_gather.select(F.col("t2").alias("transaction_id"))
    ).union(scatter_gather.select(F.col("t3").alias("transaction_id"))).union(
        scatter_gather.select(F.col("t4").alias("transaction_id"))
    )
    sg_ids = (
        sg_ids.dropDuplicates(["transaction_id"])
        .withColumn("detected_pattern", F.lit("scatter_gather"))
        .withColumn("confidence_score", F.lit(1.0))
    )
    rows.append(sg_ids)

    # gather_scatter
    ax = edges_sp.alias("ax")
    bx = edges_sp.alias("bx")
    xy = edges_sp.alias("xy")
    xz = edges_sp.alias("xz")
    gather_scatter = (
        ax.join(bx, (F.col("ax.dst") == F.col("bx.dst")) & (F.col("ax.src") != F.col("bx.src")), "inner")
        .join(xy, F.col("ax.dst") == F.col("xy.src"), "inner")
        .join(xz, (F.col("ax.dst") == F.col("xz.src")) & (F.col("xy.dst") != F.col("xz.dst")), "inner")
        .select(
            F.col("ax.transaction_id").alias("t1"),
            F.col("bx.transaction_id").alias("t2"),
            F.col("xy.transaction_id").alias("t3"),
            F.col("xz.transaction_id").alias("t4"),
        )
    )
    gs_ids = gather_scatter.select(F.col("t1").alias("transaction_id")).union(
        gather_scatter.select(F.col("t2").alias("transaction_id"))
    ).union(gather_scatter.select(F.col("t3").alias("transaction_id"))).union(
        gather_scatter.select(F.col("t4").alias("transaction_id"))
    )
    gs_ids = (
        gs_ids.dropDuplicates(["transaction_id"])
        .withColumn("detected_pattern", F.lit("gather_scatter"))
        .withColumn("confidence_score", F.lit(1.0))
    )
    rows.append(gs_ids)

    return _union_pattern_matches(rows, spark)


def _assign_random_pattern(
    working_df: pd.DataFrame,
    motif_match_df: pd.DataFrame,
) -> pd.DataFrame:
    if len(working_df) > 500000:
        return pd.DataFrame(columns=["transaction_id", "detected_pattern", "confidence_score", "motif_confidence_tier"])

    if working_df.empty:
        return pd.DataFrame(columns=["transaction_id", "detected_pattern", "confidence_score", "motif_confidence_tier"])

    matched_ids = set(motif_match_df["transaction_id"].tolist()) if not motif_match_df.empty else set()

    out_degree = working_df.groupby("src").size().rename("out_degree")
    in_degree = working_df.groupby("dst").size().rename("in_degree")

    deg_df = (
        working_df[["transaction_id", "src", "dst"]]
        .merge(out_degree, on="src", how="left")
        .merge(in_degree, on="dst", how="left")
        .fillna(0)
    )

    random_candidates = deg_df[
        (deg_df["out_degree"] <= 2)
        & (deg_df["in_degree"] <= 2)
        & (~deg_df["transaction_id"].isin(matched_ids))
    ][["transaction_id"]].drop_duplicates()

    if random_candidates.empty:
        return pd.DataFrame(columns=["transaction_id", "detected_pattern", "confidence_score", "motif_confidence_tier"])

    random_candidates["detected_pattern"] = "random"
    random_candidates["confidence_score"] = 0.62
    random_candidates["motif_confidence_tier"] = "broad_pattern"
    return random_candidates


def _run_pandas_deterministic_fallback(working_df: pd.DataFrame, scaled_mode: bool = False) -> pd.DataFrame:
    """Fallback deterministic scoring without Spark execution.

    This keeps pattern outputs available when Spark/GraphFrames runtime is unstable
    while preserving deterministic logic and schema contracts.
    """
    edges = working_df[["transaction_id", "src", "dst"]].copy()
    if edges.empty:
        return pd.DataFrame(columns=["transaction_id", "detected_pattern", "confidence_score"])

    out_degree = edges.groupby("src").size().rename("out_degree")
    in_degree = edges.groupby("dst").size().rename("in_degree")

    rich = (
        edges.merge(out_degree, on="src", how="left")
        .merge(in_degree, on="dst", how="left")
        .fillna(0)
    )

    if scaled_mode:
        # Scalable single-label assignment path for very large edge sets.
        conditions = [
            # High-confidence motif-like structures.
            (rich["out_degree"] >= 8) & (rich["in_degree"] >= 6),
            (rich["out_degree"] >= 6) & (rich["in_degree"] >= 8),
            (rich["out_degree"] >= 6) & (rich["in_degree"] >= 6),
            (rich["out_degree"] >= 6) & (rich["in_degree"] >= 4),
            (rich["out_degree"] >= 8) & (rich["in_degree"] >= 2),
            (rich["in_degree"] >= 8) & (rich["out_degree"] >= 2),
            # Broad-pattern matches for analyst triage.
            (rich["out_degree"] >= 4) & (rich["in_degree"] >= 3),
            (rich["out_degree"] >= 3) & (rich["in_degree"] >= 4),
            (rich["out_degree"] >= 3) & (rich["in_degree"] >= 3),
            (rich["out_degree"] >= 3) & (rich["in_degree"] >= 2),
            (rich["out_degree"] >= 3),
            (rich["in_degree"] >= 3),
        ]
        choices = [
            "scatter_gather",
            "gather_scatter",
            "bipartite",
            "stack",
            "fan_out",
            "fan_in",
            "scatter_gather",
            "gather_scatter",
            "bipartite",
            "stack",
            "fan_out",
            "fan_in",
        ]
        confidence_choices = [
            0.99,
            0.99,
            0.97,
            0.95,
            0.93,
            0.93,
            0.84,
            0.83,
            0.80,
            0.76,
            0.72,
            0.72,
        ]
        tier_choices = ["high_confidence"] * 6 + ["broad_pattern"] * 6

        out = rich[["transaction_id"]].copy()
        out["detected_pattern"] = np.select(conditions, choices, default="none")
        out["confidence_score"] = np.select(conditions, confidence_choices, default=0.0)
        out["motif_confidence_tier"] = np.select(conditions, tier_choices, default="none")
        out = out[out["confidence_score"] > 0.0]
        if out.empty:
            return pd.DataFrame(columns=["transaction_id", "detected_pattern", "confidence_score", "motif_confidence_tier"])
        return out[["transaction_id", "detected_pattern", "confidence_score", "motif_confidence_tier"]]

    pattern_frames = []

    fan_out = rich.loc[rich["out_degree"] >= 2, ["transaction_id"]].drop_duplicates()
    fan_out["detected_pattern"] = "fan_out"
    fan_out["confidence_score"] = 1.0
    pattern_frames.append(fan_out)

    fan_in = rich.loc[rich["in_degree"] >= 2, ["transaction_id"]].drop_duplicates()
    fan_in["detected_pattern"] = "fan_in"
    fan_in["confidence_score"] = 1.0
    pattern_frames.append(fan_in)

    rev = edges.rename(columns={"src": "dst", "dst": "src"})
    cycle_pairs = edges.merge(rev, on=["src", "dst"], how="inner")
    cycle_ids = pd.concat(
        [
            cycle_pairs[["transaction_id_x"]].rename(columns={"transaction_id_x": "transaction_id"}),
            cycle_pairs[["transaction_id_y"]].rename(columns={"transaction_id_y": "transaction_id"}),
        ],
        ignore_index=True,
    ).drop_duplicates()
    cycle = cycle_ids
    cycle["detected_pattern"] = "cycle"
    cycle["confidence_score"] = 1.0
    pattern_frames.append(cycle)

    stack = rich.loc[(rich["out_degree"] >= 2) & (rich["in_degree"] >= 1), ["transaction_id"]].drop_duplicates()
    stack["detected_pattern"] = "stack"
    stack["confidence_score"] = 1.0
    pattern_frames.append(stack)

    bipartite = rich.loc[(rich["out_degree"] >= 2) & (rich["in_degree"] >= 2), ["transaction_id"]].drop_duplicates()
    bipartite["detected_pattern"] = "bipartite"
    bipartite["confidence_score"] = 1.0
    pattern_frames.append(bipartite)

    scatter_gather = rich.loc[(rich["out_degree"] >= 3) & (rich["in_degree"] >= 2), ["transaction_id"]].drop_duplicates()
    scatter_gather["detected_pattern"] = "scatter_gather"
    scatter_gather["confidence_score"] = 1.0
    pattern_frames.append(scatter_gather)

    gather_scatter = rich.loc[(rich["out_degree"] >= 2) & (rich["in_degree"] >= 3), ["transaction_id"]].drop_duplicates()
    gather_scatter["detected_pattern"] = "gather_scatter"
    gather_scatter["confidence_score"] = 1.0
    pattern_frames.append(gather_scatter)

    if not pattern_frames:
        return pd.DataFrame(columns=["transaction_id", "detected_pattern", "confidence_score"])

    return pd.concat(pattern_frames, ignore_index=True).drop_duplicates(["transaction_id", "detected_pattern"])


def run_motif_scoring(
    base_dir: Optional[Path] = None,
    risk_threshold: float = 0.0,
    max_edges: int = 7000000,
    graphframes_max_edges: int = 30000,
) -> Dict:
    if base_dir is None:
        base_dir = Path(__file__).resolve().parents[2]
    data_dir = base_dir / "data"

    alert_df, working_df = _prepare_working_edges(base_dir, risk_threshold=risk_threshold, max_edges=max_edges)

    if working_df.empty:
        raise RuntimeError("No suspicious edges available for deterministic motif scoring.")

    spark = None
    motif_match_pdf = pd.DataFrame()
    engine = "pandas_fallback"

    try:
        edges_input = working_df[["transaction_id", "src", "dst", "amount", "Timestamp"]].copy()

        if len(edges_input) > graphframes_max_edges:
            motif_match_pdf = _run_pandas_deterministic_fallback(working_df, scaled_mode=True)
            engine = "pandas_fallback_scaled"
        else:
            spark = _build_spark_session()
            edges_input = edges_input.rename(columns={"Timestamp": "timestamp"})
            edges_sp = spark.createDataFrame(edges_input)
            motif_match_sp, engine = _run_graphframes_detection(spark, edges_sp)
            motif_match_pdf = motif_match_sp.toPandas() if motif_match_sp is not None else pd.DataFrame()
    except Exception as exc:
        print(f"Spark motif scoring failed. Using pandas deterministic fallback. Reason: {exc}")
        motif_match_pdf = _run_pandas_deterministic_fallback(working_df)
        engine = "pandas_fallback"
    finally:
        if spark is not None:
            try:
                spark.stop()
            except BaseException:
                pass

    if motif_match_pdf.empty:
        motif_match_pdf = pd.DataFrame(columns=["transaction_id", "detected_pattern", "confidence_score", "motif_confidence_tier"])

    if "motif_confidence_tier" not in motif_match_pdf.columns:
        score_series = pd.to_numeric(motif_match_pdf.get("confidence_score", 0.0), errors="coerce").fillna(0.0)
        motif_match_pdf["motif_confidence_tier"] = np.where(
            score_series >= 0.9,
            "high_confidence",
            np.where(score_series > 0, "broad_pattern", "none"),
        )

    executed_at_utc = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    engine_status = "native" if engine == "graphframes_native" else "fallback"

    if engine != "pandas_fallback_scaled":
        random_pdf = _assign_random_pattern(working_df, motif_match_pdf)
        motif_match_pdf = pd.concat([motif_match_pdf, random_pdf], ignore_index=True)

    catalog = get_pattern_catalog()
    priority_map = {p.pattern_id: int(p.deterministic_priority) for p in catalog}
    motif_match_pdf["priority"] = motif_match_pdf["detected_pattern"].map(priority_map).fillna(99).astype(int)

    motif_best = (
        motif_match_pdf.sort_values(["transaction_id", "priority", "detected_pattern"])
        .drop_duplicates(subset=["transaction_id"], keep="first")
        [["transaction_id", "detected_pattern", "confidence_score", "motif_confidence_tier"]]
    )
    motif_best["transaction_id"] = pd.to_numeric(motif_best["transaction_id"], errors="coerce").fillna(-1).astype(np.int64)

    base_alert = alert_df.drop(columns=["detected_pattern", "confidence_score"], errors="ignore")
    updated_alert = base_alert.merge(motif_best, on="transaction_id", how="left")
    updated_alert["detected_pattern"] = updated_alert["detected_pattern"].fillna("none")
    updated_alert["confidence_score"] = pd.to_numeric(updated_alert["confidence_score"], errors="coerce").fillna(0.0)
    updated_alert["motif_confidence_tier"] = updated_alert["motif_confidence_tier"].fillna("none").astype(str)

    alert_out_path = data_dir / "alert_table.parquet"
    motif_out_path = data_dir / "motif_matches.parquet"
    summary_out_path = data_dir / "motif_pattern_summary.json"

    updated_alert.to_parquet(alert_out_path, index=False)
    motif_best.to_parquet(motif_out_path, index=False)

    summary = (
        motif_best["detected_pattern"].value_counts().rename_axis("pattern").reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    tier_summary = (
        motif_best["motif_confidence_tier"].value_counts().rename_axis("tier").reset_index(name="count")
        if not motif_best.empty
        else pd.DataFrame(columns=["tier", "count"])
    )
    summary_payload = {
        "executed_at_utc": executed_at_utc,
        "engine": engine,
        "engine_status": engine_status,
        "risk_threshold": risk_threshold,
        "max_edges": max_edges,
        "working_edge_count": int(len(working_df)),
        "matched_transaction_count": int(len(motif_best)),
        "pattern_counts": summary.to_dict(orient="records"),
        "confidence_tier_counts": tier_summary.to_dict(orient="records"),
    }
    summary_out_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    return {
        "executed_at_utc": executed_at_utc,
        "engine": engine,
        "engine_status": engine_status,
        "updated_alert_table": str(alert_out_path),
        "motif_matches": str(motif_out_path),
        "motif_summary": str(summary_out_path),
        "working_edge_count": int(len(working_df)),
        "matched_transaction_count": int(len(motif_best)),
    }


def main() -> None:
    result = run_motif_scoring()
    print("Deterministic motif scoring completed:")
    for key, value in result.items():
        print(f"- {key}: {value}")


if __name__ == "__main__":
    main()
