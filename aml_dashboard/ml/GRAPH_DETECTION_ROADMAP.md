# Graph Detection Upgrade Roadmap

## 1) Objective

Upgrade the AML system from tabular 1-hop detection to a hybrid graph-based stack that can detect all 8 FATF patterns with stronger precision and recall.

Target outcomes:
- Recall per pattern >= 85%
- Precision uplift vs current tabular champion model
- Reduced false positives for normal business behavior (for example payroll-like fan-out)

## 2) Current State and Gap

Current state:
- Champion model uses tabular proxy features with XGBoost and RandomForest.
- Graph visualization is available, but graph-native detection is not yet productionized.

Gaps:
- No multi-hop message passing model in production scoring.
- No deterministic motif engine to enforce exact pattern matching.
- No structural feature store for centrality and embeddings.
- No pattern confidence contract for dashboard analytics.

## 3) Target Architecture

Hybrid detection architecture (two-layer):
1. Deterministic layer: Spark GraphFrames motif finding for exact pattern signatures.
2. Probabilistic layer: Graph Neural Network (GraphSAGE or GAT) for multi-hop anomaly scoring.

Supporting services:
- Structural feature pipeline (PageRank, Betweenness, Node2Vec).
- Feature store for node and edge snapshots.
- Pattern confidence aggregation service for UI and analyst workflows.

## 4) FATF Pattern Coverage (8)

1. cycle
2. fan_in
3. fan_out
4. bipartite
5. stack
6. scatter_gather
7. gather_scatter
8. random

## 5) Delivery Plan by Phase

### Phase 0 - Baseline Freeze (1 week)
- Freeze current tabular benchmark metrics and threshold policy.
- Export pattern-level confusion baseline from current system.
- Define acceptance gates for graph migration.

Exit criteria:
- Baseline metrics signed off by model governance.

### Phase 1 - Graph Data Foundation (1-2 weeks)
- Build graph snapshot tables (nodes, edges, timestamps, labels).
- Add graph schema validation and reproducible split strategy.
- Add incremental snapshot partitioning for retraining.

Exit criteria:
- Versioned graph dataset with train/validation/test snapshots.

### Phase 2 - Deterministic Motif Engine (2 weeks)
- Implement GraphFrames motif queries for all 8 patterns.
- Add pattern-level deterministic flags and metadata.
- Calibrate motif strictness to reduce false positives.

Exit criteria:
- Pattern hit-rate report and motif quality review complete.

### Phase 3 - Graph ML Training (2-3 weeks)
- Train GraphSAGE and GAT candidates using multi-hop neighborhoods.
- Use class imbalance strategy and threshold optimization per pattern.
- Compare PyG and DGL training tracks on speed and recall.

Exit criteria:
- One champion graph model selected for offline evaluation.

### Phase 4 - Feature Upgrade (1-2 weeks)
- Add structural features: in/out degree, PageRank, Betweenness.
- Add Node2Vec embeddings and monitor drift.
- Build feature registry with lineage and freshness timestamps.

Exit criteria:
- Structural feature store is consumable by model and rule engines.

### Phase 5 - Fusion Scoring and Calibration (1 week)
- Blend deterministic motif outputs with GNN probabilities.
- Produce Pattern Confidence Score per edge and per subgraph.
- Calibrate decision policies to hit recall >= 85% for every pattern.

Exit criteria:
- Governance report includes pattern-level precision, recall, FPR.

### Phase 6 - Dashboard and UX Expansion (1 week)
- Add pattern dropdown filter for all 8 categories.
- Add Pattern Confidence Score in graph insights panel.
- Add cache strategy for large graph physics layout state.

Exit criteria:
- Analyst workflow validates usability and latency targets.

## 6) Performance and Reliability Plan

- Use snapshot-level caching for graph layout coordinates.
- Persist layout cache keyed by graph hash and filter signature.
- Show progress feedback during heavy graph rendering.
- Add fallback strategy for oversized graph slices (sampling and progressive loading).

## 7) Governance and Risk Controls

- Keep tabular champion in shadow mode during graph rollout.
- Run champion/challenger comparison for at least 2 cycles.
- Add pattern-level model cards and drift alerts.
- Record deterministic motif evidence for audit traceability.

## 8) Immediate Build Artifacts in This Repository

- Graph upgrade config and contracts.
- Motif templates for 8 patterns.
- Structural feature engineering scaffold.
- Readiness checker that exports graph upgrade status JSON.

## 9) Definition of Done

Graph upgrade is considered ready when:
- Every FATF pattern reports recall >= 85%.
- Precision improves over tabular baseline for high-volume normal traffic.
- Dashboard supports 8-pattern filtering and confidence display.
- Inference and visualization latency meet agreed analyst SLA.
