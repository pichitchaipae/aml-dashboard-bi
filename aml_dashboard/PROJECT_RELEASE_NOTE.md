# Project Release Note

## Phase Closure Summary

Release date: 2026-04-07
Release scope: Graph upgrade balancing pass, executive tradeoff controls, deployment defaults, and governance reporting.

This release closes the current project phase with a balanced operating profile and presentation-ready artifacts.

## A) Detection Power

- Baseline (tabular-only): approximately 23% recall in pattern-oriented evaluation.
- Current graph-enhanced mode (balanced deployment): 92.18% recall.
- Recall target status: passed (target >= 85%).
- Key uplift: deterministic/scaled motif layer now complements the tabular score path with calibrated confidence gating.

Reference artifacts:
- data/evaluation_summary.json
- data/threshold_optimization_summary.json

## B) Scalability

- Pipeline processes the full LI-Small transaction graph scale (6,924,049 edges) in final verified runs.
- Architecture is GraphFrames-native compatible and includes a scalable engine path for high-volume execution.
- Final production-sized execution uses the scaled deterministic engine path with full artifact generation and governance outputs.

Reference artifacts:
- data/motif_pattern_summary.json
- data/motif_matching_result.json
- data/alert_table.parquet

## C) Efficiency and Governance Readiness

- Motif triage now separates alerts into:
  - high_confidence
  - broad_pattern
- Dashboard now includes workload-vs-recall tradeoff view and executive options for 90-95 recall operation.
- Gap-analysis foundation is fully aligned with ground truth parsing/matching (100% key match rate in evaluation pipeline).

Reference artifacts:
- data/evaluation_summary.json
- data/evaluation_pattern_matches.parquet
- data/threshold_optimization_summary.json

## Default Deployment Profile

- Deployment mode: Balanced (Recommended)
- Motif confidence threshold range (default constraints): 0.90 to 0.93
- Current selected motif threshold: 0.93

Reference config:
- data/graph_upgrade_config.json

## Executive Tradeoff Snapshot

- High recall option (>=95% GT recall): not available in the current calibrated 0.90-0.93 motif-threshold window.
- Balanced recall option (90-95% GT recall): available in optimization summary.
- Minimum workload above target option: available in optimization summary.

Note: In the final balanced closeout run, calibrated options collapse to motif threshold 0.93 (single operating point), so workload reduction within this constrained band is currently 0.0%. This is tracked as a next-phase optimization item.

## Final Artifacts for Presentation

- Governance tradeoff curve export image: data/Governance_Recall_Workload_Curve_FINAL.png
- Final SAR PDF: latest SAR_Report_*.pdf in data/
- Project closeout note: PROJECT_RELEASE_NOTE.md

## Final Status

This phase is marked complete for:
- recall target achievement (>85%)
- deployment default stabilization (balanced mode)
- executive-facing governance visibility (tradeoff + queueing)
- auditable outputs (evaluation, optimization, SAR export)
- environment and artifact readiness check (overall_ready = true)

Recommended next phase focus:
- reduce workload further while preserving >=85% recall through richer motif constraints and temporal context rules.
