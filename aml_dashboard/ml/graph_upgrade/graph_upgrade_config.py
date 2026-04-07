from dataclasses import dataclass, asdict, field
from typing import Dict, List

try:
    from .pattern_catalog import FATF_PATTERNS
except ImportError:  # pragma: no cover - allows direct script execution
    from pattern_catalog import FATF_PATTERNS


@dataclass
class GNNConfig:
    backend: str = "pyg"
    architecture: str = "graphsage"
    hidden_dim: int = 128
    num_layers: int = 3
    dropout: float = 0.2
    learning_rate: float = 0.001
    epochs: int = 30
    class_imbalance_strategy: str = "weighted_bce"


@dataclass
class MotifConfig:
    engine: str = "graphframes"
    strict_time_window_hours: int = 24
    min_pattern_size: int = 3
    enable_exact_pattern_matching: bool = True
    matching_risk_threshold: float = 0.00
    evaluation_max_edges: int = 7000000
    high_confidence_min_score: float = 0.90
    broad_pattern_min_score: float = 0.70


@dataclass
class StructuralFeatureConfig:
    enable_pagerank: bool = True
    enable_betweenness: bool = True
    enable_node2vec: bool = True
    node2vec_dim: int = 32
    snapshot_interval: str = "daily"


@dataclass
class ThresholdTuningConfig:
    xgb_decision_threshold: float = 0.5618949797278971
    max_fpr_constraint: float = 0.20
    min_precision_constraint: float = 0.005
    candidate_quantiles: int = 400
    min_threshold: float = 0.01
    max_threshold: float = 0.99
    motif_target_recall_constraint: float = 0.85
    motif_candidate_points: int = 120
    motif_min_threshold: float = 0.90
    motif_max_threshold: float = 0.93


@dataclass
class GNNFoundationConfig:
    embedding_method: str = "deepwalk_proxy"
    embedding_dim: int = 16
    walk_length: int = 8
    walks_per_node: int = 4
    max_edges_for_feature_build: int = 200000


@dataclass
class UIUpgradeConfig:
    enable_pattern_dropdown: bool = True
    enable_pattern_confidence: bool = True
    default_pattern_filter: str = "all"
    default_deployment_mode: str = "Balanced (Recommended)"


@dataclass
class PerformanceConfig:
    edge_render_limit: int = 2000
    enable_layout_cache: bool = True
    cache_ttl_minutes: int = 60
    progress_bar_enabled: bool = True


@dataclass
class EvaluationTargets:
    min_recall_per_pattern: float = 0.85
    max_fpr_global: float = 0.20
    precision_must_improve_vs_tabular: bool = True


@dataclass
class GraphUpgradeConfig:
    gnn: GNNConfig = field(default_factory=GNNConfig)
    motif: MotifConfig = field(default_factory=MotifConfig)
    structural_features: StructuralFeatureConfig = field(default_factory=StructuralFeatureConfig)
    thresholds: ThresholdTuningConfig = field(default_factory=ThresholdTuningConfig)
    gnn_foundation: GNNFoundationConfig = field(default_factory=GNNFoundationConfig)
    ui: UIUpgradeConfig = field(default_factory=UIUpgradeConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    targets: EvaluationTargets = field(default_factory=EvaluationTargets)
    patterns: List[str] = field(default_factory=lambda: [p.pattern_id for p in FATF_PATTERNS])

    def to_dict(self) -> Dict:
        return asdict(self)


def default_graph_upgrade_config() -> GraphUpgradeConfig:
    return GraphUpgradeConfig()
