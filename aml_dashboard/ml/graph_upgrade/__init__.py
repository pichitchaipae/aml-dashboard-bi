"""Graph upgrade scaffolding for AML detection roadmap.

This package contains planning contracts and starter utilities for migrating
from tabular AML detection to graph-native detection.
"""

from .pattern_catalog import FATF_PATTERNS, PatternSpec
from .graph_upgrade_config import GraphUpgradeConfig, default_graph_upgrade_config

__all__ = [
    "FATF_PATTERNS",
    "PatternSpec",
    "GraphUpgradeConfig",
    "default_graph_upgrade_config",
]
