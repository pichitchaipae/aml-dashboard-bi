from dataclasses import dataclass, asdict
from typing import Dict, List

try:
    from .pattern_catalog import FATF_PATTERNS
except ImportError:  # pragma: no cover - allows direct script execution
    from pattern_catalog import FATF_PATTERNS


PATTERN_DROPDOWN_OPTIONS = ["all"] + [p.pattern_id for p in FATF_PATTERNS]


@dataclass
class PatternConfidenceRecord:
    transaction_id: int
    src_account: str
    dst_account: str
    top_pattern: str
    pattern_confidence_score: float
    gnn_score: float
    motif_score: float
    risk_score: float

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class PatternSummary:
    pattern_id: str
    support_count: int
    avg_confidence: float
    recall_estimate: float
    precision_estimate: float

    def to_dict(self) -> Dict:
        return asdict(self)


def validate_pattern_for_ui(pattern_id: str) -> None:
    if pattern_id not in PATTERN_DROPDOWN_OPTIONS:
        raise ValueError(
            f"Unsupported pattern '{pattern_id}'. Allowed values: {PATTERN_DROPDOWN_OPTIONS}"
        )


def create_empty_summary() -> List[Dict]:
    rows = []
    for pattern in FATF_PATTERNS:
        rows.append(
            PatternSummary(
                pattern_id=pattern.pattern_id,
                support_count=0,
                avg_confidence=0.0,
                recall_estimate=0.0,
                precision_estimate=0.0,
            ).to_dict()
        )
    return rows
