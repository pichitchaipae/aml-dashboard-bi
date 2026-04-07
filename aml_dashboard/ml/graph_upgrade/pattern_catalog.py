from dataclasses import dataclass
from typing import List, Dict


@dataclass(frozen=True)
class PatternSpec:
    pattern_id: str
    display_name: str
    description: str
    deterministic_priority: int
    expected_difficulty: str
    color_hex: str


FATF_PATTERNS: List[PatternSpec] = [
    PatternSpec(
        pattern_id="cycle",
        display_name="Cycle",
        description="Closed-loop fund movement across accounts before returning to origin.",
        deterministic_priority=1,
        expected_difficulty="medium",
        color_hex="#0E7A0D",
    ),
    PatternSpec(
        pattern_id="fan_in",
        display_name="Fan-In",
        description="Many sources transfer funds into one sink account in a short interval.",
        deterministic_priority=2,
        expected_difficulty="medium",
        color_hex="#1D4ED8",
    ),
    PatternSpec(
        pattern_id="fan_out",
        display_name="Fan-Out",
        description="Single source disperses funds into many destination accounts.",
        deterministic_priority=2,
        expected_difficulty="medium",
        color_hex="#DC2626",
    ),
    PatternSpec(
        pattern_id="bipartite",
        display_name="Bipartite",
        description="Two account groups with dense cross-group transfers and sparse intra-group flow.",
        deterministic_priority=3,
        expected_difficulty="hard",
        color_hex="#7C3AED",
    ),
    PatternSpec(
        pattern_id="stack",
        display_name="Stack",
        description="Layered sequential movement through intermediate laundering stages.",
        deterministic_priority=1,
        expected_difficulty="hard",
        color_hex="#C2410C",
    ),
    PatternSpec(
        pattern_id="scatter_gather",
        display_name="Scatter-Gather",
        description="Funds scatter to many nodes, then converge into aggregation accounts.",
        deterministic_priority=1,
        expected_difficulty="hard",
        color_hex="#0891B2",
    ),
    PatternSpec(
        pattern_id="gather_scatter",
        display_name="Gather-Scatter",
        description="Funds aggregate from many sources then split to multiple destinations.",
        deterministic_priority=1,
        expected_difficulty="hard",
        color_hex="#BE185D",
    ),
    PatternSpec(
        pattern_id="random",
        display_name="Random",
        description="Irregular transfer behavior that does not fit deterministic motifs cleanly.",
        deterministic_priority=4,
        expected_difficulty="hard",
        color_hex="#4B5563",
    ),
]


def get_pattern_catalog() -> List[PatternSpec]:
    return FATF_PATTERNS.copy()


def get_pattern_lookup() -> Dict[str, PatternSpec]:
    return {p.pattern_id: p for p in FATF_PATTERNS}


def get_pattern_display_lookup() -> Dict[str, str]:
    return {p.pattern_id: p.display_name for p in FATF_PATTERNS}


def get_pattern_color_lookup() -> Dict[str, str]:
    return {p.pattern_id: p.color_hex for p in FATF_PATTERNS}


def validate_pattern_ids(pattern_ids: List[str]) -> None:
    known = {p.pattern_id for p in FATF_PATTERNS}
    unknown = sorted(set(pattern_ids) - known)
    if unknown:
        raise ValueError(f"Unknown pattern ids: {unknown}. Known patterns: {sorted(known)}")
