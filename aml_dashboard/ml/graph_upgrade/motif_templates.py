from dataclasses import dataclass
from typing import Dict, List

try:
    from .pattern_catalog import get_pattern_lookup
except ImportError:  # pragma: no cover - allows direct script execution
    from pattern_catalog import get_pattern_lookup


@dataclass(frozen=True)
class MotifTemplate:
    template_id: str
    pattern_id: str
    display_name: str
    description: str
    graphframes_pattern: str
    required_columns: List[str]


# Note: Include relaxed variants to widen deterministic pattern coverage.
MOTIF_TEMPLATE_VARIANTS: List[MotifTemplate] = [
    MotifTemplate(
        template_id="cycle_3hop",
        pattern_id="cycle",
        display_name="Cycle",
        description="3-hop closed transfer path.",
        graphframes_pattern="(a)-[ab]->(b); (b)-[bc]->(c); (c)-[ca]->(a)",
        required_columns=["src", "dst", "amount", "timestamp"],
    ),
    MotifTemplate(
        template_id="fan_in_3sources",
        pattern_id="fan_in",
        display_name="Fan-In",
        description="Standard fan-in with 3 source accounts.",
        graphframes_pattern="(a)-[ab]->(x); (b)-[bx]->(x); (c)-[cx]->(x)",
        required_columns=["src", "dst", "amount", "timestamp"],
    ),
    MotifTemplate(
        template_id="fan_in_fuzzy_2sources",
        pattern_id="fan_in",
        display_name="Fan-In (Fuzzy)",
        description="Relaxed fan-in for two-source concentration to improve sensitivity.",
        graphframes_pattern="(a)-[ab]->(x); (b)-[bx]->(x)",
        required_columns=["src", "dst", "amount", "timestamp"],
    ),
    MotifTemplate(
        template_id="fan_out_3targets",
        pattern_id="fan_out",
        display_name="Fan-Out",
        description="Standard fan-out with 3 destination accounts.",
        graphframes_pattern="(x)-[xa]->(a); (x)-[xb]->(b); (x)-[xc]->(c)",
        required_columns=["src", "dst", "amount", "timestamp"],
    ),
    MotifTemplate(
        template_id="fan_out_fuzzy_2targets",
        pattern_id="fan_out",
        display_name="Fan-Out (Fuzzy)",
        description="Relaxed fan-out for two-target burst behavior.",
        graphframes_pattern="(x)-[xa]->(a); (x)-[xb]->(b)",
        required_columns=["src", "dst", "amount", "timestamp"],
    ),
    MotifTemplate(
        template_id="bipartite_dense",
        pattern_id="bipartite",
        display_name="Bipartite",
        description="Dense cross-group transfers between two partitions.",
        graphframes_pattern="(u1)-[e1]->(v1); (u2)-[e2]->(v2); (u1)-[e3]->(v2)",
        required_columns=["src", "dst", "amount", "timestamp"],
    ),
    MotifTemplate(
        template_id="stack_3hop",
        pattern_id="stack",
        display_name="Stack",
        description="Layered chain with 3 hops.",
        graphframes_pattern="(a)-[ab]->(b); (b)-[bc]->(c); (c)-[cd]->(d)",
        required_columns=["src", "dst", "amount", "timestamp"],
    ),
    MotifTemplate(
        template_id="stack_4hop_multistep",
        pattern_id="stack",
        display_name="Stack (Multi-Step)",
        description="Relaxed stack covering deeper 4-hop laundering chains.",
        graphframes_pattern="(a)-[ab]->(b); (b)-[bc]->(c); (c)-[cd]->(d); (d)-[de]->(e)",
        required_columns=["src", "dst", "amount", "timestamp"],
    ),
    MotifTemplate(
        template_id="scatter_gather_2branch",
        pattern_id="scatter_gather",
        display_name="Scatter-Gather",
        description="Scatter from one source and gather to one sink via two branches.",
        graphframes_pattern="(x)-[xa]->(a); (x)-[xb]->(b); (a)-[ay]->(y); (b)-[by]->(y)",
        required_columns=["src", "dst", "amount", "timestamp"],
    ),
    MotifTemplate(
        template_id="scatter_gather_3branch",
        pattern_id="scatter_gather",
        display_name="Scatter-Gather (3-Branch)",
        description="Relaxed scatter-gather with extra branch for noisy trajectories.",
        graphframes_pattern=(
            "(x)-[xa]->(a); (x)-[xb]->(b); (x)-[xc]->(c); "
            "(a)-[ay]->(y); (b)-[by]->(y); (c)-[cy]->(y)"
        ),
        required_columns=["src", "dst", "amount", "timestamp"],
    ),
    MotifTemplate(
        template_id="gather_scatter_2branch",
        pattern_id="gather_scatter",
        display_name="Gather-Scatter",
        description="Gather from two sources then scatter to two outputs.",
        graphframes_pattern="(a)-[ax]->(x); (b)-[bx]->(x); (x)-[xy]->(y); (x)-[xz]->(z)",
        required_columns=["src", "dst", "amount", "timestamp"],
    ),
    MotifTemplate(
        template_id="gather_scatter_3out",
        pattern_id="gather_scatter",
        display_name="Gather-Scatter (3-Out)",
        description="Relaxed gather-scatter with one extra outflow edge.",
        graphframes_pattern="(a)-[ax]->(x); (b)-[bx]->(x); (x)-[xy]->(y); (x)-[xz]->(z); (x)-[xw]->(w)",
        required_columns=["src", "dst", "amount", "timestamp"],
    ),
    MotifTemplate(
        template_id="random_single_edge",
        pattern_id="random",
        display_name="Random",
        description="Irregular single-edge behavior (fallback placeholder).",
        graphframes_pattern="(a)-[ab]->(b)",
        required_columns=["src", "dst", "amount", "timestamp"],
    ),
]


def _group_templates_by_pattern() -> Dict[str, List[MotifTemplate]]:
    grouped: Dict[str, List[MotifTemplate]] = {}
    for template in MOTIF_TEMPLATE_VARIANTS:
        grouped.setdefault(template.pattern_id, []).append(template)
    return grouped


def get_motif_template(pattern_id: str) -> MotifTemplate:
    grouped = _group_templates_by_pattern()
    if pattern_id not in grouped:
        known = ", ".join(sorted(grouped.keys()))
        raise ValueError(f"Unsupported pattern_id '{pattern_id}'. Known ids: {known}")
    return grouped[pattern_id][0]


def list_all_templates() -> List[MotifTemplate]:
    lookup = get_pattern_lookup()
    grouped = _group_templates_by_pattern()
    # Return templates ordered by the canonical pattern catalog with variant ordering preserved.
    ordered = []
    for pattern_id in lookup.keys():
        ordered.extend(grouped.get(pattern_id, []))
    return ordered
