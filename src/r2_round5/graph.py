"""Round-5 wrapper over the frozen round-4 homogeneous graph definition.

The graph conversion is intentionally reused read-only from
``src/r2_round4/graph.py`` (read-only dependency in the round-5 identity).
"""
from __future__ import annotations
from src.r2_round4 import graph as _r4

ROLE_NAMES = _r4.ROLE_NAMES
EXPECTED_PER_GRAPH_COUNTS = _r4.EXPECTED_PER_GRAPH_COUNTS
EXPECTED_SINGLE_EDGE_SHA256 = _r4.EXPECTED_SINGLE_EDGE_SHA256
convert_batch = _r4.convert_batch
single_graph_edge_sha256 = _r4.single_graph_edge_sha256
validate_homogeneous_batch = _r4.validate_homogeneous_batch
