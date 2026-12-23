"""PyG backend controls for deterministic round-6 R-GCN reduction path."""
from __future__ import annotations
from contextlib import contextmanager
import torch_geometric.backend as pyg_backend


@contextmanager
def segment_matmul_disabled():
    """Force torch_geometric.backend.use_segment_matmul=False and restore on exit."""
    old = pyg_backend.use_segment_matmul
    pyg_backend.use_segment_matmul = False
    try:
        yield old
    finally:
        pyg_backend.use_segment_matmul = old


def current_segment_matmul_setting():
    return pyg_backend.use_segment_matmul
