"""Read-only reuse of old G metrics; only output summary schema is versioned."""
from src.ours_r1_g.metrics import *
from src.ours_r1_g.metrics import _component_block
import src.ours_r1_g.metrics as _old
from . import paths

def build_summary(arrays, field_meta, moments, *, mode="formal", fixture=False, test_fixture=False):
    out = _old.build_summary(arrays, field_meta, moments, mode=mode, fixture=fixture,
                             test_fixture=test_fixture)
    if isinstance(out, dict):
        out["schema"] = paths.SCHEMA_INCREMENT_SUMMARY
    return out
