"""Prepare cached GINO grid neighborhoods from shared T3 geometry only."""
from __future__ import annotations

import argparse
import json

from . import geometry as geom_mod


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", default=None)
    ap.add_argument("--grids", nargs="*", default=["48x8x6", "64x10x8"])
    args = ap.parse_args(argv)
    out = {}
    for gs in args.grids:
        grid = tuple(int(x) for x in gs.lower().split("x"))
        geom = geom_mod.get_t3_geometry(grid, cache_root=args.cache_root)
        out[gs] = {"radius": geom.radius, "counts": geom.counts,
                   "cache_key": geom.cache_key,
                   "geometry_sha256": geom.geometry_sha}
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
