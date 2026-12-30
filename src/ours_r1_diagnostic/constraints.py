"""Support and offset rigid-link kinematic projections (P1/P2/P3) for T3.

All linear algebra is float64.  Projection is in normalized output space
z (q = mu + S z) using the exact least-squares formula
    z* = z - A^T (A A^T)^+ (A z - d),  A = C S, d = -C mu,
with row-scaled SVD per independent local block.  No full-graph dense matrix
is ever formed; links are indexed once by the original 2,025 records.
"""
from __future__ import annotations
import numpy as np
import torch

from . import paths

_EPS = np.finfo(np.float64).eps


def _block_operator(C, mu_block, scale_block):
    """Build normalized-space orthogonal projector for one independent block."""
    C = np.asarray(C, dtype=np.float64)
    mu = np.asarray(mu_block, dtype=np.float64)
    scale = np.asarray(scale_block, dtype=np.float64)
    A = C * scale[None, :]
    d = -(C @ mu)
    row_norm = np.linalg.norm(A, axis=1)
    if not np.isfinite(row_norm).all() or np.any(row_norm <= 0):
        raise RuntimeError("zero/non-finite constraint row in projection block")
    Ar = A / row_norm[:, None]
    dr = d / row_norm
    U, s, Vt = np.linalg.svd(Ar, full_matrices=False)
    if not np.isfinite(s).all() or s[0] <= 0:
        raise RuntimeError("invalid singular values in constraint block")
    tol = max(Ar.shape) * _EPS * s[0]
    rank = int(np.sum(s > tol))
    cond = float(s[0] / s[-1]) if s[-1] > 0 else float("inf")
    r = rank
    # coef = V_r diag(1/s_r) U_r^T  (d x m)
    coef = (Vt[:r].T / s[:r]) @ U[:, :r].T
    M = np.eye(C.shape[1], dtype=np.float64) - coef @ Ar
    offset = coef @ dr
    residual_after = float(np.abs(Ar @ (M @ np.zeros(C.shape[1]) + offset) - dr).max())
    return {
        "M": M, "offset": offset, "rank": rank, "rows": int(C.shape[0]),
        "cols": int(C.shape[1]), "condition_number": cond,
        "singular_values": s.tolist(), "row_scales": row_norm.tolist(),
        "rank_deficient": bool(rank < C.shape[0]),
        "operator_constraint_residual": residual_after,
    }


def solve_block_reference(C, mu_block, scale_block, z_block):
    """Independent dense double-precision reference using explicit pinv."""
    C = np.asarray(C, dtype=np.float64)
    mu = np.asarray(mu_block, dtype=np.float64)
    scale = np.asarray(scale_block, dtype=np.float64)
    A = C * scale[None, :]
    d = -(C @ mu)
    z = np.asarray(z_block, dtype=np.float64)
    return z - A.T @ (np.linalg.pinv(A @ A.T) @ (A @ z - d))


class ConstraintSystem:
    def __init__(self, geometry_path=None, moments=None):
        geometry_path = paths.GEOMETRY_PATH if geometry_path is None else geometry_path
        if moments is None:
            stats = paths.read_json(paths.T3 / "stats/train_stats.json")
            moments = {
                "disp_mean": np.asarray(stats["arrays"]["y_disp"]["mean"], dtype=np.float64),
                "disp_scale": np.asarray(stats["arrays"]["y_disp"]["scale"], dtype=np.float64),
            }
        self.disp_mean = np.asarray(moments["disp_mean"], dtype=np.float64)
        self.disp_scale = np.asarray(moments["disp_scale"], dtype=np.float64)
        if self.disp_mean.shape != (6,) or self.disp_scale.shape != (6,) or \
                not (self.disp_scale > 0).all():
            raise RuntimeError("invalid displacement normalization moments")
        with np.load(geometry_path, allow_pickle=False) as g:
            self.node_ids = np.asarray(g["node_ids"]).astype(np.int64)
            self.node_xyz = np.asarray(g["node_xyz"]).astype(np.float64)
            self.support_node_index = np.asarray(g["support_node_index"]).astype(np.int64)
            self.support_flags = np.asarray(g["support_flags"]).astype(bool)
            link = np.asarray(g["link_edge_index"]).astype(np.int64)
        if self.node_ids.shape != (4770,) or self.node_xyz.shape != (4770, 3):
            raise RuntimeError("T3 geometry shape mismatch")
        self.link_i = link[0].copy()
        self.link_j = link[1].copy()
        if self.link_i.shape != (2025,):
            raise RuntimeError("T3 link count mismatch")
        self.link_r = self.node_xyz[self.link_j] - self.node_xyz[self.link_i]
        self.support_flags = self.support_flags.astype(bool)
        if self.support_flags.sum() != 14:
            raise RuntimeError("support constraint count != 14")
        self.support_rows = []
        for pos, node in enumerate(self.support_node_index):
            for dof in range(6):
                if bool(self.support_flags[pos, dof]):
                    self.support_rows.append({
                        "support_row": int(pos), "node_index": int(node),
                        "node_id": int(self.node_ids[int(node)]),
                        "dof": int(dof),
                        "component": paths.DISP_COMPONENTS[dof],
                        "unit": paths.DISP_UNITS[dof],
                    })
        self.support_by_node = {
            int(node): self.support_flags[pos].copy()
            for pos, node in enumerate(self.support_node_index)
        }
        self.target_norm = -self.disp_mean / self.disp_scale
        self.scale_block = np.tile(self.disp_scale, 2)
        self.mu_block = np.tile(self.disp_mean, 2)
        self._build_link_operators()

    def _link_C_rows(self, idx, flags_i=None, flags_j=None):
        i, j = int(self.link_i[idx]), int(self.link_j[idx])
        r = self.link_r[idx]
        rows = []
        # Translation residual: u_j - u_i - theta_i x r = 0 (m)
        # cross(theta,r) = [ty*rz - tz*ry, tz*rx - tx*rz, tx*ry - ty*rx]
        rx, ry, rz = float(r[0]), float(r[1]), float(r[2])
        for axis in range(3):
            row = np.zeros(12, dtype=np.float64)
            row[6 + axis] += 1.0        # +u_j
            row[axis] -= 1.0            # -u_i
            if axis == 0:
                row[3 + 1] = -rz
                row[3 + 2] = ry
            elif axis == 1:
                row[3 + 0] = rz
                row[3 + 2] = -rx
            else:
                row[3 + 0] = -ry
                row[3 + 1] = rx
            rows.append(row)
        # Rotation residual: theta_j - theta_i = 0 (rad)
        for k in range(3):
            row = np.zeros(12, dtype=np.float64)
            row[6 + 3 + k] += 1.0
            row[3 + k] -= 1.0
            rows.append(row)
        if flags_i is not None:
            for dof in range(6):
                if bool(flags_i[dof]):
                    row = np.zeros(12, dtype=np.float64)
                    row[dof] = 1.0       # u_i,d = 0 physical
                    rows.append(row)
        if flags_j is not None:
            for dof in range(6):
                if bool(flags_j[dof]):
                    row = np.zeros(12, dtype=np.float64)
                    row[6 + dof] = 1.0   # u_j,d = 0 physical
                    rows.append(row)
        return np.asarray(rows, dtype=np.float64)

    def _build_link_operators(self):
        L = len(self.link_i)
        self.p2_M = np.empty((L, 12, 12), dtype=np.float64)
        self.p2_off = np.empty((L, 12), dtype=np.float64)
        self.p3_M = np.empty((L, 12, 12), dtype=np.float64)
        self.p3_off = np.empty((L, 12), dtype=np.float64)
        p2_ranks, p2_conds, p3_ranks, p3_conds = [], [], [], []
        p3_rows = []
        for idx in range(L):
            C2 = self._link_C_rows(idx, None, None)
            op2 = _block_operator(C2, self.mu_block, self.scale_block)
            if op2["rank_deficient"]:
                raise RuntimeError(f"P2 link block {idx} rank deficient")
            self.p2_M[idx] = op2["M"]
            self.p2_off[idx] = op2["offset"]
            p2_ranks.append(op2["rank"])
            p2_conds.append(op2["condition_number"])
            flags_i = self.support_by_node.get(int(self.link_i[idx]))
            flags_j = self.support_by_node.get(int(self.link_j[idx]))
            C3 = self._link_C_rows(idx, flags_i, flags_j)
            op3 = _block_operator(C3, self.mu_block, self.scale_block)
            if op3["rank_deficient"]:
                raise RuntimeError(f"P3 link block {idx} rank deficient")
            self.p3_M[idx] = op3["M"]
            self.p3_off[idx] = op3["offset"]
            p3_ranks.append(op3["rank"])
            p3_conds.append(op3["condition_number"])
            p3_rows.append(int(C3.shape[0]))
        self.p2_stats = {
            "blocks": L, "rows_min": 6, "rows_max": 6,
            "rank_min": int(min(p2_ranks)), "rank_max": int(max(p2_ranks)),
            "condition_min": float(min(p2_conds)),
            "condition_median": float(np.median(p2_conds)),
            "condition_max": float(max(p2_conds)),
        }
        self.p3_stats = {
            "blocks": L, "rows_min": int(min(p3_rows)), "rows_max": int(max(p3_rows)),
            "rank_min": int(min(p3_ranks)), "rank_max": int(max(p3_ranks)),
            "condition_min": float(min(p3_conds)),
            "condition_median": float(np.median(p3_conds)),
            "condition_max": float(max(p3_conds)),
        }
        # Standalone support rows (nodes not endpoints of any link) for P3.
        endpoints = set(self.link_i.tolist()) | set(self.link_j.tolist())
        self.p3_standalone_support = []
        for row in self.support_rows:
            if row["node_index"] not in endpoints:
                self.p3_standalone_support.append(row)
        self.p3_link_support_row_count = int(
            14 - len(self.p3_standalone_support))
        self.p1_stats = {
            "blocks": len(self.support_rows), "rank": len(self.support_rows),
            "rows": len(self.support_rows), "condition_max": 1.0,
            "dofs": [{"node_index": r["node_index"], "node_id": r["node_id"],
                      "dof": r["dof"], "component": r["component"],
                      "unit": r["unit"], "target_norm": float(self.target_norm[r["dof"]])}
                     for r in self.support_rows],
        }

    # ------------------------------------------------------------------
    def apply_p1(self, norm_disp):
        z = np.array(norm_disp, dtype=np.float64, copy=True)
        for row in self.support_rows:
            z[row["node_index"], row["dof"]] = self.target_norm[row["dof"]]
        return z

    def _apply_link_blocks(self, z, M, off):
        i, j = self.link_i, self.link_j
        block = np.concatenate([z[i], z[j]], axis=1)  # (L,12)
        out = np.einsum("nij,nj->ni", M, block) + off
        res = z.copy()
        res[i] = out[:, :6]
        res[j] = out[:, 6:]
        return res

    def apply_p2(self, norm_disp):
        return self._apply_link_blocks(np.asarray(norm_disp, dtype=np.float64),
                                       self.p2_M, self.p2_off)

    def apply_p3(self, norm_disp):
        z = np.asarray(norm_disp, dtype=np.float64)
        res = self._apply_link_blocks(z, self.p3_M, self.p3_off)
        # supports on link endpoints were solved jointly inside p3 blocks;
        # only standalone support constraints remain to be applied directly.
        for row in self.p3_standalone_support:
            res[row["node_index"], row["dof"]] = self.target_norm[row["dof"]]
        return res

    def apply(self, norm_disp, scheme):
        z = np.asarray(norm_disp, dtype=np.float64)
        if scheme == "P0":
            return z.copy()
        if scheme == "P1":
            return self.apply_p1(z)
        if scheme == "P2":
            return self.apply_p2(z)
        if scheme == "P3":
            return self.apply_p3(z)
        raise ValueError(f"unknown scheme {scheme!r}")

    def apply_batch(self, norm_disp_batch, scheme, n_graphs=None, nodes_per_graph=4770):
        arr = norm_disp_batch
        if isinstance(arr, torch.Tensor):
            arr = arr.detach().cpu().numpy()
        arr = np.asarray(arr, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 6 or arr.shape[0] % nodes_per_graph != 0:
            raise RuntimeError(f"batch displacement shape invalid: {arr.shape}")
        G = arr.shape[0] // nodes_per_graph
        if n_graphs is not None and int(n_graphs) != G:
            raise RuntimeError("graph count mismatch in projection batch")
        out = np.empty_like(arr)
        for g in range(G):
            sl = slice(g * nodes_per_graph, (g + 1) * nodes_per_graph)
            out[sl] = self.apply(arr[sl], scheme)
        return out

    # ------------------------------------------------------------------
    def constraint_residuals_physical(self, disp_phys):
        """Residuals in physical units (m, rad) for one graph."""
        q = np.asarray(disp_phys, dtype=np.float64)
        if q.shape != (4770, 6):
            raise RuntimeError(f"physical displacement shape invalid: {q.shape}")
        sv = np.array([q[r["node_index"], r["dof"]] for r in self.support_rows],
                      dtype=np.float64)
        support_by_comp = {}
        for dof, comp in enumerate(paths.DISP_COMPONENTS[:3]):
            vals = np.array([q[r["node_index"], r["dof"]] for r in self.support_rows
                             if r["dof"] == dof], dtype=np.float64)
            support_by_comp[comp] = {
                "n": int(vals.size), "unit": "m",
                "max_abs": float(np.abs(vals).max()) if vals.size else 0.0,
                "rms": float(np.sqrt(np.mean(vals * vals))) if vals.size else 0.0,
                "mean": float(vals.mean()) if vals.size else 0.0,
            }
        u_i, u_j = q[self.link_i, :3], q[self.link_j, :3]
        th_i = q[self.link_i, 3:6]
        th_j = q[self.link_j, 3:6]
        # arm = u_j - u_i - theta_i x r
        cross = np.empty_like(u_i)
        r = self.link_r
        cross[:, 0] = th_i[:, 1] * r[:, 2] - th_i[:, 2] * r[:, 1]
        cross[:, 1] = th_i[:, 2] * r[:, 0] - th_i[:, 0] * r[:, 2]
        cross[:, 2] = th_i[:, 0] * r[:, 1] - th_i[:, 1] * r[:, 0]
        arm = u_j - u_i - cross
        drot = th_j - th_i
        trans = {}
        rot = {}
        for k, comp in enumerate(("x", "y", "z")):
            trans[comp] = {"n": int(arm.shape[0]), "unit": "m",
                           "max_abs": float(np.abs(arm[:, k]).max()),
                           "rms": float(np.sqrt(np.mean(arm[:, k] ** 2)))}
            rot[comp] = {"n": int(drot.shape[0]), "unit": "rad",
                         "max_abs": float(np.abs(drot[:, k]).max()),
                         "rms": float(np.sqrt(np.mean(drot[:, k] ** 2)))}
        return {
            "support": {"by_component": support_by_comp, "n": int(sv.size),
                        "unit": "m", "max_abs": float(np.abs(sv).max()),
                        "rms": float(np.sqrt(np.mean(sv * sv)))},
            "link_translation_arm": {"by_component": trans, "n": int(arm.shape[0]),
                                     "unit": "m", "max_abs": float(np.abs(arm).max()),
                                     "rms": float(np.sqrt(np.mean(arm * arm)))},
            "link_rotation": {"by_component": rot, "n": int(drot.shape[0]),
                              "unit": "rad", "max_abs": float(np.abs(drot).max()),
                              "rms": float(np.sqrt(np.mean(drot * drot)))},
        }
