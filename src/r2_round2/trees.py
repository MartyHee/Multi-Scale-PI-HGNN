"""Round-2 tree regressors on frozen POD coefficients."""
from __future__ import annotations

import time
from typing import Any, Dict

import numpy as np


def _xgb_regressor(cfg: dict, seed: int):
    from xgboost import XGBRegressor
    f = dict(cfg["fixed"])
    p = dict(cfg["params"])
    return XGBRegressor(
        n_estimators=int(f["n_estimators"]),
        learning_rate=float(f["learning_rate"]),
        subsample=float(f["subsample"]),
        colsample_bytree=float(f["colsample_bytree"]),
        reg_lambda=float(f["reg_lambda"]),
        reg_alpha=float(f["reg_alpha"]),
        objective=str(f["objective"]),
        tree_method=str(f["tree_method"]),
        max_depth=int(p["max_depth"]),
        min_child_weight=float(p["min_child_weight"]),
        random_state=int(seed),
        n_jobs=1,
        verbosity=0,
    )


def _hist_regressor(cfg: dict):
    from sklearn.ensemble import HistGradientBoostingRegressor
    f = dict(cfg["fixed"])
    p = dict(cfg["params"])
    return HistGradientBoostingRegressor(
        max_iter=int(f["max_iter"]),
        learning_rate=float(f["learning_rate"]),
        l2_regularization=float(f["l2_regularization"]),
        early_stopping=False,
        loss=str(f["loss"]),
        max_features=float(f["max_features"]),
        max_leaf_nodes=int(p["max_leaf_nodes"]),
        min_samples_leaf=int(p["min_samples_leaf"]),
        random_state=int(f["random_state"]),
    )


def fit_models(model_name: str, resolved: dict, X_train: np.ndarray,
               targets: Dict[str, np.ndarray], seed: int,
               smoke: bool = False) -> Dict[str, Any]:
    """Fit independent task models; ExtraTrees is native multi-output."""
    t0 = time.time()
    models = {}
    stats = {}
    for task in ("disp", "force"):
        Y = np.asarray(targets[task], dtype=np.float64)
        if model_name == "extratrees":
            from sklearn.ensemble import ExtraTreesRegressor
            f = dict(resolved["fixed"])
            p = dict(resolved["params"])
            n_est = int(f["n_estimators"]) if not smoke else int(
                resolved.get("_smoke_n_estimators", 4))
            est = ExtraTreesRegressor(
                n_estimators=n_est,
                max_depth=p.get("max_depth"),
                min_samples_leaf=int(p["min_samples_leaf"]),
                max_features=float(f["max_features"]),
                bootstrap=bool(f["bootstrap"]),
                criterion=str(f["criterion"]),
                random_state=int(seed),
                n_jobs=1,
                verbose=0,
            )
            est.fit(X_train, Y)
            models[task] = est
            stats[task] = {
                "n_estimators_actual": int(len(est.estimators_)),
                "n_models": 1,
                "total_nodes": int(sum(getattr(t.tree_, "node_count", 0)
                                       for t in est.estimators_)),
            }
        elif model_name == "xgboost":
            n_est = int(resolved["fixed"]["n_estimators"]) if not smoke else int(
                resolved.get("_smoke_n_estimators", 4))
            cfg = dict(resolved)
            cfg["fixed"] = dict(resolved["fixed"]); cfg["fixed"]["n_estimators"] = n_est
            ests = []
            nodes = 0
            for c in range(Y.shape[1]):
                m = _xgb_regressor(cfg, seed)
                m.fit(X_train, Y[:, c])
                ests.append(m)
                try:
                    nodes += int(m.get_booster().trees_to_dataframe().shape[0])
                except Exception:
                    nodes += int(m.get_booster().num_boosted_rounds())
            models[task] = ests
            stats[task] = {"n_estimators_actual": n_est, "n_models": len(ests),
                           "total_nodes": int(nodes)}
        elif model_name == "histgb":
            n_iter = int(resolved["fixed"]["max_iter"]) if not smoke else int(
                resolved.get("_smoke_n_estimators", 4))
            cfg = dict(resolved)
            cfg["fixed"] = dict(resolved["fixed"]); cfg["fixed"]["max_iter"] = n_iter
            ests = []
            for c in range(Y.shape[1]):
                m = _hist_regressor(cfg)
                m.fit(X_train, Y[:, c])
                ests.append(m)
            models[task] = ests
            stats[task] = {"n_iter_actual": n_iter, "n_models": len(ests),
                           "total_nodes": None}
        else:
            raise ValueError(model_name)
    return {"models": models, "fit_sec": time.time() - t0,
            "fit_stats": stats, "seed": int(seed), "model": model_name}


def predict_coeff(fit: Dict[str, Any], task: str, X: np.ndarray) -> np.ndarray:
    model = fit["models"][task]
    if isinstance(model, list):
        return np.stack([np.asarray(m.predict(X), dtype=np.float64) for m in model], axis=1)
    return np.asarray(model.predict(X), dtype=np.float64)


def model_size_stats(fit: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for task, model in fit["models"].items():
        if isinstance(model, list):
            out[task] = {"n_models": len(model),
                         "n_estimators": [int(getattr(m, "n_estimators", 0))
                                          for m in model[:2]]}
        else:
            out[task] = {"n_models": 1,
                         "n_estimators": int(getattr(model, "n_estimators", 0))}
    return out
