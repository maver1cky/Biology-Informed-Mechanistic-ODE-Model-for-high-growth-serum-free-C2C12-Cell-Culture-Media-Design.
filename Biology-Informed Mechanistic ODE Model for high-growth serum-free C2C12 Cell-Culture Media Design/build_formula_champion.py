# -*- coding: utf-8 -*-
"""Select a leakage-safe champion and propose in-domain new formulations.

The champion is selected only from grouped held-out formulations. Candidate
media are convex mixtures of observed MOBO media, so they interpolate inside
the observed design space rather than make unsupported extrapolations.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import stats
from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.model_selection import GroupKFold

from core import data_mouse as DM, fitting as F, media_db as MDB, ode_model as M
from core import formula_data as RMF


ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "formula_champion_outputs")
OUT_JSON = os.path.join(OUT_DIR, "formula_champion.json")
OUT_PRED = os.path.join(OUT_DIR, "champion_oof_predictions.csv")
OUT_CAND = os.path.join(OUT_DIR, "candidate_formulations.csv")
OUT_FIG = os.path.join(OUT_DIR, "champion_validation_and_candidates.png")
FEATURES = list(M.REQUIRED_CHANNELS)
SEED = 20260820


def runtime_versions():
    return {
        "python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__, "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
    }


def sha256_file(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def provenance_hashes():
    """SHA-256 fingerprints of code and raw tables that determine this result."""
    paths = [
        "build_formula_champion.py", "validate_future_batches.py",
        os.path.join("core", "data_mouse.py"), os.path.join("core", "formula_data.py"),
        os.path.join("core", "media_db.py"), os.path.join("core", "ode_model.py"),
        os.path.join("core", "fitting.py"),
        os.path.join("core", "fitting.py"),
        os.path.join("GradStuff_Cosenza-main", "DBO_Data", "BO_data.txt"),
        os.path.join("GradStuff_Cosenza-main", "DBO_Data", "BO_outputs.txt"),
        os.path.join("GradStuff_Cosenza-main", "MOBO_Data", "X.txt"),
        os.path.join("GradStuff_Cosenza-main", "MOBO_Data", "Y.txt"),
    ]
    out = {}
    for relative in paths:
        path = os.path.join(ROOT, relative)
        out[relative.replace("\\", "/")] = sha256_file(path)
    return out


GRIDS = {
    # Prespecified configuration from benchmark_baselines.py. Keeping it as a
    # named candidate prevents nested retuning from silently discarding a
    # stronger model that was fixed before this champion comparison.
    "GradientBoostingPrespecified": [
        {"n_estimators": 400, "max_depth": 3, "learning_rate": 0.05,
         "min_samples_leaf": 1, "subsample": 0.8}],
    "GradientBoosting": [
        {"n_estimators": n, "max_depth": d, "learning_rate": lr,
         "min_samples_leaf": leaf, "subsample": 0.8}
        for n, d, lr, leaf in [
            (250, 2, 0.04, 2), (400, 2, 0.03, 3),
            (300, 3, 0.04, 2), (450, 3, 0.025, 3),
        ]],
    "RandomForest": [
        {"n_estimators": 600, "min_samples_leaf": leaf,
         "max_features": mf, "n_jobs": -1}
        for leaf, mf in [(1, 0.7), (2, 0.7), (3, 1.0)]],
    "ExtraTrees": [
        {"n_estimators": 600, "min_samples_leaf": leaf,
         "max_features": mf, "n_jobs": -1}
        for leaf, mf in [(1, 0.7), (2, 0.7), (3, 1.0)]],
}


def atomic_dump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=float)
    os.replace(tmp, path)


def make_x(frame):
    return np.log1p(np.maximum(frame[FEATURES].to_numpy(float), 0.0))


def prototype(name, params):
    if name in ("GradientBoosting", "GradientBoostingPrespecified"):
        return GradientBoostingRegressor(
            random_state=(0 if name == "GradientBoostingPrespecified" else SEED), **params)
    if name == "RandomForest":
        return RandomForestRegressor(random_state=SEED, **params)
    if name == "ExtraTrees":
        return ExtraTreesRegressor(random_state=SEED, **params)
    raise KeyError(name)


def fit_estimator(est, x, y, w):
    est.fit(x, y, sample_weight=w)
    return est


def tune(name, d, outer_tr, form, raw, weights):
    groups = form[outer_tr]
    inner = list(GroupKFold(n_splits=3).split(outer_tr, groups=groups))
    losses = []
    for params in GRIDS[name]:
        ls = []
        for itr_rel, iva_rel in inner:
            itr, iva = outer_tr[itr_rel], outer_tr[iva_rel]
            fd = RMF.build_variant_dataset(raw, weights, "A_with_lowfid", set(form[itr]))
            x, y, w = make_x(fd), fd.y_c.to_numpy(float), fd.w.to_numpy(float)
            est = prototype(name, params)
            fit_estimator(est, x[itr], y[itr], w[itr])
            ls.append(float(np.average((est.predict(x[iva]) - y[iva]) ** 2,
                                       weights=w[iva])))
        losses.append(float(np.mean(ls)))
    return GRIDS[name][int(np.argmin(losses))], losses


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {"R2": float(F.r2_score(y, p)),
            "RMSE": float(np.sqrt(np.mean((y-p)**2))),
            "MAE": float(np.mean(np.abs(y-p))),
            "rho": float(stats.spearmanr(p, y).statistic)}


def outer_cv(name, d, raw, weights):
    form = d.form_id.to_numpy()
    folds = list(GroupKFold(n_splits=5).split(d, groups=form))
    oy = np.full(len(d), np.nan); op = np.full(len(d), np.nan)
    hi_all = np.zeros(len(d), bool); models = []; records = []
    for fold, (tr, te) in enumerate(folds, 1):
        params, inner_losses = tune(name, d, tr, form, raw, weights)
        fd = RMF.build_variant_dataset(raw, weights, "A_with_lowfid", set(form[tr]))
        x, y, w = make_x(fd), fd.y_c.to_numpy(float), fd.w.to_numpy(float)
        est = prototype(name, params)
        fit_estimator(est, x[tr], y[tr], w[tr])
        pred = est.predict(x[te]); hi = F.eval_mask_of(fd)[te]
        oy[te], op[te], hi_all[te] = y[te], pred, hi
        models.append(est)
        records.append({"fold": fold, "params": params, "inner_weighted_mse": inner_losses,
                        "train_form_ids": sorted(set(map(str, form[tr]))),
                        "test_form_ids": sorted(set(map(str, form[te])))})
    mask = np.isfinite(oy) & np.isfinite(op) & hi_all
    return {"metrics_high_fidelity": metrics(oy[mask], op[mask]),
            "n_scored_rows_high_fidelity": int(mask.sum()), "folds": records}, \
           oy, op, hi_all, models


def distance_stress(name, d, raw, weights):
    forms = d.groupby("form_id", sort=False).first().reset_index()
    xform = make_x(forms)
    med = np.median(xform, axis=0)
    mad = np.median(np.abs(xform-med), axis=0); mad[mad < 1e-9] = 1.0
    dist = np.sqrt(np.mean(((xform-med)/mad)**2, axis=1))
    test_ids = set(forms.loc[dist >= np.quantile(dist, .8), "form_id"].astype(str))
    te = d.form_id.astype(str).isin(test_ids).to_numpy(); tr = ~te
    form = d.form_id.to_numpy()
    params, _ = tune(name, d, np.flatnonzero(tr), form, raw, weights)
    fd = RMF.build_variant_dataset(raw, weights, "A_with_lowfid", set(form[tr]))
    x, y, w = make_x(fd), fd.y_c.to_numpy(float), fd.w.to_numpy(float)
    est = prototype(name, params); fit_estimator(est, x[tr], y[tr], w[tr])
    hi = F.eval_mask_of(fd)[te]
    return {"definition": "farthest 20% by robust log-composition distance",
            "target_preprocessing": "recomputed from training formulations only",
            "n_train_formulations": int(d.loc[tr, "form_id"].nunique()),
            "n_test_formulations": int(d.loc[te, "form_id"].nunique()),
            # The scored sample here is very small (six cell-count rows on the
            # current data).  Reporting R2 without n invites over-reading it.
            "n_scored_rows_high_fidelity": int(hi.sum()),
            "metrics_high_fidelity": metrics(y[te][hi], est.predict(x[te])[hi]),
            "params": params}


def nested_selection(result, model_cache, d):
    """Unbiased estimate of the *whole* champion-selection procedure.

    ``result["models"][name]["metrics_high_fidelity"]["R2"]`` is the score of one
    model family on the pooled out-of-fold predictions.  Taking the maximum of
    those four numbers and reporting it as "the champion's held-out R2" is
    optimistically biased, because the same held-out rows chose the winner.

    Here the family is chosen **inside each outer fold** using only that fold's
    inner cross-validation loss, and the corresponding out-of-fold predictions
    are stitched together.  No extra fitting is required: the inner losses and
    the per-family out-of-fold predictions were already computed.
    """
    form = d.form_id.to_numpy()
    folds = list(GroupKFold(n_splits=5).split(d, groups=form))
    names = list(result["models"])
    oy = np.full(len(d), np.nan)
    op = np.full(len(d), np.nan)
    hi = np.zeros(len(d), bool)
    chosen = []
    for fi, (_tr, te) in enumerate(folds):
        best = min(names,
                   key=lambda n: min(result["models"][n]["folds"][fi]["inner_weighted_mse"]))
        chosen.append(best)
        oy_b, op_b, oh_b, _models = model_cache[best]
        oy[te], op[te], hi[te] = oy_b[te], op_b[te], oh_b[te]
    mask = np.isfinite(oy) & np.isfinite(op) & hi
    return {"definition": "model family chosen inside each outer fold by inner CV loss",
            "chosen_model_per_fold": chosen,
            "n_scored_rows_high_fidelity": int(mask.sum()),
            "metrics_high_fidelity": metrics(oy[mask], op[mask])}


def full_model(name, d, raw, weights):
    all_idx = np.arange(len(d)); form = d.form_id.to_numpy()
    params, _ = tune(name, d, all_idx, form, raw, weights)
    est = prototype(name, params)
    fit_estimator(est, make_x(d), d.y_c.to_numpy(float), d.w.to_numpy(float))
    return est, params


def _raw_mobo_axis(form_id):
    """Recover the 26 published MOBO coordinates encoded in ``form_id``."""
    parts = str(form_id).split("|")
    if parts[0] != "MOBO" or len(parts) != len(MDB.MOBO_COLS) + 1:
        raise ValueError("Not a MOBO formulation id: %s" % form_id)
    return np.asarray([float(v) for v in parts[1:]], float)


def candidate_pool(d, n=30000):
    rng = np.random.default_rng(SEED)
    forms = d[d.dataset.astype(str) == "MOBO"].groupby("form_id", sort=False).first().reset_index()
    base_raw = np.vstack([_raw_mobo_axis(v) for v in forms.form_id])

    # Half of the pool explores the whole observed convex hull.  The other half
    # is anchored near a formulation in the top observed cell-count quartile,
    # because the actual task is to propose good media rather than fill space.
    hi = d[F.eval_mask_of(d) & (d.dataset.astype(str) == "MOBO")]
    score = hi.groupby("form_id", sort=False).y_c.mean()
    threshold = float(score.quantile(0.75))
    top_ids = set(score[score >= threshold].index.astype(str))
    top_idx = np.array([i for i, key in enumerate(forms.form_id.astype(str)) if key in top_ids], int)
    if not len(top_idx):
        raise RuntimeError("No high-fidelity MOBO anchors available for candidate design")

    rows = []; recipes = []; ancestry = []
    for draw in range(n):
        ids = rng.choice(len(base_raw), 3, replace=False)
        if draw % 2 == 0:
            ids[0] = rng.choice(top_idx)
            while len(set(ids)) < 3:
                ids[1:] = rng.choice(len(base_raw), 2, replace=False)
            anchor_weight = rng.uniform(0.60, 0.90)
            lam = np.r_[anchor_weight, (1.0 - anchor_weight) * rng.dirichlet([0.7, 0.7])]
        else:
            lam = rng.dirichlet([0.7, 0.7, 0.7])
        raw_axis = lam @ base_raw[ids]
        mol = DM.decompose_mobo_row(dict(zip(MDB.MOBO_COLS, raw_axis)))
        mol["Gal"] = 0.0
        rows.append([mol[k] for k in FEATURES])
        recipes.append(raw_axis)
        ancestry.append({
            "parent_form_id_1": str(forms.iloc[ids[0]].form_id), "parent_weight_1": lam[0],
            "parent_form_id_2": str(forms.iloc[ids[1]].form_id), "parent_weight_2": lam[1],
            "parent_form_id_3": str(forms.iloc[ids[2]].form_id), "parent_weight_3": lam[2],
        })
    out = pd.DataFrame(np.vstack(rows), columns=FEATURES)
    out["dataset"] = "MOBO"
    recipe = pd.DataFrame(np.vstack(recipes), columns=["x_" + c for c in MDB.MOBO_COLS])
    for col in MDB.MOBO_COLS:
        recipe["conc_" + col] = recipe["x_" + col] * MDB.MOBO_MAX[col]
    return out, forms, pd.DataFrame(ancestry), recipe


def robust_scale(reference):
    x = make_x(reference)
    sd = np.std(x, axis=0); sd[sd < 1e-9] = 1.0
    return x, sd


def design_candidates(d, full_est, outer_models, oof_y, oof_p, oof_hi):
    pool, observed, ancestry, recipe = candidate_pool(d)
    xp = make_x(pool)
    fold_pred = np.vstack([m.predict(xp) for m in outer_models])
    point = full_est.predict(xp)
    spread = np.std(fold_pred, axis=0, ddof=1)
    conservative = np.quantile(fold_pred, 0.10, axis=0)
    mask = np.isfinite(oof_y) & np.isfinite(oof_p) & oof_hi
    q90 = float(np.quantile(np.abs(oof_y[mask] - oof_p[mask]), 0.90))
    xobs, sd = robust_scale(observed)
    # Calibrate a hard domain gate from the spacing among formulations that were
    # actually tested.  The previous implementation compared candidates with
    # other candidates and therefore did not define an experimental domain.
    dd_obs = np.sqrt(np.mean(((xobs[:, None, :] - xobs[None, :, :]) /
                              sd[None, None, :]) ** 2, axis=2))
    np.fill_diagonal(dd_obs, np.inf)
    observed_nn = dd_obs.min(axis=1)
    domain_threshold = float(np.quantile(observed_nn, 0.90))
    nearest = np.empty(len(pool), float)
    for start in range(0, len(pool), 1000):
        z = xp[start:start+1000]
        dd = np.sqrt(np.mean(((z[:, None, :] - xobs[None, :, :]) / sd[None, None, :]) ** 2,
                             axis=2))
        nearest[start:start+len(z)] = dd.min(axis=1)
    order = np.argsort(conservative)[::-1]
    chosen = []
    for idx in order:
        if nearest[idx] > domain_threshold or nearest[idx] < 1e-4:
            continue
        if chosen:
            sep = np.sqrt(np.mean(((xp[idx] - xp[chosen]) / sd) ** 2, axis=1)).min()
            if sep < 0.035:
                continue
        chosen.append(int(idx))
        if len(chosen) == 12:
            break
    c = pool.iloc[chosen].copy().reset_index(drop=True)
    c.insert(0, "candidate_id", [f"C{i:02d}" for i in range(1, len(c)+1)])
    c.insert(1, "predicted_standardized_growth", point[chosen])
    c.insert(2, "conservative_fold_prediction_q10", conservative[chosen])
    c.insert(3, "outer_model_sd", spread[chosen])
    c.insert(4, "empirical_lower_90", point[chosen] - q90)
    c.insert(5, "empirical_upper_90", point[chosen] + q90)
    c.insert(6, "nearest_observed_distance", nearest[chosen])
    c.insert(7, "domain_threshold_p90_observed_nn", domain_threshold)
    c.insert(8, "status", "serum_free_candidate_retrospectively_rank_validated_not_wetlab_tested")
    c = pd.concat([c,
                   recipe.iloc[chosen].reset_index(drop=True),
                   ancestry.iloc[chosen].reset_index(drop=True)], axis=1)
    return c, q90, domain_threshold


def make_figure(pred, candidates, result):
    names = list(result["models"])
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2))
    ax = axes[0]
    for name in names:
        q = pred[(pred.model == name) & pred.high_fidelity]
        ax.scatter(q.observed, q.predicted, s=24, alpha=.65, label=name)
    lo = min(pred.observed.min(), pred.predicted.min()); hi = max(pred.observed.max(), pred.predicted.max())
    ax.plot([lo, hi], [lo, hi], "--", color="#555", lw=1)
    ax.set(title="Unseen formulations: grouped 5-fold CV", xlabel="Observed", ylabel="Predicted")
    ax.legend(fontsize=8); ax.grid(alpha=.2)
    ax = axes[1]
    c = candidates.sort_values("predicted_standardized_growth")
    ax.errorbar(c.predicted_standardized_growth, c.candidate_id,
                xerr=[c.predicted_standardized_growth-c.empirical_lower_90,
                      c.empirical_upper_90-c.predicted_standardized_growth],
                fmt="o", color="#16817A", ecolor="#8BC6C0", capsize=3)
    ax.axvline(0, color="#777", lw=1)
    ax.set(title="New in-domain candidates (not wet-lab validated)",
           xlabel="Predicted standardized growth with empirical 90% error", ylabel="")
    ax.grid(axis="x", alpha=.2)
    fig.tight_layout(); fig.savefig(OUT_FIG, dpi=220, bbox_inches="tight"); plt.close(fig)


def main():
    started = time.time(); os.makedirs(OUT_DIR, exist_ok=True)
    # Candidate-family choice is based on the historical-only batch test, so a
    # champion build must never consume an old temporal JSON silently.  Run the
    # audit first; validate_future_batches imports this module for the shared
    # grids but does not call main(), so this does not recurse.
    temporal_script = os.path.join(ROOT, "validate_future_batches.py")
    subprocess.run([sys.executable, temporal_script], cwd=ROOT, check=True)
    temporal_path = os.path.join(ROOT, "validation_outputs", "future_batch_validation.json")
    with open(temporal_path, encoding="utf-8") as fh:
        temporal = json.load(fh)
    temporal_mobo = temporal["scenarios"]["MOBO_future_batches_campaign_only"]
    with contextlib.redirect_stdout(io.StringIO()):
        raw = RMF.build_dataset(); weights = F.derive_is_weights(raw, verbose=False)
        d = RMF.build_variant_dataset(raw, weights, "A_with_lowfid")
    result = {"meta": {"schema_version": 2, "completed": False,
                       "analysis": "new_formulation_champion_selection",
                       "runtime_versions": runtime_versions(),
                       "source_sha256": provenance_hashes(),
                       "rows": len(d), "formulations": int(d.form_id.nunique()),
                       "selection_unit": "whole formulation",
                       "scored_rows_high_fidelity": int(F.eval_mask_of(d).sum()),
                       "candidate_scope": "convex interpolation among observed MOBO formulations"},
              "models": {}, "distance_stress": {}}
    atomic_dump(result, OUT_JSON)
    frames = []; model_cache = {}
    for name in GRIDS:
        print("Validating", name, flush=True)
        cv, oy, op, oh, models = outer_cv(name, d, raw, weights)
        result["models"][name] = cv
        result["distance_stress"][name] = distance_stress(name, d, raw, weights)
        model_cache[name] = (oy, op, oh, models)
        frames.append(pd.DataFrame({"model": name, "observed": oy, "predicted": op,
                                    "high_fidelity": oh, "form_id": d.form_id.astype(str)}))
        atomic_dump(result, OUT_JSON)
    # Select by primary held-out R2; tie-break by Spearman rho.
    champion = max(result["models"], key=lambda n: (result["models"][n]["metrics_high_fidelity"]["R2"],
                                                     result["models"][n]["metrics_high_fidelity"]["rho"]))
    # The champion's own pooled R2 is selection-biased (the same held-out rows
    # picked the winner).  Report the nested estimate alongside it, always.
    result["nested_selection"] = nested_selection(result, model_cache, d)
    result["selection_bias_r2"] = (
        result["models"][champion]["metrics_high_fidelity"]["R2"]
        - result["nested_selection"]["metrics_high_fidelity"]["R2"])
    # Formula ranking and numerical prediction are different jobs.  Choose the
    # candidate model by the number of historical-only MOBO rounds in which
    # inner CV selected its family.  A tie is broken by pooled held-out R2 and
    # then Spearman rho; all three quantities are already in audited outputs.
    temporal_counts = Counter(rec["selected_model"] for rec in temporal_mobo["batches"])
    design_model = max(
        result["models"],
        key=lambda name: (
            temporal_counts.get(name, 0),
            result["models"][name]["metrics_high_fidelity"]["R2"],
            result["models"][name]["metrics_high_fidelity"]["rho"],
        ),
    )
    full_est, params = full_model(design_model, d, raw, weights)
    oy, op, oh, outer_models = model_cache[design_model]
    candidates, q90, domain_threshold = design_candidates(
        d, full_est, outer_models, oy, op, oh)
    pred = pd.concat(frames, ignore_index=True)
    pred.to_csv(OUT_PRED, index=False); candidates.to_csv(OUT_CAND, index=False)
    result["champion"] = champion
    result["candidate_design_model"] = design_model
    result["candidate_design_temporal_selection_counts"] = dict(temporal_counts)
    result["candidate_design_model_reason"] = (
        f"{design_model} was selected using historical data only in "
        f"{temporal_counts.get(design_model, 0)} of {temporal_mobo['n_test_batches']} MOBO "
        "future-batch rounds; family-count ties, if any, use pooled held-out R2 and then "
        "Spearman rho. The historical-only selection procedure chose a formulation at or "
        f"above the next-batch median at rate "
        f"{temporal_mobo['top1_at_or_above_median_rate']:.6g}."
    )
    result["candidate_design_model_full_fit_params"] = params
    result["candidate_design_feature_importance"] = {
        feature: float(value) for feature, value in
        sorted(zip(FEATURES, full_est.feature_importances_), key=lambda z: z[1], reverse=True)
    }
    result["empirical_absolute_error_q90"] = q90
    result["candidate_domain_threshold_p90_observed_nn"] = domain_threshold
    result["candidate_count"] = len(candidates)
    result["claim_boundary"] = (
        "Candidates are serum-free computational hypotheses inside the observed MOBO convex "
        "composition space. Retrospective future-batch validation supports ranking them as "
        "likely upper-half formulations, not predicting exact cell yield or claiming a wet-lab "
        "improvement over the best observed medium.")
    result["meta"]["seconds"] = time.time()-started; result["meta"]["completed"] = True
    result["outputs"] = {"predictions": OUT_PRED, "candidates": OUT_CAND, "figure": OUT_FIG}
    make_figure(pred, candidates, result)
    result["output_sha256"] = {
        os.path.relpath(path, ROOT).replace("\\", "/"): sha256_file(path)
        for path in (OUT_PRED, OUT_CAND, OUT_FIG)
    }
    atomic_dump(result, OUT_JSON)
    print("Prediction champion:", champion,
          "| pooled R2 %.4f" % result["models"][champion]["metrics_high_fidelity"]["R2"],
          "| nested-selection R2 %.4f" % result["nested_selection"]["metrics_high_fidelity"]["R2"],
          "| selection bias %+.4f" % result["selection_bias_r2"],
          "| candidate design model:", design_model)
    print("Completed ->", OUT_JSON)


if __name__ == "__main__":
    main()
