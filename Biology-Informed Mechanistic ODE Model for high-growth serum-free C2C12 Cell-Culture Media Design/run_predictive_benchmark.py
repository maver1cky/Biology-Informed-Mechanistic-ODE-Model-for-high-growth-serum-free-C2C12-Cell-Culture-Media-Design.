# -*- coding: utf-8 -*-
"""run_predictive_benchmark.py - Block 1.8 fair held-out benchmark.

Puts the mechanistic model and every data-driven comparator on the SAME grouped
folds, the SAME 64 scored cell-count rows and the SAME fold-local target
standardisation, then asks whether the differences between them are larger than
the variability of the protocol that produced them.

Why this script exists
----------------------
`build_formula_champion.py` already benchmarks four tree ensembles.  This file
adds a nested-CV linear baseline and a constant baseline.  A Gaussian process
can be requested only as an explicitly unweighted diagnostic: sklearn's GPR
does not accept sample weights, so including it in the formal table would give
it a different observation model from every other competitor.

`provenance/benchmark_baselines.py` contains correct code for exactly this, but
it imports the retired driver `provenance/run_mouse_fit.py` and its output
directory does not exist.  This is that analysis, rebuilt on the current data
layer and on the post-correction protocol.

The mechanistic row is NOT refitted here.  It is read from the stored
out-of-fold predictions of the primary fit, and the folds are re-derived and
checked against the fold column of that file, so the comparison is paired
row-by-row.

    python run_predictive_benchmark.py                 # full run
    FIT_BENCH_REPEATS=5 python run_predictive_benchmark.py   # quicker
"""
from __future__ import annotations
import contextlib, hashlib, io, json, os, platform, sys, time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from core import formula_data as FD, fitting as F, ode_model as M

OUT_DIR = os.path.join(ROOT, "benchmark_outputs")
_OUTPUT_TAG = os.environ.get("FIT_BENCH_OUTPUT_TAG", "").strip()
_SUFFIX = ("_" + _OUTPUT_TAG) if _OUTPUT_TAG else ""
OUT = os.path.join(OUT_DIR, "predictive_benchmark%s.json" % _SUFFIX)
PRED_OUT = os.path.join(OUT_DIR, "predictive_benchmark_predictions%s.csv" % _SUFFIX)
_ODE_TAG = os.environ.get("FIT_ODE_OUTPUT_TAG", "keepzeros_dbase").strip()
ODE_OOF = os.path.join(ROOT, "canonical_inputs", "mouse_oof_predictions_%s.csv" % _ODE_TAG)
ODE_FIT = os.path.join(ROOT, "canonical_inputs", "mouse_ode_fit_%s.json" % _ODE_TAG)
ODE_KEY = "A_with_lowfid|mu_base=False"

FEATURES = list(M.REQUIRED_CHANNELS)
PRIMARY_K = 5
KS = tuple(int(v) for v in os.environ.get("FIT_BENCH_KS", "2,3,4,5").split(","))
REPEATS = int(os.environ.get("FIT_BENCH_REPEATS", "25"))
NBOOT = int(os.environ.get("FIT_BENCH_NBOOT", "5000"))
SEED = 0
RIDGE_ALPHAS = np.logspace(-3, 4, 40)


# ---------------------------------------------------------------- utilities
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_dump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False, default=float)
    os.replace(tmp, path)


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    resid = y - p
    return {"R2": float(F.r2_score(y, p)),
            "rho": float(stats.spearmanr(p, y).statistic),
            "RMSE": float(np.sqrt(np.mean(resid ** 2))),
            "MAE": float(np.mean(np.abs(resid))),
            "n": int(len(y))}


def random_group_folds(groups, k, seed):
    """Assign whole formulations to folds at random, balanced by count."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    order = rng.permutation(len(uniq))
    assign = {uniq[j]: int(i % k) for i, j in enumerate(order)}
    lab = np.array([assign[g] for g in groups])
    return [(np.flatnonzero(lab != f), np.flatnonzero(lab == f)) for f in range(k)]


# ---------------------------------------------------------------- models
def make_models(include_unweighted_gp=False):
    """Every comparator sees exactly the channels the ODE sees, log1p-scaled.

    The assay-group label is deliberately NOT a feature.  y_c is already
    standardised inside each (dataset, information-source) group, and letting a
    tree split on a group label would give the comparators a per-group nonlinear
    correction where the ODE only gets a per-group affine one.
    """
    models = {
        "Dummy": DummyRegressor(strategy="mean"),
        "Ridge": None,  # alpha selected per outer fold by inner grouped CV
        "RandomForest": RandomForestRegressor(
            n_estimators=500, min_samples_leaf=2, random_state=SEED, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=400, max_depth=3, learning_rate=0.05, subsample=0.8,
            random_state=SEED),
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=500, min_samples_leaf=1, random_state=SEED, n_jobs=-1),
    }
    # sklearn's GaussianProcessRegressor has no sample_weight interface.  It may
    # be requested as an explicitly unweighted diagnostic, but it is excluded
    # from the formal comparator set so every reported competitor uses the same
    # fold-local reliability weights as the mechanistic ODE.
    if include_unweighted_gp:
        models["GaussianProcess_unweighted_diagnostic"] = make_pipeline(
            StandardScaler(),
            GaussianProcessRegressor(
                kernel=ConstantKernel(1.0) * RBF(np.sqrt(len(FEATURES)))
                + WhiteKernel(0.5), normalize_y=True, alpha=1e-8,
                random_state=SEED))
    return models


def make_x(frame):
    return np.log1p(np.maximum(frame[FEATURES].to_numpy(float), 0.0))


def _final(est):
    return est.steps[-1][1] if hasattr(est, "steps") else est


def _fit(est, X, y, w):
    import inspect
    if "sample_weight" not in inspect.signature(_final(est).fit).parameters:
        est.fit(X, y)
        return False
    if hasattr(est, "steps"):
        est.fit(X, y, **{est.steps[-1][0] + "__sample_weight": w})
    else:
        est.fit(X, y, sample_weight=w)
    return True


def ridge_alpha(X, form, outer_tr, rebuild):
    groups = form[outer_tr]
    n_grp = len(np.unique(groups))
    inner = list(GroupKFold(n_splits=min(3, max(2, n_grp))).split(outer_tr, groups=groups))
    losses = np.zeros(len(RIDGE_ALPHAS), float)
    for ai, alpha in enumerate(RIDGE_ALPHAS):
        ls = []
        for itr_rel, iva_rel in inner:
            itr, iva = outer_tr[itr_rel], outer_tr[iva_rel]
            fd = rebuild(set(form[itr]))
            y, w = fd.y_c.to_numpy(float), fd.w.to_numpy(float)
            est = make_pipeline(StandardScaler(), Ridge(alpha=float(alpha)))
            _fit(est, X[itr], y[itr], w[itr])
            ls.append(float(np.average((est.predict(X[iva]) - y[iva]) ** 2,
                                       weights=w[iva])))
        losses[ai] = float(np.mean(ls))
    return float(RIDGE_ALPHAS[int(np.argmin(losses))])


# ---------------------------------------------------------------- one protocol
def run_folds(d, X, form, rebuild, folds, models, want_affine_probe=False):
    """Out-of-fold predictions for every comparator over one fold partition."""
    out = {}
    for name, proto in models.items():
        oof = np.full(len(d), np.nan)
        oof_aff = np.full(len(d), np.nan)
        oof_y = np.full(len(d), np.nan)
        fold_of = np.full(len(d), -1, int)
        alphas = []
        for fi, (tr, te) in enumerate(folds, 1):
            fd = rebuild(set(form[tr]))
            assert np.array_equal(fd.form_id.to_numpy(), form), "rebuild reordered rows"
            y, w = fd.y_c.to_numpy(float), fd.w.to_numpy(float)
            grp = fd.affine_group.to_numpy()
            if name == "Ridge":
                a = ridge_alpha(X, form, tr, rebuild)
                alphas.append(a)
                est = make_pipeline(StandardScaler(), Ridge(alpha=a))
            else:
                est = clone(proto)
            _fit(est, X[tr], y[tr], w[tr])
            p_tr, p_te = est.predict(X[tr]), est.predict(X[te])
            oof[te], oof_y[te], fold_of[te] = p_te, y[te], fi
            if want_affine_probe:
                co = F.solve_affine(p_tr, y[tr], w[tr], grp[tr])
                oof_aff[te] = F.apply_affine(p_te, grp[te], co)
        out[name] = {"oof": oof, "oof_affine": oof_aff, "y": oof_y,
                     "fold": fold_of, "ridge_alphas": alphas}
    return out


def score_block(res, hi):
    """Pooled and per-fold metrics on the scored rows only."""
    blk = {}
    for name, r in res.items():
        m = hi & np.isfinite(r["oof"]) & np.isfinite(r["y"])
        e = metrics(r["y"][m], r["oof"][m])
        fr2, frho = [], []
        for fi in np.unique(r["fold"][m]):
            sel = m & (r["fold"] == fi)
            if sel.sum() >= 3:
                fr2.append(F.r2_score(r["y"][sel], r["oof"][sel]))
                frho.append(float(stats.spearmanr(r["oof"][sel], r["y"][sel]).statistic))
        e.update({"R2_fold_mean": float(np.mean(fr2)) if fr2 else np.nan,
                  "R2_fold_sd": float(np.std(fr2)) if fr2 else np.nan,
                  "rho_fold_mean": float(np.mean(frho)) if frho else np.nan,
                  "rho_fold_sd": float(np.std(frho)) if frho else np.nan,
                  "n_folds_scored": len(fr2)})
        if np.isfinite(r["oof_affine"]).any():
            ma = hi & np.isfinite(r["oof_affine"])
            e["R2_with_train_affine"] = float(F.r2_score(r["y"][ma], r["oof_affine"][ma]))
        if r["ridge_alphas"]:
            e["ridge_alpha_by_fold"] = [float(a) for a in r["ridge_alphas"]]
        blk[name] = e
    return blk


# ---------------------------------------------------------------- main
def main():
    started = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    with contextlib.redirect_stdout(io.StringIO()):
        raw = FD.build_dataset(drop_failed_zeros=False)
        W = F.derive_is_weights(raw, verbose=False)
        d = FD.build_variant_dataset(raw, W, "A_with_lowfid")
    rebuild = lambda ids: FD.build_training_conditioned_dataset(
        raw, "A_with_lowfid", ids)
    form = d.form_id.to_numpy()
    X = make_x(d)
    hi = F.eval_mask_of(d)
    include_unweighted_gp = os.environ.get("FIT_INCLUDE_UNWEIGHTED_GP", "0") == "1"
    models = make_models(include_unweighted_gp=include_unweighted_gp)

    res = {"meta": {
        "schema_version": 1, "analysis": "predictive_benchmark", "completed": False,
        "protocol": "keep_zeros + d_base, variant A_with_lowfid",
        "n_rows": int(len(d)), "n_formulations": int(d.form_id.nunique()),
        "n_scored": int(hi.sum()), "features": FEATURES,
        "fold_local_information_source_weights": True,
        "assay_group_feature": False, "primary_k": PRIMARY_K, "ks": list(KS),
        "formal_comparators_use_sample_weight": True,
        "gaussian_process_included": bool(include_unweighted_gp),
        "gaussian_process_role": (
            "unweighted exploratory diagnostic only" if include_unweighted_gp
            else "excluded because sklearn GaussianProcessRegressor does not accept sample_weight"),
        "repeats": REPEATS, "n_bootstrap": NBOOT, "seed": SEED,
        "environment": {"python": platform.python_version(),
                        "numpy": np.__version__, "pandas": pd.__version__,
                        "platform": platform.platform()},
        "source_sha256": {
            os.path.relpath(p, ROOT).replace("\\", "/"): sha256_file(p)
            for p in (os.path.join(ROOT, "run_predictive_benchmark.py"),
                      os.path.join(ROOT, "core", "ode_model.py"),
                      os.path.join(ROOT, "core", "fitting.py"),
                      os.path.join(ROOT, "core", "formula_data.py"),
                      os.path.join(ROOT, "core", "data_mouse.py"),
                      ODE_OOF, ODE_FIT)}},
        "paired_primary": {}, "by_k": {}, "repeated_cv": {}, "paired_tests": {}}
    atomic_dump(res, OUT)

    # ---- 1. the exact folds the stored ODE fit used ------------------------
    ode = pd.read_csv(ODE_OOF)
    key_d = d.form_id.astype(str) + "|" + d.dataset.astype(str) + "|" + d.IS.astype(str)
    key_o = ode.form_id.astype(str) + "|" + ode.dataset.astype(str) + "|" + ode.IS.astype(str)
    assert list(key_d) == list(key_o), "stored OOF rows do not align with the current table"
    folds_primary = list(GroupKFold(n_splits=PRIMARY_K).split(d, groups=form))
    fold_of = np.full(len(d), -1, int)
    for fi, (_tr, te) in enumerate(folds_primary, 1):
        fold_of[te] = fi
    same = bool(np.array_equal(fold_of, ode.fold.to_numpy()))
    res["meta"]["folds_match_stored_ode_run"] = same
    assert same, "re-derived GroupKFold does not reproduce the stored ODE fold column"
    print("folds re-derived and matched against the stored ODE run: OK")

    # ---- 2. comparators on those folds ------------------------------------
    print("running comparators on the primary k=%d folds ..." % PRIMARY_K)
    r_primary = run_folds(d, X, form, rebuild, folds_primary, models,
                          want_affine_probe=True)
    block = score_block(r_primary, hi)

    # the mechanistic rows, read not refitted
    y_true = ode.y_obs.to_numpy(float)
    for label, col in (("MechanisticODE", "y_pred"),
                       ("MechanisticODE_unfitted_X0", "y_start_pred")):
        p = ode[col].to_numpy(float)
        m = hi & np.isfinite(p)
        e = metrics(y_true[m], p[m])
        fr2, frho = [], []
        for fi in np.unique(ode.fold.to_numpy()[m]):
            sel = m & (ode.fold.to_numpy() == fi)
            if sel.sum() >= 3:
                fr2.append(F.r2_score(y_true[sel], p[sel]))
                frho.append(float(stats.spearmanr(p[sel], y_true[sel]).statistic))
        e.update({"R2_fold_mean": float(np.mean(fr2)), "R2_fold_sd": float(np.std(fr2)),
                  "rho_fold_mean": float(np.mean(frho)), "rho_fold_sd": float(np.std(frho)),
                  "n_folds_scored": len(fr2), "source": "stored OOF, not refitted"})
        block[label] = e
    res["paired_primary"] = block
    atomic_dump(res, OUT)

    # ---- 3. paired bootstrap over the scored rows -------------------------
    # Two variants, because the observation models are not symmetric.
    #   raw            : comparators predict y_c directly; the ODE gets the
    #                    train-fitted per-group affine it structurally needs to
    #                    map a physical N(72)/N0 onto a z-scored target.
    #   affine_matched : every comparator ALSO gets that same train-fitted
    #                    affine.  This removes the asymmetry and is the fairer
    #                    comparison, even though it favours the comparators.
    print("paired bootstrap over the %d scored rows (%d draws) ..." % (hi.sum(), NBOOT))
    idx = np.flatnonzero(hi)
    ref = ode.y_pred.to_numpy(float)
    rng = np.random.default_rng(SEED)
    boots = rng.integers(0, len(idx), size=(NBOOT, len(idx)))

    def paired_block(preds):
        blk = {}
        for name, p in preds.items():
            dr2 = np.empty(NBOOT)
            drho = np.empty(NBOOT)
            for b in range(NBOOT):
                take = idx[boots[b]]
                yy = y_true[take]
                if np.ptp(yy) < 1e-12:
                    dr2[b] = drho[b] = np.nan
                    continue
                dr2[b] = F.r2_score(yy, p[take]) - F.r2_score(yy, ref[take])
                drho[b] = (stats.spearmanr(p[take], yy).statistic
                           - stats.spearmanr(ref[take], yy).statistic)
            obs_r2 = F.r2_score(y_true[idx], p[idx]) - F.r2_score(y_true[idx], ref[idx])
            obs_rho = (stats.spearmanr(p[idx], y_true[idx]).statistic
                       - stats.spearmanr(ref[idx], y_true[idx]).statistic)
            blk[name] = {
                "delta_R2_vs_ODE": float(obs_r2),
                "delta_R2_CI95": [float(np.nanpercentile(dr2, 2.5)),
                                  float(np.nanpercentile(dr2, 97.5))],
                "delta_R2_p_two_sided": float(2 * min(np.nanmean(dr2 <= 0),
                                                      np.nanmean(dr2 >= 0))),
                "delta_rho_vs_ODE": float(obs_rho),
                "delta_rho_CI95": [float(np.nanpercentile(drho, 2.5)),
                                   float(np.nanpercentile(drho, 97.5))],
                "delta_rho_p_two_sided": float(2 * min(np.nanmean(drho <= 0),
                                                       np.nanmean(drho >= 0)))}
        return blk

    preds_raw = {n: r["oof"] for n, r in r_primary.items()}
    preds_raw["MechanisticODE_unfitted_X0"] = ode.y_start_pred.to_numpy(float)
    preds_aff = {n: r["oof_affine"] for n, r in r_primary.items()
                 if np.isfinite(r["oof_affine"]).any()}
    preds_aff["MechanisticODE_unfitted_X0"] = ode.y_start_pred.to_numpy(float)
    paired = paired_block(preds_raw)
    paired_aff = paired_block(preds_aff)
    res["paired_tests"] = {
        "reference": "MechanisticODE (stored OOF of the primary fit)",
        "resampling_unit": "scored row (one per formulation, so also formulation)",
        "note": ("Paired over identical folds and identical rows. A confidence "
                 "interval that contains 0 means this dataset cannot separate the "
                 "two models on this metric."),
        "models": paired,
        "models_affine_matched": paired_aff,
        "affine_note": ("affine_matched applies the same train-fold-fitted, "
                        "per-affine-group shared-slope calibration to the "
                        "comparators that the ODE requires. It is the symmetric "
                        "comparison and it helps the comparators; both are "
                        "reported so the choice cannot flatter the ODE.")}
    atomic_dump(res, OUT)

    # ---- 4. sensitivity to k ----------------------------------------------
    for k in KS:
        if k == PRIMARY_K:
            res["by_k"][str(k)] = {n: {"R2": v["R2"], "rho": v["rho"]}
                                   for n, v in block.items()}
            continue
        print("k = %d ..." % k)
        fk = list(GroupKFold(n_splits=k).split(d, groups=form))
        rk = run_folds(d, X, form, rebuild, fk, models)
        bk = score_block(rk, hi)
        ck = ODE_KEY
        with open(ODE_FIT, encoding="utf-8") as fh:
            oj = json.load(fh)
        bk["MechanisticODE"] = {"R2": oj["cv"][ck][str(k)]["R2_hi"],
                                "rho": oj["cv"][ck][str(k)]["rho_hi"],
                                "source": "stored ODE cv block"}
        res["by_k"][str(k)] = {n: {"R2": v["R2"], "rho": v["rho"]} for n, v in bk.items()}
        atomic_dump(res, OUT)

    # ---- 5. repeated randomised grouped CV --------------------------------
    print("repeated grouped CV: %d repeats at k=%d (comparators only) ..."
          % (REPEATS, PRIMARY_K))
    rep = {n: {"R2": [], "rho": []} for n in models}
    for rp in range(REPEATS):
        fr = random_group_folds(form, PRIMARY_K, seed=1000 + rp)
        rr = run_folds(d, X, form, rebuild, fr, models)
        bb = score_block(rr, hi)
        for n in models:
            rep[n]["R2"].append(bb[n]["R2"])
            rep[n]["rho"].append(bb[n]["rho"])
        print("   repeat %d/%d done" % (rp + 1, REPEATS))
    res["repeated_cv"] = {
        "note": ("Formulations are re-assigned to folds at random each repeat. "
                 "The mechanistic model cannot be included: each repeat would "
                 "need a full differential-evolution refit. The spread here is "
                 "therefore the spread of the PROTOCOL, and it is the yardstick "
                 "against which the fixed-fold differences must be judged."),
        "repeats": REPEATS,
        "models": {n: {"R2_mean": float(np.mean(v["R2"])),
                       "R2_sd": float(np.std(v["R2"], ddof=1)),
                       "R2_min": float(np.min(v["R2"])), "R2_max": float(np.max(v["R2"])),
                       "rho_mean": float(np.mean(v["rho"])),
                       "rho_sd": float(np.std(v["rho"], ddof=1)),
                       "R2_all": [float(x) for x in v["R2"]],
                       "rho_all": [float(x) for x in v["rho"]]}
                   for n, v in rep.items()}}

    # ---- 6. row-level predictions for figures -----------------------------
    tab = pd.DataFrame({
        "form_id": d.form_id.astype(str), "dataset": d.dataset.astype(str),
        "IS": d.IS.astype(str), "affine_group": d.affine_group.astype(str),
        "scored": hi, "fold": fold_of, "y_obs": ode.y_obs.to_numpy(float),
        "MechanisticODE": ode.y_pred.to_numpy(float),
        "MechanisticODE_unfitted_X0": ode.y_start_pred.to_numpy(float),
        "FBS": d["FBS"].to_numpy(float) if "FBS" in d.columns else np.nan})
    for n, r in r_primary.items():
        tab[n] = r["oof"]
    tab.to_csv(PRED_OUT, index=False, encoding="utf-8")
    res["meta"]["predictions_csv"] = os.path.relpath(PRED_OUT, ROOT).replace("\\", "/")
    res["meta"]["predictions_sha256"] = sha256_file(PRED_OUT)
    res["meta"]["seconds"] = time.time() - started
    res["meta"]["completed"] = True
    atomic_dump(res, OUT)

    # ---- report -----------------------------------------------------------
    print()
    print("=" * 96)
    print("Held-out benchmark on %d scored cell counts, grouped by formulation, k=%d"
          % (hi.sum(), PRIMARY_K))
    print("=" * 96)
    print("%-28s %8s %8s %8s %8s %10s %10s" %
          ("model", "R2", "rho", "RMSE", "MAE", "R2 fold SD", "rho foldSD"))
    order = sorted(block, key=lambda n: -block[n]["R2"])
    for n in order:
        v = block[n]
        print("%-28s %8.3f %8.3f %8.3f %8.3f %10.3f %10.3f" %
              (n, v["R2"], v["rho"], v["RMSE"], v["MAE"],
               v["R2_fold_sd"], v["rho_fold_sd"]))
    for tag, blk in (("raw comparator predictions", paired),
                     ("comparators given the same train-fitted affine", paired_aff)):
        print()
        print("Paired against the mechanistic model (%s)" % tag)
        print("%-28s %8s %-20s %8s %-20s" %
              ("model", "dR2", "95% CI", "d rho", "95% CI"))
        for n in order:
            if n not in blk:
                continue
            v = blk[n]
            print("%-28s %+8.3f [%+.3f, %+.3f] %+8.3f [%+.3f, %+.3f]" %
                  (n, v["delta_R2_vs_ODE"], v["delta_R2_CI95"][0], v["delta_R2_CI95"][1],
                   v["delta_rho_vs_ODE"], v["delta_rho_CI95"][0], v["delta_rho_CI95"][1]))
    print()
    print("Protocol spread over %d randomised grouped-CV repeats (comparators only)"
          % REPEATS)
    print("%-28s %10s %10s %10s" % ("model", "R2 mean", "R2 sd", "R2 range"))
    for n, v in res["repeated_cv"]["models"].items():
        print("%-28s %10.3f %10.3f  %.3f..%.3f" %
              (n, v["R2_mean"], v["R2_sd"], v["R2_min"], v["R2_max"]))
    print()
    print("-> %s" % OUT)
    print("-> %s" % PRED_OUT)
    print("elapsed %.0f s" % res["meta"]["seconds"])


if __name__ == "__main__":
    main()
