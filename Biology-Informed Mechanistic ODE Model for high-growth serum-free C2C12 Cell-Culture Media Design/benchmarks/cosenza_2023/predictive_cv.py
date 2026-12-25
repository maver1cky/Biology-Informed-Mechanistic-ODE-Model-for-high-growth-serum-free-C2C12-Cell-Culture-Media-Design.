# -*- coding: utf-8 -*-
"""Cosenza's multi-information-source GP inside the project's own grouped CV (Q1).

The project's predictive benchmark (``run_predictive_benchmark.py``) compares the
ODE with weighted tree ensembles but **excludes any Gaussian process**, because
sklearn's GPR takes no sample weights.  The GP that actually ran both Cosenza
campaigns needs no sample weights - it models every assay jointly through its
multi-information-source kernel - so it can be put on exactly the same footing:

* the same five folds (read from the stored prediction file, whole formulations)
* the same 64 scored rows (cell counts, IS 0 / merged IS 0+1)
* the same target: per-(campaign, assay) z-score with training-fold statistics
* one GP per campaign on that campaign's own design coordinates (MOBO 26-d,
  DBO 14-d), fitted only on the training formulations' rows of every assay

A GP prediction for a scored row is its posterior mean at IS 0 (and IS 1), turned
into the same per-assay z with training statistics, and averaged exactly as
``core.data_mouse.finalize`` merges IS 0 and IS 1.

    .venv/Scripts/python.exe -m benchmarks.cosenza_2023.predictive_cv
"""
# ไฟล์นี้ตอบคำถามเดียว: โมเดลไหนทายค่าได้แม่นที่สุด (ไม่ใช่เลือกการทดลองเก่งที่สุด คนละเรื่อง)
#
# ทำไมต้องมีไฟล์นี้แยกออกมา
#   ตัวเทียบเดิมของโปรเจกต์ (run_predictive_benchmark.py) ไม่มี GP อยู่ในรายการ
#   เพราะ GP ของ sklearn รับน้ำหนักตัวอย่างไม่ได้ แต่ GP ที่ Cosenza ใช้จริงไม่ต้องใช้น้ำหนัก
#   มันจัดการหลายวิธีวัดพร้อมกันได้ในตัวเอง เลยเอามาวางบนสนามเดียวกันได้
#   ถ้าไม่ทำอันนี้ จะไม่มีวันรู้ว่าโมเดลของโปรเจกต์นี้สู้ของเขาได้ไหม
#
# ผลที่ได้คือ GP ของ Cosenza แม่นที่สุด (R2 0.603) ODE ของโปรเจกต์นี้ได้ 0.569
# ต่างกันไม่ถึงขั้นมีนัยสำคัญ แต่ก็ไม่ได้แปลว่าชนะ
#
# ข้อควรระวังสองอย่าง
#   1 ให้คะแนนแค่ 64 แถวที่มีการนับเซลล์ ซึ่งเป็นสูตรที่อัลกอริทึมคัดมาแล้วว่าน่าจะดี
#     ไม่ใช่สูตรสุ่ม ตัวเลขทุกตัวในไฟล์นี้จึงเป็นของ "กลุ่มหัวกะทิ" ไม่ใช่ของทั้งกอง
#   2 แบ่ง fold โดยยกทั้งสูตรออก (ไม่ใช่ยกบางแถว) และอ่าน fold จากไฟล์เดิม
#     เพื่อให้ทุกโมเดลเจอ fold เดียวกันเป๊ะ ถ้าแบ่งใหม่เองจะเทียบกันไม่ได้
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

# บังคับให้ไลบรารีคณิตศาสตร์ใช้เธรดเดียว เพราะแยกงานเป็นโปรเซสเองอยู่แล้ว 10 ตัว
# ถ้าไม่ล็อกตรงนี้ แต่ละโปรเซสจะแย่งกันเปิดเธรดจนช้ากว่าเดิม ต้องตั้งก่อน import numpy ด้วย
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from scipy import stats

from benchmarks.common import pool as P

STORED = os.path.join(P.ROOT, "benchmark_outputs",
                      "predictive_benchmark_predictions_corrected_foldweights.csv")
OUT = os.path.join(P.ROOT, "results", "predictive_cv_cosenza")
N_RESTARTS = 20
N_BOOT = 10_000


def _campaign_data(campaign):
    from core import data_mouse as DM
    if campaign == "MOBO":
        X, Yrep = P.read_raw_mobo()
        d = 26
        keys = np.asarray(DM._formulation_key(X[:, :d], "MOBO")).astype(str)
        return X, Yrep, None, keys, d
    X = np.loadtxt(os.path.join(P.GRAD, "DBO_Data", "BO_data.txt"))
    Y = np.loadtxt(os.path.join(P.GRAD, "DBO_Data", "BO_outputs.txt"))
    d = X.shape[1] - 1
    keys = np.asarray(DM._formulation_key(X[:, :d], "DBO")).astype(str)
    return X, None, Y, keys, d


def run_fold(campaign, fold, seed):
    import torch
    torch.set_num_threads(1)
    from botorch.models import SingleTaskGP
    from gpytorch.constraints import Positive
    from gpytorch.likelihoods import FixedNoiseGaussianLikelihood
    from gpytorch.means import ConstantMean
    from gpytorch.priors import GammaPrior
    from benchmarks.cosenza_2023 import miso_gp as G

    # อ่านว่า fold นี้กันสูตรไหนไว้ จากไฟล์คำทำนายเดิม ไม่ได้แบ่งใหม่
    stored = pd.read_csv(STORED)
    test_forms = set(stored.loc[stored.fold == fold, "form_id"].astype(str))
    X, Yrep, Ymv, keys, d = _campaign_data(campaign)
    # ยกทั้งสูตรออก ทุกแถวของสูตรนั้นหายไปจากฝั่งเทรนหมด ไม่ใช่แค่แถวที่จะเอาไปให้คะแนน
    train = ~np.isin(keys, list(test_forms))
    if Yrep is not None:
        ok = np.isfinite(Yrep).any(axis=1)
        train &= ok
        y, v, _, _ = G.cosenza_standardise(Yrep[train])
    else:
        m, s = Ymv[train, 0].mean(), Ymv[train, 0].std(ddof=1)
        y = (Ymv[train, 0] - m) / s
        v = np.maximum(Ymv[train, 1] / s ** 2, G.MIN_VAR)
    Xt = torch.as_tensor(X[train], dtype=G.DTYPE)
    lik = FixedNoiseGaussianLikelihood(
        noise=torch.as_tensor(v, dtype=G.DTYPE), learn_additional_noise=True,
        noise_prior=GammaPrior(torch.tensor(1.1, dtype=G.DTYPE), torch.tensor(0.05, dtype=G.DTYPE)),
        noise_constraint=Positive())
    model = SingleTaskGP(Xt, torch.as_tensor(y, dtype=G.DTYPE).reshape(-1, 1), likelihood=lik,
                         covar_module=G.MultiISARDKernel(G.NUM_IS, d), mean_module=ConstantMean(),
                         outcome_transform=None).to(G.DTYPE)
    t0 = time.time()
    info = G.fit_multistart(model, n_restarts=N_RESTARTS, seed=seed, select="best")

    # per-assay z statistics from the training rows (same as finalize(yc_train_ids=...))
    # ค่าเฉลี่ยกับส่วนเบี่ยงเบนสำหรับทำ z ต้องคิดจาก "ฝั่งเทรนเท่านั้น"
    # ถ้าคิดจากข้อมูลทั้งหมด ข้อมูลฝั่งทดสอบจะรั่วเข้ามา แล้วคะแนนจะดีเกินจริงโดยไม่มีใครรู้
    is_tr = X[train, -1].round().astype(int)
    zstat = {k: (float(y[is_tr == k].mean()), float(y[is_tr == k].std(ddof=1)))
             for k in (0, 1) if (is_tr == k).sum() >= 2}
    scored = stored[(stored.dataset == campaign) & (stored.fold == fold) & stored.scored]
    rows = []
    for _, r in scored.iterrows():
        j = int(np.flatnonzero(keys == str(r.form_id))[0])
        levels = [0, 1] if str(r.IS) == "0+1" else [int(r.IS)]
        zs = []
        for lev in levels:
            x = torch.as_tensor(np.hstack([X[j, :d], [lev]]).reshape(1, -1), dtype=G.DTYPE)
            with torch.no_grad():
                mu = float(model.posterior(x).mean.squeeze())
            m, s = zstat[lev]
            zs.append((mu - m) / s)
        rows.append(dict(form_id=r.form_id, dataset=campaign, fold=int(fold), IS=r.IS,
                         y_obs=float(r.y_obs), CosenzaMisoGP=float(np.mean(zs))))
    return rows, dict(campaign=campaign, fold=int(fold), seconds=round(time.time() - t0, 1),
                      n_train_rows=int(train.sum()), **{k: info[k] for k in ("n_ok", "picked_loss")})


def r2(y, f):
    return float(1 - np.sum((y - f) ** 2) / np.sum((y - np.mean(y)) ** 2))


def main():
    os.makedirs(OUT, exist_ok=True)
    jobs = [(c, f, 4242 + 10 * f + (0 if c == "MOBO" else 1)) for c in ("MOBO", "DBO")
            for f in range(1, 6)]
    rows, diags = [], []
    with ProcessPoolExecutor(max_workers=len(jobs)) as ex:
        for rr, dg in ex.map(run_fold, *zip(*jobs)):
            rows += rr
            diags.append(dg)
            print(dg, flush=True)
    gp = pd.DataFrame(rows)
    stored = pd.read_csv(STORED)
    s = stored[stored.scored].merge(gp[["form_id", "CosenzaMisoGP"]], on="form_id", how="left")
    if s.CosenzaMisoGP.isna().any():
        raise RuntimeError("missing GP predictions for %d rows" % s.CosenzaMisoGP.isna().sum())
    s.to_csv(os.path.join(OUT, "predictions_64_scored_rows.csv"), index=False)

    models = ["MechanisticODE", "ExtraTrees", "RandomForest", "GradientBoosting", "Ridge",
              "CosenzaMisoGP", "Dummy"]
    res = {"meta": {"analysis": "cosenza_misogp_in_grouped_cv", "n_scored": int(len(s)),
                    "folds": "identical to predictive_benchmark_corrected_foldweights",
                    "n_restarts": N_RESTARTS, "fits": diags,
                    "note": ("whole formulations held out: the GP cannot use a test "
                             "formulation's own cheap assays, exactly like every other model")},
           "pooled": {}, "by_campaign": {}, "paired_vs_ode": {}, "paired_vs_extratrees": {}}
    for m in models:
        res["pooled"][m] = {"R2": r2(s.y_obs, s[m]),
                            "rho": float(stats.spearmanr(s.y_obs, s[m]).statistic)}
        res["by_campaign"][m] = {c: {"R2": r2(g.y_obs, g[m]),
                                     "rho": float(stats.spearmanr(g.y_obs, g[m]).statistic),
                                     "n": int(len(g))} for c, g in s.groupby("dataset")}
    rng = np.random.default_rng(20261024)
    idx = rng.integers(0, len(s), size=(N_BOOT, len(s)))
    y = s.y_obs.to_numpy()
    for ref, key in (("MechanisticODE", "paired_vs_ode"), ("ExtraTrees", "paired_vs_extratrees")):
        for m in models:
            if m == ref:
                continue
            a, b = s[m].to_numpy(), s[ref].to_numpy()
            # bootstrap บน "ผลต่างของ R2" ไม่ใช่เทียบ R2 สองตัวที่คำนวณแยกกัน
            # เพราะสองโมเดลทายบนแถวชุดเดียวกัน ความต่างจึงจับคู่กันอยู่แล้ว
            dr = np.array([r2(y[t], a[t]) - r2(y[t], b[t]) for t in idx])
            res[key][m] = {"delta_R2": r2(y, a) - r2(y, b),
                           "ci95": [float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))],
                           "p_two_sided": float(2 * min((dr <= 0).mean(), (dr >= 0).mean()))}
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    for m in models:
        print("%-18s R2 %.3f rho %.3f | MOBO R2 %.3f | DBO R2 %.3f" % (
            m, res["pooled"][m]["R2"], res["pooled"][m]["rho"],
            res["by_campaign"][m]["MOBO"]["R2"], res["by_campaign"][m]["DBO"]["R2"]))
    print(json.dumps(res["paired_vs_ode"]["CosenzaMisoGP"]))


if __name__ == "__main__":
    main()
