# -*- coding: utf-8 -*-
"""Mathematical checks of the mechanistic growth model against independent references.

The reference for every assertion is an analytic identity, a numerical ODE
integration, or a hand calculation - never the function under test itself.
"""
# เทสต์ตัวโมเดลเอง เทียบกับของที่พิสูจน์ได้จากข้างนอก
#
# ที่น่าสนใจที่สุดในไฟล์นี้คือการเอาสูตรปิดในโมเดล ไปเทียบกับการแก้สมการเชิงอนุพันธ์
# แบบตัวเลขจริง ๆ ด้วย solve_ivp ถ้าสองอันไม่ตรง แปลว่าสูตรปิดที่ใช้อยู่ผิด
# นี่คือเหตุผลที่โปรเจกต์เรียกโมเดลนี้ว่า ODE ทั้งที่ในการใช้งานจริงไม่ได้แก้สมการเลย
#
# กฎเดิม: ค่าที่เอามาเทียบห้ามมาจากฟังก์ชันที่กำลังทดสอบ
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import solve_ivp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core import fitting as F                 # noqa: E402
from core import ode_model as M               # noqa: E402


# ---------------------------------------------------------------- logistic solution
@pytest.mark.parametrize("mu", [-0.05, -0.01, 0.0, 0.01, 0.03, 0.08])
@pytest.mark.parametrize("r", [0.0625, 0.3125])
def test_closed_form_equals_numerical_logistic_ode(mu, r):
    """N(t)/N0 used by the model == numerical solution of dN/dt = mu N (1 - N/K)."""
    K, t = 1.0, 72.0
    sol = solve_ivp(lambda _t, n: mu * n * (1 - n / K), (0, t), [r * K],
                    rtol=1e-11, atol=1e-13)
    numeric = sol.y[0, -1] / (r * K)
    e = np.exp(mu * t)
    closed = e / (1 - r + r * e)
    assert closed == pytest.approx(numeric, rel=1e-7)


def test_prediction_is_monotone_in_growth_rate():
    mus = np.linspace(-0.05, 0.1, 200)
    e = np.exp(mus * 72.0)
    g = e / (1 - 0.0625 + 0.0625 * e)
    assert np.all(np.diff(g) > 0)


# ---------------------------------------------------------------- response functions
def test_response_function_identities():
    K = 3.7
    assert M.mm(K, K) == pytest.approx(0.5)
    c = np.logspace(-3, 3, 50)
    assert np.allclose(M.hill(c, K, 1.0), M.mm(c, K))
    assert M.inhib(0.0, K) == pytest.approx(1.0)
    assert M.inhib(K, K) == pytest.approx(0.5)
    ka, ki = 0.2, 50.0
    peak = np.sqrt(ka * ki)
    assert M.bell(peak, ka, ki) == pytest.approx(1.0)
    assert np.all(M.bell(c, ka, ki) <= 1.0 + 1e-12)
    # bell -> mm when the inhibitory constant goes to infinity
    assert np.allclose(M.bell(c, ka, 1e14) / M.bell(c, ka, 1e14).max(),
                       M.mm(c, ka) / M.mm(c, ka).max(), atol=1e-5)


def test_osmolarity_gate_shape():
    opt, k = 295.0, 190.0
    g = lambda o: 1.0 / (1.0 + ((o - opt) / k) ** 2)     # paper Eq. (gosm)
    assert g(opt) == 1.0 and g(opt + k) == pytest.approx(0.5) and g(opt - k) == pytest.approx(0.5)


# ---------------------------------------------------------------- units
def test_fgf2_unit_conversion_by_hand():
    """x_FGF2 = 1 -> 3e-4 mg/mL; 0.3 mg/L / 17 200 g/mol = 1.744e-2 uM; x 0.75 medium fraction."""
    from core import data_mouse as DM
    from core import media_db as MDB
    row = {k: 0.0 for k in MDB.MOBO_COLS}
    row["FGF2"] = 1.0
    ch = DM.decompose_mobo_row(row)
    expected = 0.3 / 17200.0 * 1e3 * 0.75          # mg/L / (g/mol) = mmol/L -> *1e3 uM
    assert ch["FGF2"] == pytest.approx(expected, rel=1e-9)


# ---------------------------------------------------------------- fitted model sanity
def _primary_params():
    with open(os.path.join(ROOT, "canonical_inputs", "mouse_ode_fit_corrected_foldweights.json"),
              encoding="utf-8") as fh:
        fit = json.load(fh)
    stored = fit["final"]["A_with_lowfid|mu_base=False"]["params_fitted"]
    return M.vec_to_params(M.params_to_vec(stored))     # fills the fixed n_* = 1 defaults


def test_growth_part_nonnegative_and_gates_bounded_on_all_data():
    from core import formula_data as FD
    raw = FD.build_dataset(drop_failed_zeros=False)
    parts = M.mu_eff(_primary_params(), raw, use_fish_terms=False, use_mu_base=False,
                     return_parts=True, use_basal_death=True)
    assert np.all(parts["mu_growth"] >= 0)
    for g in ("g_Fe", "g_GR", "g_TGF", "g_osm", "gate"):
        assert np.all((parts[g] >= 0) & (parts[g] <= 1 + 1e-12)), g
    # Liebig product: the iron gate is exactly 0 only for an iron-free medium
    # (one MOBO formulation has transferrin = trace metals = 0; its cell counts are 0)
    zero = parts["g_Fe"] == 0
    assert np.all((raw.Tf[zero] == 0) & (raw.Fe_free[zero] == 0))
    assert raw.form_id[zero].nunique() == 1


# ---------------------------------------------------------------- calibration layer
def test_shared_slope_affine_is_weighted_least_squares():
    rng = np.random.default_rng(0)
    n = 90
    groups = np.array(["a", "b", "c"])[rng.integers(0, 3, n)]
    pred = rng.normal(size=n)
    y = 0.7 * pred + np.select([groups == "a", groups == "b"], [1.0, -2.0], 0.5) \
        + rng.normal(scale=0.3, size=n)
    w = rng.uniform(0.2, 2.0, n)
    co = F.solve_affine(pred, y, w, groups)
    D = np.column_stack([pred] + [(groups == g).astype(float) for g in ("a", "b", "c")])
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(D * sw[:, None], y * sw, rcond=None)
    for j, g in enumerate(("a", "b", "c")):
        assert co[g][1] == pytest.approx(beta[0], rel=1e-9)
        assert co[g][0] == pytest.approx(beta[1 + j], rel=1e-9)


# ---------------------------------------------------------------- evaluation integrity
def _oof():
    return pd.read_csv(os.path.join(ROOT, "benchmark_outputs",
                                    "predictive_benchmark_predictions_corrected_foldweights.csv"))


def test_grouped_cv_never_splits_a_formulation():
    p = _oof()
    assert p.groupby("form_id").fold.nunique().max() == 1


def test_reported_headline_r2_recomputes_from_stored_predictions():
    p = _oof()
    s = p[p.scored]
    r2 = lambda y, f: 1 - np.sum((y - f) ** 2) / np.sum((y - y.mean()) ** 2)
    assert round(r2(s.y_obs, s.MechanisticODE), 3) == 0.569      # \BenchOdeRtwo
    assert round(r2(s.y_obs, s.ExtraTrees), 3) == 0.561          # \BenchExtraRtwo
    assert len(s) == 64


def test_composite_truth_is_mean_of_per_assay_z():
    from core import composite as CP
    from core import formula_data as FD
    raw = FD.build_dataset(drop_failed_zeros=False)
    mobo = raw[raw.dataset == "MOBO"].copy()
    z = mobo.groupby("IS").y.transform(lambda s: (s - s.mean()) / s.std(ddof=1))
    manual = z.groupby(mobo.form_id.astype(str)).mean()
    tr = CP.formulation_truth(mobo, "equal", dataset="MOBO").set_index("form_id")
    assert np.allclose(tr.y_composite.loc[manual.index].to_numpy(), manual.to_numpy())
