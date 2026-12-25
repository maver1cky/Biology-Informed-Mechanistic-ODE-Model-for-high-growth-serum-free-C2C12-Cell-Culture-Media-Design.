# -*- coding: utf-8 -*-
"""Regression tests that would actually catch a change in the mouse ODE result.

Before 2026-08-22 no test in this project touched the mouse fit at all: a change
in ``core/media_db.py`` could move every fitted constant and nothing would fail.

Two things changed on 2026-08-23 and both are enforced here.

1. The primary protocol is now **keep the all-zero MOBO rows and fit ``d_base``**
   (588 training rows, 64 scored rows, 55 free parameters).  The previous version
   of this file only guarded the superseded drop-zeros protocol, so a change that
   broke the published result would still have left the suite green.
2. Every test now states its zero-row policy **explicitly** via
   ``build_dataset(drop_failed_zeros=...)`` instead of inheriting
   ``MOUSE_DROP_FAILED_ZEROS`` from the environment, so the suite means the same
   thing however it is invoked.

The key test in each protocol is a **bit-exact loss reproduction**: the loss
recorded inside the stored fit is recomputed from the stored parameters through
the current data pipeline.  That single number depends on every unit conversion,
every medium composition entry, the weighting scheme, the affine solver, the
Huber constant and the L2 term, so it is a tight end-to-end check.
"""
from __future__ import annotations

import contextlib
import io
import json
import unittest
from pathlib import Path

import numpy as np

from core import fitting as F, ode_model as M
from core import formula_data as RMF

ROOT = Path(__file__).resolve().parent
PRIMARY = ROOT / "canonical_inputs" / "mouse_ode_fit_keepzeros_dbase.json"
SENSITIVITY = ROOT / "canonical_inputs" / "mouse_ode_fit_dropzeros.json"
ANCHOR = ROOT / "canonical_inputs" / "mouse_backbone_fit.json"
KEY = "A_with_lowfid|mu_base=False"


def _dataset(drop_failed_zeros: bool):
    with contextlib.redirect_stdout(io.StringIO()):
        raw = RMF.build_dataset(drop_failed_zeros=drop_failed_zeros)
        weights = F.derive_is_weights(raw, verbose=False)
        data = RMF.build_variant_dataset(raw, weights, "A_with_lowfid")
    return raw, weights, data


def _recompute_loss(data, params, use_basal_death):
    y = data["y_c"].to_numpy(float)
    w = data["w"].to_numpy(float)
    grp = data["affine_group"].to_numpy()
    free = M.free_indices(fit_fish=False, use_mu_base=False,
                          fit_basal_death=use_basal_death)
    x = M.to_opt(M.params_to_vec(params))
    loss = F.make_loss(data, y, w, grp, free, M.to_opt(M.X0),
                       False, False, F.R_COSENZA, F.T_ASSAY,
                       use_basal_death=use_basal_death)
    return loss(x[free])


def _stored_params(path, key=KEY):
    entry = json.loads(Path(path).read_text(encoding="utf-8"))["final"][key]
    if "params_fitted" in entry:
        params = dict(entry["params_fitted"])
        params.update(entry.get("params_fixed_at_default", {}))
    else:
        params = dict(entry["params"])
    return params, entry


class PrimaryProtocol(unittest.TestCase):
    """Keep the all-zero MOBO rows and fit ``d_base`` — the published result."""

    @classmethod
    def setUpClass(cls):
        cls.raw, cls.weights, cls.d = _dataset(drop_failed_zeros=False)

    def test_this_is_the_default_protocol(self):
        # If someone flips the default back, every downstream script silently
        # changes protocol.  That must break here first.
        from core import data_mouse as DM
        self.assertFalse(DM._DROP_ZEROS_DEFAULT)

    def test_dataset_shape_is_stable(self):
        self.assertEqual(len(self.d), 588)
        self.assertEqual(self.d.form_id.nunique(), 267)
        self.assertAlmostEqual(float(self.d.w.sum()), 373.59847089631523, places=7)

    def test_scored_sample_is_the_cell_counts_only(self):
        # Every R2 reported for the mouse model rests on this many points.
        hi = F.eval_mask_of(self.d)
        self.assertEqual(int(hi.sum()), 64)
        self.assertEqual(self.d.loc[hi, "dataset"].value_counts().to_dict(),
                         {"MOBO": 39, "DBO": 25})
        # ...and on this many proxy rows for training only.
        self.assertEqual(len(self.d) - int(hi.sum()), 524)

    def test_free_parameter_count_is_55(self):
        free = M.free_indices(fit_fish=False, use_mu_base=False,
                              fit_basal_death=True)
        names = [M.NAMES[i] for i in free]
        self.assertEqual(len(M.MOUSE_PARAMS), 57)
        self.assertEqual(len(names), 55)
        # 54 of the 57 mouse names plus d_base, which is not a mouse name.
        self.assertIn("d_base", names)
        self.assertNotIn("d_base", M.MOUSE_PARAMS)
        for name in M.NON_IDENTIFIABLE:
            self.assertNotIn(name, names)
        self.assertNotIn("mu_base", names)

    def test_stored_loss_reproduces_bit_exactly(self):
        params, entry = _stored_params(PRIMARY)
        self.assertEqual(_recompute_loss(self.d, params, True), entry["loss"])
        self.assertEqual(entry["loss"], 0.19775000583690372)

    def test_reliability_reference_reproduces(self):
        stored = json.loads(PRIMARY.read_text(encoding="utf-8"))["meta"]
        self.assertAlmostEqual(F.is01_reliability_proxy(self.raw),
                               stored["is01_reliability_proxy"], places=12)
        got = {"%s|IS%d" % (k[0], k[1]): v
               for k, v in self.weights.items() if len(k) == 2}
        self.assertEqual(stored["is_weights"], got)

    def test_basal_death_is_what_lets_the_model_reach_the_zero_rows(self):
        params, _ = _stored_params(PRIMARY)
        p = M.vec_to_params(M.params_to_vec(params))
        without = M.predict_N_over_N0(p, self.d, F.R_COSENZA, F.T_ASSAY,
                                      use_fish_terms=False, use_mu_base=False,
                                      use_basal_death=False)
        with_death = M.predict_N_over_N0(p, self.d, F.R_COSENZA, F.T_ASSAY,
                                         use_fish_terms=False, use_mu_base=False,
                                         use_basal_death=True)
        # Without the death term mu >= 0, so N(72)/N0 can never fall below 1.
        self.assertGreaterEqual(float(without.min()), 1.0)
        self.assertEqual(int((with_death < 1.0).sum()), 49)


class DropZerosSensitivity(unittest.TestCase):
    """The superseded protocol, kept as the declared sensitivity analysis."""

    @classmethod
    def setUpClass(cls):
        cls.raw, cls.weights, cls.d = _dataset(drop_failed_zeros=True)

    def test_dataset_shape_is_stable(self):
        self.assertEqual(len(self.d), 574)
        self.assertEqual(self.d.form_id.nunique(), 267)
        self.assertAlmostEqual(float(self.d.w.sum()), 336.8345352124157, places=7)
        self.assertEqual(int(F.eval_mask_of(self.d).sum()), 59)

    def test_free_parameter_count_is_54(self):
        self.assertEqual(len(M.free_indices(fit_fish=False, use_mu_base=False)), 54)
        self.assertEqual(len(M.free_indices(fit_fish=False, use_mu_base=True)), 55)

    def test_stored_loss_reproduces_bit_exactly(self):
        params, entry = _stored_params(SENSITIVITY)
        self.assertEqual(_recompute_loss(self.d, params, False), entry["loss"])

    def test_legacy_anchor_is_a_record_not_a_reproducible_run(self):
        # mouse_backbone_fit.json is byte-identical to the recovered variant
        # sweep and is the provenance of the 21-Aug protocol.
        #
        # Until 2026-08-25 this test asserted that the anchor still reproduced
        # bit-exactly.  It stopped doing so when the stock reconstruction was
        # corrected, which is the correct outcome: the correction changed the
        # data layer, so a fit computed against the old layer cannot reproduce
        # against the new one.  Re-pinning the assertion to the new recomputed
        # number would be worse than useless -- it would claim the old protocol
        # is still live.  What must stay true is that the stored record itself
        # is untouched, and that the divergence is the correction rather than
        # drift, so the gap is bounded here.
        params, entry = _stored_params(ANCHOR)
        self.assertEqual(entry["loss"], 0.1868765164022098)
        now = _recompute_loss(self.d, params, False)
        self.assertNotEqual(now, entry["loss"])
        self.assertLess(abs(now - entry["loss"]), 0.05)


class DataLayerInvariants(unittest.TestCase):
    """Facts about the source data that hold under either zero-row policy."""

    @classmethod
    def setUpClass(cls):
        cls.raw, _, _ = _dataset(drop_failed_zeros=False)

    def test_replicate_counts_follow_the_plate_format(self):
        # Cosenza 2022 section 2.2: six-well = three replicates,
        # ninety-six-well = four replicates.
        from core import data_mouse as DM
        self.assertEqual(DM.DBO_N_REP_BY_IS, {0: 3, 1: 3, 2: 4, 3: 4})
        dbo = self.raw[self.raw.dataset == "DBO"]
        for lev, want in DM.DBO_N_REP_BY_IS.items():
            sub = dbo[dbo.IS == lev]
            if len(sub):
                self.assertTrue((sub.n_rep == want).all())

    def test_tunable_assumptions_keep_their_declared_defaults(self):
        """The two ASSUMED constants are settable from the environment so a real
        sensitivity analysis is possible.  Their defaults must not drift:
        r = 0.0625 and the albumin fraction 0.60 are baked into every stored fit.
        """
        from core import media_db as MDB
        self.assertEqual(MDB.CONFLUENT_DENSITY_PER_CM2, 1.0e5)
        self.assertEqual(MDB.BSA_FRACTION, 0.60)
        self.assertEqual(MDB.BSA_FRACTION_OF_PROTEIN["declared_base"], 0.60)
        # r must be derived from the seeding densities, not typed twice.
        self.assertEqual(F.R_COSENZA, 6250.0 / 1.0e5)
        self.assertEqual(F.R_SCAT, 31250.0 / 1.0e5)
        self.assertEqual(F.R_COSENZA, MDB.N0_over_Kcap("cosenza_high_fid"))

    def test_serum_collinear_channels_are_declared(self):
        # These six channels are exact positive multiples of FBS% inside DBO.
        dbo = self.raw[self.raw.dataset == "DBO"]
        fbs = dbo["FBS"].to_numpy(float)
        for name in M.FBS_COLLINEAR_IN_DBO:
            v = dbo[name].to_numpy(float)
            a = float(np.dot(v, fbs) / np.dot(fbs, fbs))
            resid = np.max(np.abs(v - a * fbs)) / max(np.max(np.abs(v)), 1e-300)
            self.assertLess(resid, 1e-12, name)

    def test_all_zero_mobo_rows_are_kept_by_default(self):
        # 24 rows / 93 cells read exactly zero; 15 of them are cell counts.
        mobo = self.raw[self.raw.dataset == "MOBO"]
        self.assertEqual(len(mobo), 442)
        counts = mobo[mobo.IS.isin((0, 1))]
        self.assertEqual(len(counts), 78)


if __name__ == "__main__":
    unittest.main()
