# -*- coding: utf-8 -*-
"""The shared test bed: every formulation of Cosenza's serum-free (MOBO) campaign.

Why a *pool*
------------
The data are an offline record of a closed-loop wet-lab campaign.  An unseen
composition cannot be "measured" by a computer, so no method may propose a
brand-new recipe and receive a true growth value for it.  The only legitimate
offline test of a recommender is therefore a *retrospective pool replay*: each
method may only choose among the 183 formulations that were actually measured,
and choosing one reveals the measurements Cosenza really recorded for it.

Everything a method may use is built here once, so that all methods see exactly
the same numbers:

* ``x``      26 design coordinates on Cosenza's scale (concentration / Table-1 max)
* ``cost``   Cosenza's own cost function ``c(x) = x @ c`` (torchtoolbox.Compute_Cost_Media)
* ``truth``  growth used to *score* a method - never shown to a method until chosen

Ground truth
------------
Primary: the project's pre-existing equal-weight composite (``core/composite.py``):
per formulation, the mean of the per-(campaign, assay) z-scores of every assay it
has.  It was defined on 2026-09-09, before this benchmark existed, so it cannot
have been chosen to favour any method here.

Sensitivity: the mean z of the two 96-well assays (AlamarBlue, LIVE) only.  These
two were measured for 182 of 183 formulations, so this truth is free of a subtle
selection effect in the primary one: the cell-count assays were only run on the 3-4
formulations per batch that Cosenza's algorithm judged most promising, so their
z-scores are relative to an elite subset.
"""
from __future__ import annotations

import contextlib
import io
import os
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core import composite as CP          # noqa: E402
from core import data_mouse as DM         # noqa: E402
from core import formula_data as FD       # noqa: E402
from core import media_db as MDB          # noqa: E402

GRAD = os.path.join(ROOT, "GradStuff_Cosenza-main")
NUM_DIM = 26
NUM_IS = 4

#  torchtoolbox.Compute_Cost_Media, copied digit for digit (MOBO_COLS order)
COSENZA_COST = np.array([
    1.0E-08, 1.0E-08, 1.0E-08, 1.0E-08, 1.0E-08, 1.0E-08, 1.0E-08,
    1.0E-08, 1.0E-08, 1.0E-08, 1.0E-08, 1.0E-08, 1.0E-08,
    0.030447656, 0.003889299, 0.633400136, 0.088898265, 0.003583711,
    1.0E-08, 1.0E-08, 0.083342123, 0.015557196, 0.036981678,
    0.033336849, 0.027225094, 0.043337904])


def cosenza_cost(x: np.ndarray) -> np.ndarray:
    """Cost of normalised 26-d compositions (an IS column, if present, is ignored)."""
    x = np.atleast_2d(np.asarray(x, float))
    return x[:, :NUM_DIM] @ COSENZA_COST


def read_raw_mobo():
    """X.txt (442 x 27, last column = information source) and Y.txt replicates."""
    X = np.loadtxt(os.path.join(GRAD, "MOBO_Data", "X.txt"))
    with open(os.path.join(GRAD, "MOBO_Data", "Y.txt"), encoding="utf-8") as fh:
        rows = [[float(v) for v in ln.strip().split("\t") if v.strip() != ""]
                for ln in fh]
    width = max(len(r) for r in rows)
    Y = np.array([r + [np.nan] * (width - len(r)) for r in rows], float)
    return X, Y


@dataclass
class Pool:
    form_id: list                    # project formulation keys (core.data_mouse)
    x: np.ndarray                    # (n, 26) normalised composition
    cost: np.ndarray                 # (n,)
    truth: np.ndarray                # (n,) primary truth (equal composite)
    truth_96well: np.ndarray         # (n,) sensitivity truth (IS2/IS3 only)
    has_counts: np.ndarray           # (n,) bool: has IS0/IS1 cell counts
    batch: np.ndarray                # (n,) campaign batch 0..11 (chronology)
    rows: list                       # X.txt row indices of each formulation
    raw_X: np.ndarray = field(repr=False)
    raw_Y: np.ndarray = field(repr=False)
    raw_table: pd.DataFrame = field(repr=False)   # project long table, MOBO only

    @property
    def n(self) -> int:
        return len(self.form_id)

    def index_of(self, form_ids) -> np.ndarray:
        pos = {f: i for i, f in enumerate(self.form_id)}
        return np.array([pos[str(f)] for f in form_ids], int)


def _batch_of(form_ids) -> np.ndarray:
    import validate_future_batches as VFB        # project module, unchanged
    bmap = VFB.source_chronology()[0]["MOBO"]
    return np.array([bmap[f] for f in form_ids], int)


def load_pool() -> Pool:
    raw_X, raw_Y = read_raw_mobo()
    x_rows = raw_X[:, :NUM_DIM]
    keys = DM._formulation_key(x_rows, "MOBO")

    order, rows_of = [], {}
    for i, k in enumerate(map(str, keys)):
        if k not in rows_of:
            rows_of[k] = []
            order.append(k)
        rows_of[k].append(i)

    with contextlib.redirect_stdout(io.StringIO()):
        raw = FD.build_dataset(drop_failed_zeros=False)
    camp = raw[raw.dataset.astype(str) == "MOBO"].copy()
    camp["form_id"] = camp.form_id.astype(str)

    tr = CP.formulation_truth(camp, scheme="equal", dataset="MOBO").set_index("form_id")

    z = CP.per_assay_z(camp)
    z96 = z[z.IS.isin([2, 3])].groupby("form_id").z.mean()

    form_id = [k for k in order if k in tr.index]
    missing = [k for k in order if k not in tr.index]
    if missing:
        raise RuntimeError("formulations without any measurement: %d" % len(missing))

    x = np.vstack([x_rows[rows_of[k][0]] for k in form_id])
    truth = tr.loc[form_id, "y_composite"].to_numpy(float)
    t96 = np.array([float(z96.get(k, np.nan)) for k in form_id])
    has_counts = tr.loc[form_id, "has_counts"].to_numpy(bool)

    return Pool(form_id=form_id, x=x, cost=cosenza_cost(x), truth=truth,
                truth_96well=t96, has_counts=has_counts,
                batch=_batch_of(form_id), rows=[rows_of[k] for k in form_id],
                raw_X=raw_X, raw_Y=raw_Y, raw_table=camp)


if __name__ == "__main__":
    p = load_pool()
    print("formulations", p.n, "| with counts", int(p.has_counts.sum()),
          "| 96-well truth missing", int(np.isnan(p.truth_96well).sum()))
    print("cost range %.4f .. %.4f" % (p.cost.min(), p.cost.max()))
    print("truth range %.3f .. %.3f" % (p.truth.min(), p.truth.max()))
    ok = np.isfinite(p.truth_96well)
    print("corr(truth, truth_96well) = %.3f" % np.corrcoef(p.truth[ok], p.truth_96well[ok])[0, 1])
    print("batches", np.bincount(p.batch))
