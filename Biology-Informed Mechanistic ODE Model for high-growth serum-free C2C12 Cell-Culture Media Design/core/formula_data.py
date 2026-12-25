# -*- coding: utf-8 -*-
"""Shared mouse-data preparation for formula-discovery workflows.

This module contains the small, current subset of the former ``run_mouse_fit``
script that the endpoint-equation and formula-candidate pipelines actually
need.  Keeping it under ``core`` prevents current code from depending on a
legacy file stored in ``archive_not_truth_2026-08-21``.
"""
from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd

from . import data_mouse as DM
from . import ode_model as M

#  ★ นิยามอยู่ที่ core/data_mouse.py ที่เดียว (เดิมพิมพ์ซ้ำที่นี่และใน run_mouse_fit.py
#    ซึ่งเสี่ยงต่อการแก้ที่หนึ่งแล้วลืมอีกที่)  ตอนนี้ `finalize()` ใช้พื้นนี้ตอนคำนวณ
#    `var_mean` แล้ว จึงไม่ต้องใช้ที่นี่อีก แต่ export ต่อไว้เพื่อความเข้ากันได้ย้อนหลัง
MIN_VAR_COSENZA = DM.MIN_VAR_COSENZA


def build_dataset(drop_failed_zeros: bool | None = None) -> pd.DataFrame:
    """Load the validated Cosenza rows and add physically absent fish channels.

    ``drop_failed_zeros`` overrides ``MOUSE_DROP_FAILED_ZEROS`` for this call.
    Pass it explicitly whenever the caller already knows which policy the result
    it is about to interpret was produced under; relying on the ambient default
    is how a stored fit ended up being scored against the other policy's rows.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        raw = DM.load_raw(drop_failed_zeros=drop_failed_zeros, verbose=False)
    for channel in M.FISH_CHANNELS:
        raw[channel] = 0.0
    raw["Gal"] = 0.0  # the mouse media use glucose rather than galactose
    return raw


def assign_weights(
    data: pd.DataFrame,
    reliability_weights: dict,
    force_lowfid: float | None = None,
    uncapped: bool = False,
    inv_var: bool = False,
) -> pd.DataFrame:
    """Attach the declared information-source weights to finalized rows.

    ``inv_var`` reproduces Cosenza's own weighting.  ``var_mean`` is already the
    variance of the row's replicate mean **expressed in the units of the fitted
    target ``y_c``**, with Cosenza's 0.02 floor applied to the between-replicate
    variance where he applies it (see ``data_mouse.finalize``).  A previous
    version divided by the variance of ``y`` instead, which mis-weighted the six
    ``(dataset, IS)`` groups relative to one another by their differing scales.
    """

    def weight(row) -> float:
        source = str(row.IS)
        if inv_var:
            variance = float(getattr(row, "var_mean", np.nan))
            if not np.isfinite(variance) or variance <= 0.0:
                return 0.0
            return 1.0 / variance
        if "+" in source or source in ("0", "1"):
            return 1.0
        if force_lowfid is not None:
            return float(force_lowfid)
        if uncapped:
            value = reliability_weights.get(("_raw", row.dataset, int(source)))
            if value is not None:
                return max(float(value), 0.0)
        return float(reliability_weights.get((row.dataset, int(source)), 0.0))

    out = data.copy()
    out["w"] = [weight(row) for row in out.itertuples()]
    return out


#  ★ ตัวเลือกที่ **ไม่ได้** อยู่ในการศึกษาความไวของการฝึก A–E
#    ใช้เฉพาะการทดสอบเชิงประเมิน (sequential design / holdout) ที่ชุดฝึกเล็กเกินกว่า
#    จะประมาณน้ำหนักความน่าเชื่อถือได้  ``derive_is_weights`` ต้องมีสูตรที่มีทั้ง
#    การนับเซลล์และ 96-well อย่างน้อย 5 สูตร ถ้าไม่ถึงจะคืน 0 ให้ IS2/IS3 ทั้งหมด
#    -> โมเดลถูกฝึกด้วยแถวสามแถวโดยไม่มีใครรู้  นั่นคือความล้มเหลวแบบเงียบ
#    ไม่ใช่การลดระดับอย่างนุ่มนวล  ที่นี่จึงให้ทุก assay น้ำหนัก 1 ซึ่ง **ตรงกับ
#    นิยามของเป้าหมายวัดผลแบบ equal composite** (core/composite.py) พอดี
EVAL_ONLY_VARIANTS = {
    "F_equal_assays": dict(low_fid_weight=1.0, force=1.0),
}


def mouse_variants() -> dict:
    """Single source of truth for the declared mouse-data sensitivity variants."""
    return {
        "A_with_lowfid": dict(low_fid_weight=1.0, force=None),
        "B_hifid_only": dict(low_fid_weight=0.0, force=None),
        "C_lowfid_0.25": dict(low_fid_weight=1.0, force=0.25),
        "D_uncapped": dict(low_fid_weight=1.0, force=None, uncapped=True),
        "E_cosenza_invvar": dict(low_fid_weight=1.0, force=None, inv_var=True),
    }


def build_variant_dataset(
    raw: pd.DataFrame,
    reliability_weights: dict,
    tag: str,
    train_form_ids=None,
    keep_zero_weight: bool = False,
) -> pd.DataFrame:
    """Build one mouse analysis dataset without target leakage.

    During cross-validation, ``train_form_ids`` makes target standardization
    depend only on the outer-training formulations.
    """
    variants = {**mouse_variants(), **EVAL_ONLY_VARIANTS}
    if tag not in variants:
        raise KeyError(f"Unknown mouse variant: {tag}")
    options = variants[tag]
    with contextlib.redirect_stdout(io.StringIO()):
        data = DM.finalize(
            raw,
            use_is=(0, 1),
            merge_is01=True,
            verbose=False,
            low_fid_weight=options["low_fid_weight"],
            yc_train_ids=train_form_ids,
        )
    data = assign_weights(
        data,
        reliability_weights,
        force_lowfid=options["force"],
        uncapped=options.get("uncapped", False),
        inv_var=options.get("inv_var", False),
    )
    if keep_zero_weight:
        return data.reset_index(drop=True)
    return data[data.w > 0].reset_index(drop=True)


def build_training_conditioned_dataset(
    raw: pd.DataFrame,
    tag: str,
    train_form_ids,
) -> pd.DataFrame:
    """Rebuild every data-dependent preprocessing step from training forms only.

    This is the safe entry point for cross-validation, temporal replay, and
    winner-holdout tests.  Both the target standardisation statistics and the
    information-source reliability weights are learned from ``train_form_ids``.

    Rows with a fold-local weight of zero are retained so that row indices stay
    identical across folds; the zero weight removes them from fitting without
    silently changing the test universe.
    """
    from .fitting import derive_is_weights  # local import keeps modules acyclic

    train_ids = {str(v) for v in train_form_ids}
    if not train_ids:
        raise ValueError("train_form_ids must contain at least one formulation")
    is_train = raw.form_id.astype(str).isin(train_ids)
    if not bool(is_train.any()):
        raise ValueError("none of train_form_ids occur in the raw dataset")
    weights = derive_is_weights(raw.loc[is_train].copy(), verbose=False)
    return build_variant_dataset(
        raw,
        weights,
        tag,
        train_form_ids=train_ids,
        keep_zero_weight=True,
    )
