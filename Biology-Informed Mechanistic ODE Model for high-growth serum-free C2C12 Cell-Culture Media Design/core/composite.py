# -*- coding: utf-8 -*-
"""core/composite.py — เป้าหมายวัดผลที่ใช้ **ทั้งสี่ assay** ไม่ใช่แค่การนับเซลล์

ทำไมต้องมีไฟล์นี้ (2026-09-09)
------------------------------
``fitting.eval_mask_of`` ตรึงชุดวัดผลไว้ที่ IS0/IS1 (การนับเซลล์) ซึ่งถูกต้อง
สำหรับ **การเทียบรูปแบบการฝึก A–E** (ถ้าชุดวัดผลเปลี่ยนตามน้ำหนักที่ใช้ฝึก
จะเทียบ R² ข้ามรูปแบบไม่ได้)  แต่การตรึงนั้นถูกลากไปใช้กับการทดสอบอื่นทุกตัว
และที่นั่นมันไม่ได้ให้ความถูกต้อง — มันทำลายกำลังการทดสอบ:

    MOBO  183 สูตร  ->  มีการนับเซลล์เพียง  39   (21 %)
    DBO    84 สูตร  ->  มีการนับเซลล์เพียง  25   (30 %)

และแคมเปญจริงของ Cosenza ทดลอง **14–16 สูตรต่อรอบ** โดยนับเซลล์เพียง 3–4 สูตร
การทดสอบที่จัดอันดับเฉพาะสูตรที่นับเซลล์จึงเห็นโจทย์เพียงหนึ่งในสี่ของจริง
(ตัวทำนายค่าคงที่ได้คะแนน "อันดับหนึ่งตรงเป๊ะ" 5 ใน 10 รอบ จากการเสมอล้วน ๆ)

หลักฐานว่าการรวม assay ทำได้จริง — ไม่ใช่การเปลี่ยนคำถาม
-------------------------------------------------------
บนสูตร MOBO 39 สูตรที่มีทั้งการนับเซลล์และ 96-well:

    Pearson(count-only z , composite z) = 0.920
    Spearman                            = 0.934
    argmax                              = สูตรเดียวกัน

ค่ารวมจึงเป็น **ตัวเดิมที่สัญญาณรบกวนน้อยกว่า** ไม่ใช่ปริมาณคนละตัว
และค่ารวมมองเห็นสูตรอีก 144 สูตรที่ชุดนับเซลล์มองไม่เห็นเลย
(6 ใน 10 สูตรที่ค่ารวมสูงสุด ไม่มีการนับเซลล์)

น้ำหนักรวม — ทำไม "เท่ากัน" จึงเป็นค่าหลัก
------------------------------------------
``equal``       ให้ทุก assay น้ำหนักเท่ากัน  ไม่มีปริมาณที่ต้องประมาณ จึง
                **ไม่มีทางรั่ว** และประกาศล่วงหน้าได้ทั้งหมด -> ใช้เป็นค่าหลัก
``reliability`` ถ่วงด้วย sqrt(rho)/(1-rho) จากโมเดลปัจจัยเดียว
                (z_i = sqrt(rho_i)·T + sqrt(1-rho_i)·e_i ; ตัวประมาณ T ที่ดีที่สุด
                เชิงเส้นคือถ่วงแบบนี้)  rho มาจาก triad ของ Spearman/Pearson
                ซึ่งต้องประมาณจากข้อมูล -> ใช้เป็น sensitivity เท่านั้น
                และเมื่ออยู่ใน cross-validation ต้องส่ง ``train_ids`` เสมอ

⚠ ข้อสมมติที่ต้องเขียนในบทความ: assay ทั้งสี่ถูกถือว่าวัด "สิ่งเดียวกัน"
  (จำนวนเซลล์ที่มีชีวิตเมื่อจบการเลี้ยง)  AlamarBlue วัดกำลังรีดักชันของเมแทบอลิซึม
  และ LIVE วัดการติดสีของเซลล์เป็น ๆ ซึ่งเป็น **ตัวแทน** ของจำนวนเซลล์ ไม่ใช่
  จำนวนเซลล์  ค่าสหสัมพันธ์ข้างบนคือหลักฐานที่มี ไม่ใช่การพิสูจน์ว่าเท่ากัน
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import fitting as F

#  ช่วงที่ยอมให้ rho อยู่ — triad estimator ผันผวนสูงเมื่อ n น้อยและออกนอก [0,1] ได้
#  (DBO IS3 ได้ 1.075 จากข้อมูลจริง)  การ clip ทำให้ตัวหาร 1-rho ไม่ระเบิด
RHO_FLOOR, RHO_CEIL = 0.05, 0.95

SCHEMES = ("equal", "reliability")

#  ป้ายกำกับ IS ที่ตารางหลังผ่าน finalize() ใช้ — '0+1' คือการนับเซลล์สองครั้งที่ยุบแล้ว
COUNT_LABELS = frozenset({"0", "1", "0+1"})


# ────────────────────────────────────────────────────────────────────────────
# z ต่อ (dataset, IS)
# ────────────────────────────────────────────────────────────────────────────
def per_assay_z(raw: pd.DataFrame, train_ids=None) -> pd.DataFrame:
    """เติมคอลัมน์ ``z`` = (y - mu) / sd ของแต่ละ (dataset, IS)

    ``train_ids`` : ถ้าส่งมา mu/sd คิดจากสูตรในชุดฝึกเท่านั้น (บังคับใช้ตอน CV)
                    กลุ่มที่มีแถวฝึก < 2 จะ raise ไม่ถอยไปใช้แถว test เป็น fallback
                    เพราะนั่นคือการนำเป้าหมายของ test มาสร้างเป้าหมายของตัวเอง
    """
    d = raw.copy()
    d["z"] = np.nan
    ids = None if train_ids is None else {str(v) for v in train_ids}
    for (_ds, _is), g in d.groupby(["dataset", "IS"]):
        src = g if ids is None else g[g.form_id.astype(str).isin(ids)]
        if len(src) < 2:
            raise ValueError(
                "composite: %s|IS%s มีแถวฝึกเพียง %d แถว (ต้องมีอย่างน้อย 2)"
                % (_ds, _is, len(src)))
        sd = float(src.y.std(ddof=1))
        d.loc[g.index, "z"] = (g.y - float(src.y.mean())) / (sd if sd > 1e-12 else 1.0)
    return d


# ────────────────────────────────────────────────────────────────────────────
# น้ำหนักต่อ assay
# ────────────────────────────────────────────────────────────────────────────
def _triad_rho(raw: pd.DataFrame, train_ids=None) -> dict:
    src = raw if train_ids is None else \
        raw[raw.form_id.astype(str).isin({str(v) for v in train_ids})]
    rel = F.assay_reliability(src)
    out = {}
    for ds, blk in rel.items():
        raw_rho = blk.get("rho_triad_raw", {})
        for lev, v in raw_rho.items():
            if np.isfinite(v):
                out[(str(ds), int(lev))] = float(np.clip(v, RHO_FLOOR, RHO_CEIL))
    return out


def _factor_weight(rho: float) -> float:
    return float(np.sqrt(rho) / (1.0 - rho))


def _composite_rho(levels, rho: dict, w: dict) -> float:
    """rho ของค่ารวม ภายใต้โมเดลปัจจัยเดียว — ใช้ตอนยุบ IS0+IS1 เป็นแถวเดียว"""
    num = sum(w[l] * np.sqrt(rho[l]) for l in levels) ** 2
    den = num + sum(w[l] ** 2 * (1.0 - rho[l]) for l in levels)
    return float(num / den) if den > 0 else np.nan


def assay_weights(raw: pd.DataFrame, scheme: str = "equal",
                  train_ids=None) -> dict:
    """คืน dict {(dataset, is_label): weight} ครอบคลุมป้าย '0','1','0+1','2','3'

    ป้าย '0+1' มีเฉพาะในตารางที่ผ่าน finalize() มาแล้ว น้ำหนักของมันคือน้ำหนัก
    ของ **ค่าเฉลี่ยสองการนับ** ซึ่งคำนวณจาก rho ของค่ารวม ไม่ใช่ผลบวกของสองตัว
    """
    if scheme not in SCHEMES:
        raise ValueError("unknown composite scheme: %r (expected %s)"
                         % (scheme, list(SCHEMES)))
    datasets = sorted({str(v) for v in raw.dataset.unique()})
    levels = sorted({int(v) for v in raw.IS.unique()})
    if scheme == "equal":
        out = {(ds, str(l)): 1.0 for ds in datasets for l in levels}
        out.update({(ds, "0+1"): 1.0 for ds in datasets})
        return out

    rho = _triad_rho(raw, train_ids)
    w = {k: _factor_weight(v) for k, v in rho.items()}
    out = {}
    for ds in datasets:
        for l in levels:
            if (ds, l) in w:
                out[(ds, str(l))] = w[(ds, l)]
        pair = [(ds, l) for l in (0, 1) if (ds, l) in rho]
        if pair:
            r = float(np.clip(_composite_rho(pair, rho, w), RHO_FLOOR, RHO_CEIL))
            out[(ds, "0+1")] = _factor_weight(r)
    if not out:
        raise ValueError("composite: ประมาณ rho ไม่ได้เลย — ชุดฝึกเล็กเกินไป")
    return out


# ────────────────────────────────────────────────────────────────────────────
# ค่าจริงต่อสูตร
# ────────────────────────────────────────────────────────────────────────────
def formulation_truth(raw: pd.DataFrame, scheme: str = "equal",
                      train_ids=None, dataset: str | None = None) -> pd.DataFrame:
    """คืนตาราง dataset, form_id, y_composite, n_assays, has_counts

    ``y_composite`` = ค่าเฉลี่ยถ่วงน้ำหนักของ z ของ assay ที่สูตรนั้นมีจริง
    **ไม่** ทำ z ซ้ำอีกชั้น เพราะค่าทำนายจะถูกรวมด้วยน้ำหนักชุดเดียวกัน
    ทั้งเฉลยและค่าทำนายจึงอยู่บนหน่วยเดียวกันโดยโครงสร้าง

    ⚠ ความต่างเล็ก ๆ ที่ต้องรู้ (วัดแล้ว ไม่ใช่การคาดเดา)
    ฟังก์ชันนี้ทำงานบนตาราง **ดิบ** ซึ่ง IS0 กับ IS1 ยังแยกกัน สูตรที่มีครบสี่ assay
    จึงได้น้ำหนักการนับเซลล์ 2 ใน 4  ส่วน ``aggregate_rows`` ทำงานบนตารางที่ผ่าน
    ``finalize`` มาแล้ว ซึ่งยุบ IS0+IS1 เป็นแถวเดียว จึงได้ 1 ใน 3
    ทั้งสองนิยามให้ผลแทบเท่ากัน — Pearson 0.997 (MOBO) / 0.999 (DBO),
    argmax ตัวเดียวกัน และสมาชิกของควอนไทล์ล่าง 10 % **ตรงกันทุกสูตร**
    จึงไม่มีข้อสรุปใดขึ้นกับการเลือกนี้ แต่ต้องเขียนไว้ ไม่ใช่ปล่อยให้ต่างกันเงียบ ๆ
    """
    d = per_assay_z(raw, train_ids)
    if dataset is not None:
        d = d[d.dataset.astype(str) == str(dataset)]
        if not len(d):
            raise ValueError("composite: ไม่มีแถวของชุด %r" % dataset)
    w = assay_weights(raw, scheme, train_ids)
    d = d.copy()
    d["_w"] = [w.get((str(a), str(int(b))), 0.0)
               for a, b in zip(d.dataset, d.IS)]
    d = d[d._w > 0]
    g = d.groupby(["dataset", "form_id"])
    out = pd.DataFrame({
        "y_composite": g.apply(lambda s: float(np.average(s.z, weights=s._w)),
                               include_groups=False),
        "n_assays": g.IS.nunique(),
        "has_counts": g.IS.apply(lambda s: bool(set(map(int, s)) & {0, 1})),
    }).reset_index()
    return out


def aggregate_rows(frame: pd.DataFrame, value_cols, scheme: str = "equal",
                   weights: dict | None = None,
                   dataset_col: str = "dataset", is_col: str = "IS",
                   form_col: str = "form_id") -> pd.DataFrame:
    """ยุบค่ารายแถว (เฉลยหรือค่าทำนาย) เป็นค่าต่อสูตร ด้วยน้ำหนักชุดเดียวกัน

    ต้องใช้ตัวนี้กับ **ทั้ง** เฉลยและค่าทำนายเสมอ มิฉะนั้นหน่วยจะไม่ตรงกัน
    ป้าย IS ที่นี่รับได้ทั้ง '0','1','2','3' และ '0+1'
    """
    if weights is None:
        weights = {}
        for ds in {str(v) for v in frame[dataset_col].unique()}:
            for lab in {str(v) for v in frame[is_col].unique()}:
                weights[(ds, lab)] = 1.0
        if scheme != "equal":
            raise ValueError("aggregate_rows: scheme != equal ต้องส่ง weights มาด้วย")
    f = frame.copy()
    f["_w"] = [weights.get((str(a), str(b)), 0.0)
               for a, b in zip(f[dataset_col], f[is_col])]
    f = f[f._w > 0]
    cols = [value_cols] if isinstance(value_cols, str) else list(value_cols)
    recs = []
    for (ds, fid), g in f.groupby([dataset_col, form_col], sort=True):
        rec = {dataset_col: ds, form_col: fid, "n_assays": int(g[is_col].nunique()),
               "has_counts": bool(set(map(str, g[is_col])) & COUNT_LABELS)}
        for c in cols:
            v = g[c].to_numpy(float)
            ww = g._w.to_numpy(float)
            m = np.isfinite(v)
            rec[c] = float(np.average(v[m], weights=ww[m])) if m.any() else np.nan
        recs.append(rec)
    return pd.DataFrame.from_records(recs)


# ────────────────────────────────────────────────────────────────────────────
# นิยาม "เลี้ยงไม่ขึ้น" ที่ไม่ผูกกับ assay เดียว
# ────────────────────────────────────────────────────────────────────────────
def raw_zero_mask(raw: pd.DataFrame) -> pd.Series:
    """แถวที่ค่าที่วัดได้เท่ากับพื้นของ assay นั้น (= ค่าดิบศูนย์หลัง standardise)

    พื้นของทั้งสี่ assay ของ MOBO เท่ากับ -1.1178 ยกเว้น IS2 (-1.0986)
    ซึ่งเป็นค่าที่ Cosenza ได้จากการ standardise ค่าดิบ 0 ด้วยค่าคงที่ของเขาเอง
    """
    floor = raw.groupby(["dataset", "IS"]).y.transform("min")
    return pd.Series(np.isclose(raw.y.to_numpy(float), floor.to_numpy(float)),
                     index=raw.index)


def failure_labels(raw: pd.DataFrame, dataset: str, quantile: float = 0.10,
                   scheme: str = "equal") -> dict:
    """ป้าย "เลี้ยงไม่ขึ้น" สองแบบ พร้อมหลักฐานว่าทั้งสองไม่ตรงกัน

    ``composite_bottom``  สูตรที่ค่ารวมอยู่ในควอนไทล์ล่างสุด — นิยามหลัก
                          เพราะไม่ผูกกับ assay ตัวใดตัวหนึ่ง
    ``count_zero``        สูตรที่การนับเซลล์เป็นศูนย์ทั้งสอง passage — นิยามเดิม
                          ⚠ สามในห้าสูตรนี้อยู่กลางตารางของ assay อีกสองตัว
                          (เปอร์เซ็นไทล์ 34, 39, 42 จาก 183) จึงเป็นลักษณะของ
                          **การนับเซลล์** ไม่ใช่ความล้มเหลวที่ยืนยันข้าม assay
    """
    sub = raw[raw.dataset.astype(str) == str(dataset)].copy()
    truth = formulation_truth(sub, scheme=scheme).set_index("form_id")
    thr = float(truth.y_composite.quantile(quantile))
    composite_bottom = {str(k) for k, v in truth.y_composite.items() if v <= thr}

    counts = sub[sub.IS.isin([0, 1])]
    count_zero = set()
    if len(counts):
        floor = float(counts.y.min())
        at = counts.groupby("form_id").y.apply(
            lambda s: bool(np.all(np.isclose(s.to_numpy(float), floor))))
        count_zero = {str(k) for k, v in at.items() if v}

    pct = {f: float((truth.y_composite < truth.y_composite.loc[f]).mean() * 100.0)
           for f in count_zero if f in truth.index}
    return {
        "composite_bottom": composite_bottom,
        "count_zero": count_zero,
        "threshold": thr,
        "quantile": float(quantile),
        "n_pool": int(len(truth)),
        "count_zero_percentile_on_composite": pct,
        "agreement": len(composite_bottom & count_zero),
    }
