# -*- coding: utf-8 -*-
"""
core/fitting.py — การ fit และวัดผล ที่บังคับใช้กติกาทุกข้อที่ตกลงกันไว้
================================================================================
กติกาที่บังคับใช้ (บันทึกการตรวจที่เป็นที่มาของกติกาเหล่านี้อยู่ใน archive/)

1. **ยุบสูตรที่ซ้ำกันเป๊ะ** ก่อนเข้าโมเดล  (ทำใน data_mouse.finalize แล้ว)
2. **GroupKFold ตามสูตร** ไม่ใช่ StratifiedKFold รายแถว
   เดิม 98.1 % ของแถว IS=0 มีสูตรเดียวกันอยู่ใน training set -> R²(IS0) เฟ้อ +0.36
3. **affine (a,b) หาจาก training fold เท่านั้น** แล้วนำไปใช้กับ test
   เดิมหาใหม่บน test -> predictor ที่เป็น noise ล้วนได้ R²(IS0) = 0.34 ที่ k=5
4. **น้ำหนัก IS คำนวณจากข้อมูล** (r² ของ assay proxy เทียบ reference IS0/IS1)
   และ **แยกต่อชุดข้อมูล** เพราะ assay ถูก ๆ ใช้ได้ดีใน DBO แต่แทบไม่ได้ใน MOBO
5. **รายงาน null ของทุกเมตริก** ด้วย permutation
6. **รายงาน IS0/IS1 reliability proxy** โดยไม่อ้างว่าเป็นเพดานสัมบูรณ์
7. **Spearman rho เป็นเมตริกอันดับ** แต่ไม่ได้ภูมิคุ้มกัน preprocessing leakage
8. **ผลหลักตรึงไว้ที่ k=5** (ตรึง ไม่ใช่ preregister — ดู ANALYSIS_DECISIONS.md)
   ค่า k อื่นเป็น sensitivity analysis และต้องรายงานทุกค่าเสมอ
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import differential_evolution, minimize
from sklearn.model_selection import GroupKFold

from . import ode_model as M
from . import media_db as MDB

# ค่า N0/K_cap ของแต่ละการทดลอง (ดู media_db.CULTURE)
#  ════════════════════════════════════════════════════════════════════════
#  คอนฟิกหลักของบทความ  (ดูเหตุผลเต็มใน ANALYSIS_DECISIONS.md)
#  ────────────────────────────────────────────────────────────────────────
#  ⚠⚠ แก้ 2026-08-22 — ต้องเขียนตามจริง ⚠⚠
#  คอมเมนต์รุ่นก่อนเขียนว่าคอนฟิกนี้ "ประกาศไว้ล่วงหน้าใน PREREGISTRATION.md"
#  ตรวจแล้วพบว่า **ไฟล์นั้นไม่มีอยู่จริง** ในโฟลเดอร์ทำงาน ในคลังเก็บ หรือใน
#  สำเนาสำรองใด ๆ (project_manifest.json ยืนยันว่ามันเคยมี 5,616 ไบต์ ลงวันที่
#  2026-08-09 แต่ถูก **ลบ** ไม่ใช่ถูกย้ายเข้าคลัง)
#  ยิ่งกว่านั้น AUDIT_2026-08-09.md ในสำเนาสำรองบันทึกว่า ณ วันนั้นคอนฟิกที่ใช้คือ
#  `C_lowfid_0.25|mu_base=False` ไม่ใช่ `A_with_lowfid|mu_base=False`
#  -> ข้ออ้าง "ล็อกไว้ล่วงหน้า" **ยืนยันไม่ได้และมีหลักฐานค้าน** จึงถอนออก
#
#  สถานะที่ถูกต้องของคอนฟิกนี้: เป็นคอนฟิกที่ **ตรึงไว้ ณ 2026-08-21** เพื่อให้
#  ทุกสคริปต์ใช้ค่าเดียวกัน (แก้ปัญหาที่แต่ละสคริปต์เคยเลือกคอนฟิกที่คะแนนดีที่สุด
#  ของตัวเอง = cherry-picking) ไม่ใช่ preregistration
#  ต้องรายงานผลของ **ทุก variant** เสมอ (ดู provenance/mouse_variant_sweep/)
PRIMARY_CONFIG = 'A_with_lowfid|mu_base=False'
#  ★ จำนวน fold ของผลหลัก — ตรึงพร้อมกับ PRIMARY_CONFIG ด้วยเหตุผลเดียวกัน
#    ต้องรายงานผลของทุก k ที่รันเสมอ (k=2..5) เพราะ R² แกว่งจริง 0.39-0.61
PRIMARY_K = 5


#  ★ แก้ 2026-08-23 — เดิมพิมพ์ค่าไว้ตรง ๆ ทั้งที่มันเป็นผลจาก
#    seeding density / CONFLUENT_DENSITY_PER_CM2 ใน media_db
#    ทำให้เปลี่ยนสมมติฐาน confluence แล้ว r ไม่ตาม -> ทำ sensitivity ไม่ได้จริง
#    ค่าปริยายเท่าเดิมเป๊ะ: 6250/1e5 = 0.0625 และ 31250/1e5 = 0.3125
R_COSENZA = MDB.N0_over_Kcap('cosenza_high_fid')
R_SCAT = MDB.N0_over_Kcap('scat')
T_ASSAY = 72.0


# ════════════════════════════════════════════════════════════════════════════
# น้ำหนัก IS — คำนวณจากข้อมูล ไม่ใช่ตั้งเอง
# ════════════════════════════════════════════════════════════════════════════
def derive_is_weights(raw: pd.DataFrame, verbose: bool = True) -> dict:
    """น้ำหนักของแต่ละ (dataset, IS) = r² เทียบการนับเซลล์ / reference IS0-vs-IS1

    เหตุผล: assay ที่วัดสิ่งเดียวกันได้ด้วยสหสัมพันธ์ r ให้ข้อมูลต่อ 1 จุด
            เท่ากับ r² ของการนับเซลล์ 1 จุด ส่วนตัวหารเป็น reliability reference
            ของการนับเซลล์สองครั้ง (IS0 vs IS1) ซึ่งไม่ใช่ 1.0
    """
    d = raw.copy()
    d['z'] = np.nan
    for (_ds, _i), g in d.groupby(['dataset', 'IS']):
        d.loc[g.index, 'z'] = (g.y - g.y.mean()) / g.y.std(ddof=1)
    out = {}
    for ds, gg in d.groupby('dataset'):
        piv = gg.pivot_table(index='form_id', columns='IS', values='z')

        def r2(a, b):
            if a not in piv.columns or b not in piv.columns:
                return np.nan
            s = piv[[a, b]].dropna()
            if len(s) < 5:
                return np.nan
            return float(stats.pearsonr(s[a], s[b])[0]) ** 2

        ceil = r2(0, 1)
        for lev in (0, 1):
            out[(ds, lev)] = 1.0
        for lev in (2, 3):
            vals = [r2(h, lev) for h in (0, 1)]
            vals = [v for v in vals if np.isfinite(v)]
            raw_ratio = float(np.mean(vals) / ceil) if vals and ceil else 0.0
            out[(ds, lev)] = float(np.clip(raw_ratio, 0.0, 1.0))
            out[('_raw', ds, lev)] = raw_ratio        # เก็บค่าก่อน clip ไว้รายงาน
        if verbose:
            print("  %-5s reference(IS0 vs IS1) r^2 = %.3f -> น้ำหนัก IS2 = %.2f (ดิบ %.2f) , "
                  "IS3 = %.2f (ดิบ %.2f)"
                  % (ds, ceil, out[(ds, 2)], out[('_raw', ds, 2)],
                     out[(ds, 3)], out[('_raw', ds, 3)]))
    return out


def assay_reliability(raw: pd.DataFrame) -> dict:
    """ความน่าเชื่อถือ (reliability) ของแต่ละ assay จาก triad ของ Spearman

    ถ้า assay a, b, c วัด "สิ่งเดียวกัน" ที่มองไม่เห็น แล้วความคลาดเคลื่อนของแต่ละตัว
    ไม่สัมพันธ์กัน จะได้   rho_a = r_ab * r_ac / r_bc
    (มาจาก r_ab = sqrt(rho_a * rho_b) ฯลฯ)  ค่านี้ตอบว่า "assay ไหนเชื่อได้แค่ไหน"
    โดยไม่ต้องสมมติว่า assay ใด assay หนึ่งถูกต้อง 100 %

    คืน dict: {dataset: {'r': {(a,b): (r, n)}, 'rho': {IS: value}}}
    ⚠ ตัวประมาณนี้ผันผวนสูงเมื่อ n น้อย (ที่นี่ n = 21–33) และอาจเกิน 1 ได้
      -> ใช้เป็นหลักฐานประกอบ ไม่ใช่ตัวกำหนดน้ำหนักโดยตรง
    """
    d = raw.copy()
    d['z'] = np.nan
    for (_ds, _i), g in d.groupby(['dataset', 'IS']):
        d.loc[g.index, 'z'] = (g.y - g.y.mean()) / g.y.std(ddof=1)
    out = {}
    for ds, gg in d.groupby('dataset'):
        piv = gg.pivot_table(index='form_id', columns='IS', values='z')
        L = sorted(int(c) for c in piv.columns)
        R = {}
        for a in L:
            for b in L:
                if a < b:
                    s = piv[[a, b]].dropna()
                    R[(a, b)] = R[(b, a)] = ((float(stats.pearsonr(s[a], s[b])[0]), len(s))
                                             if len(s) >= 5 else (np.nan, len(s)))
        rho_raw, rho = {}, {}
        for a in L:
            est = [R[(a, b)][0] * R[(a, c)][0] / R[(b, c)][0]
                   for b in L for c in L
                   if len({a, b, c}) == 3 and b < c
                   and np.isfinite(R[(a, b)][0] * R[(a, c)][0] * R[(b, c)][0])
                   and abs(R[(b, c)][0]) > 1e-6]
            if est:
                v = float(np.mean(est))
                rho_raw[a] = v
                # ค่านอก [0,1] แปลว่า triad assumptions/sample correlations
                # ไม่สอดคล้องกัน ห้าม clip ให้ดูเหมือนเป็น reliability ที่ถูกต้อง
                rho[a] = v if 0.0 <= v <= 1.0 else np.nan
        out[ds] = {'r': {'IS%d-IS%d' % (a, b): dict(r=R[(a, b)][0], n=R[(a, b)][1])
                         for (a, b) in sorted(R) if a < b},
                   'rho_triad': rho, 'rho_triad_raw': rho_raw,
                   'rho_triad_invalid': [int(k) for k, v in rho_raw.items()
                                         if not 0.0 <= v <= 1.0]}
    return out


def is01_reliability_proxy(raw: pd.DataFrame) -> float:
    """Spearman-Brown proxy จาก IS0/IS1 ภายใต้สมมติฐานแบบ replicate

    IS0 และ IS1 ต่าง passage และต่างระยะเวลาทางชีววิทยา จึงไม่ใช่ exchangeable
    technical replicates ค่านี้ใช้เป็น sensitivity reference เท่านั้น ไม่ใช่
    absolute noise ceiling และโมเดลอาจทำคะแนนสูงกว่าค่านี้ได้โดยไม่ขัดทฤษฎี
    """
    d = raw.copy()
    d['z'] = np.nan
    for (_ds, _i), g in d.groupby(['dataset', 'IS']):
        d.loc[g.index, 'z'] = (g.y - g.y.mean()) / g.y.std(ddof=1)
    piv = d.pivot_table(index='form_id', columns='IS', values='z')
    s = piv[[0, 1]].dropna()
    r = float(stats.pearsonr(s[0], s[1])[0])
    return 2 * r / (1 + r)


def noise_ceiling_r2(raw: pd.DataFrame) -> float:
    """Compatibility alias; ใช้ is01_reliability_proxy() ในผลลัพธ์ใหม่"""
    return is01_reliability_proxy(raw)


# ════════════════════════════════════════════════════════════════════════════
# ชุดที่ใช้วัดผล — ตรึงไว้ให้เหมือนกันทุกการทดลอง
# ════════════════════════════════════════════════════════════════════════════
COUNT_IS = ('0', '1', '0+1')


def eval_mask_of(df: pd.DataFrame) -> np.ndarray:
    """แถวที่นับเป็น "คำตอบจริง" ตอนวัดผล = การนับเซลล์ด้วยกล้อง/trypan blue เท่านั้น

    เหตุผลที่ต้องตรึง (สำคัญมาก)
      * ถ้าปล่อยให้ชุดวัดผลเปลี่ยนตามน้ำหนักที่ใช้ฝึก  R² ของแต่ละรูปแบบจะวัด
        "คนละเป้าหมาย" แล้วเอามาเทียบกันไม่ได้
      * reliability reference คำนวณจากความสอดคล้องของ IS0 กับ IS1
        ถ้าเป้าหมายมี assay 96-well ปนอยู่ การเทียบ R² กับ reference นี้ไม่มีความหมาย
    ดังนั้น assay 96-well (IS2 AlamarBlue / IS3 LIVE) ใช้ได้เฉพาะตอนฝึก
    """
    return df['IS'].astype(str).isin(COUNT_IS).to_numpy()


# ════════════════════════════════════════════════════════════════════════════
# affine — หาจาก train เท่านั้น
# ════════════════════════════════════════════════════════════════════════════
def solve_affine(pred, y, w, groups, shared_slope: bool = True):
    """หาค่า (a, b) ต่อกลุ่ม  -> dict {group: (a,b)}

    shared_slope = True  (ค่าเริ่มต้น)
        ใช้ความชัน b **ตัวเดียวร่วมกันทุกกลุ่ม** และ intercept a แยกต่อกลุ่ม
        เหตุผล (มีหลักฐานเชิงตัวเลข ไม่ใช่ความชอบ):
          * y_c ถูก z-score ต่อกลุ่มอยู่แล้ว ทุกกลุ่มจึงมีสเกลเดียวกันโดยโครงสร้าง
            b จึงควรเป็นค่าเดียว = "หน่วยการเจริญของโมเดล -> หน่วย z ของ assay"
          * ถ้าปล่อยให้ b แยกต่อกลุ่ม จะประมาณจากแถวเพียง 19–25 แถวต่อกลุ่ม
            บนช่วง G ที่แคบ (sd 0.56) แล้วนำไปใช้กับ test ที่ G กว้างกว่ามาก (1.0–4.9)
            -> ค่าทำนายพุ่งออกนอกช่วง เช่น yhat = -3.65 ขณะที่ y = -1.22
            เป็นความผิดพลาดจากการประมาณ **เส้นแปลงหน่วย** ไม่ใช่จากตัวโมเดล
            (fold ตัวอย่าง: rho = +0.79 แต่ R² = -0.04 พร้อมกัน)
        พารามิเตอร์กวนลดจาก 2 × 6 กลุ่ม = 12 เหลือ 1 + 6 = 7

    shared_slope = False
        แบบเดิม (ความชันแยกต่อกลุ่ม) — เก็บไว้เพื่อรายงานเปรียบเทียบ
    """
    if shared_slope:
        return _solve_affine_shared(pred, y, w, groups)
    coefs = {}
    for g in np.unique(groups):
        m = groups == g
        p, t, ww = pred[m], y[m], w[m]
        if m.sum() < 2 or np.std(p) < 1e-15:
            coefs[g] = (float(np.average(t, weights=ww)), 0.0)
            continue
        sw = ww.sum()
        pm = np.dot(ww, p) / sw
        tm = np.dot(ww, t) / sw
        vp = np.dot(ww, (p - pm) ** 2) / sw
        if vp < 1e-30:
            coefs[g] = (tm, 0.0)
            continue
        b = np.dot(ww, (p - pm) * (t - tm)) / sw / vp
        coefs[g] = (float(tm - b * pm), float(b))
    return coefs


def _solve_affine_shared(pred, y, w, groups):
    """ความชันร่วมตัวเดียว + intercept ต่อกลุ่ม  (weighted least squares แบบปิดรูป)

    ทำโดยหักค่าเฉลี่ยถ่วงน้ำหนักของแต่ละกลุ่มออกจากทั้ง pred และ y (= ดูด intercept
    ออกไป) แล้วหาความชันเดียวจากส่วนที่เหลือทั้งหมดรวมกัน
    """
    pc = np.empty_like(pred, dtype=float)
    yc = np.empty_like(pred, dtype=float)
    means = {}
    for g in np.unique(groups):
        m = groups == g
        sw = w[m].sum()
        if sw <= 0:
            pm = float(np.mean(pred[m])); tm = float(np.mean(y[m]))
        else:
            pm = float(np.dot(w[m], pred[m]) / sw); tm = float(np.dot(w[m], y[m]) / sw)
        means[g] = (pm, tm)
        pc[m] = pred[m] - pm
        yc[m] = y[m] - tm
    den = float(np.dot(w, pc ** 2))
    b = float(np.dot(w, pc * yc) / den) if den > 1e-30 else 0.0
    return {g: (tm - b * pm, b) for g, (pm, tm) in means.items()}


def apply_affine(pred, groups, coefs, fallback=(0.0, 0.0)):
    out = np.empty_like(pred, dtype=float)
    for g in np.unique(groups):
        m = groups == g
        a, b = coefs.get(g, fallback)
        out[m] = a + b * pred[m]
    return out


def r2_score(y, yhat, w=None):
    w = np.ones_like(y) if w is None else w
    mu = np.average(y, weights=w)
    ss_t = np.sum(w * (y - mu) ** 2)
    ss_r = np.sum(w * (y - yhat) ** 2)
    return float(1 - ss_r / ss_t) if ss_t > 1e-30 else np.nan


# ════════════════════════════════════════════════════════════════════════════
# การ fit
# ════════════════════════════════════════════════════════════════════════════
def _predict(x_opt, df, free_idx, base_vec, use_fish, use_mu_base, r, t,
             use_basal_death=False):
    full = base_vec.copy()
    full[free_idx] = x_opt
    p = M.vec_to_params(M.to_phys(full))
    return M.predict_N_over_N0(p, df, r, t,
                               use_fish_terms=use_fish, use_mu_base=use_mu_base,
                               use_basal_death=use_basal_death)


#  ค่าอ้างอิงและความกว้างของขอบเขต ใช้ทำ regularization ให้ถูกต้อง
_PRIOR = M.to_opt(M.X0)
_LO_OPT = np.array([b[0] for b in M.OPT_BOUNDS], float)
_HI_OPT = np.array([b[1] for b in M.OPT_BOUNDS], float)
_SPAN = np.maximum(_HI_OPT - _LO_OPT, 1e-12)


def make_loss(df, y, w, groups, free_idx, base_vec,
              use_fish=False, use_mu_base=True, r=R_COSENZA, t=T_ASSAY,
              l2=1.0, huber_delta=1.345, use_basal_death=False):
    """loss = Huber ถ่วงน้ำหนัก หลัง affine ที่หาจาก **ข้อมูลชุดเดียวกันนี้ (train)**

    ═══ บั๊กที่แก้ในเวอร์ชันนี้ (สำคัญมาก) ═══════════════════════════════════
    เดิมโทษเป็น  l2 * mean(x**2)  ซึ่งผิดสองข้อ

    1. **ดึงพารามิเตอร์เข้าหาศูนย์** ในสเกลที่ optimizer ใช้
       พารามิเตอร์ประเภท K อยู่ในสเกล log ดังนั้น x = 0 แปลว่า K = 1 µM
       -> โทษนี้ดึงค่า K ทุกตัวไปที่ 1 µM ซึ่งไม่มีเหตุผลทางชีววิทยารองรับ
       ตัวอย่าง K_FGF2 ควรราว 0.0003 µM แต่ถูกดึงไป 1 µM = ผิด 3,300 เท่า

    2. **สเกลของแต่ละพารามิเตอร์ไม่เท่ากัน** จึงถูกลงโทษไม่เท่ากัน
       วัดที่ค่าเริ่มต้น: Osm_opt ให้ x² = 96,100 ขณะที่ w_AA ให้ 0.000004
       -> โทษเกือบทั้งหมดตกที่ Osm_opt ตัวเดียว ส่วนน้ำหนัก w_* แทบไม่ถูกลงโทษเลย

    เวอร์ชันนี้แก้เป็น   l2 * mean( ((x - prior)/span)² )
       * prior = ค่าเริ่มต้นที่กำหนดใน X0; ยกเว้น tf_sat ที่ใช้จุดกึ่งกลางช่วง Kakuta (1997)
                 ค่าอื่นเป็น numerical reference choices ไม่ใช่ biochemical measurements
       * span  = ความกว้างของขอบเขตของพารามิเตอร์นั้น
       -> ทุกพารามิเตอร์ถูกลงโทษด้วยสเกลเดียวกัน (0 ถึง 1) และดึงเข้าหา
          ค่าอ้างอิงที่เปิดเผยครบ ไม่ใช่ค่าศูนย์ในสเกล optimizer ที่ไม่มีความหมาย
    ═══ ความแรง l2 = 1.0 มาจากไหน ═══════════════════════════════════════════
    **ไม่ได้เดา** — เลือกด้วย cross-validation จริง (tune_l2.py) แบบ A, k=2,
    mu_base=off, 11 ค่าบนกริดลอการิทึม  วัดบน 59 แถวที่นับเซลล์จริงเท่านั้น

        l2      0     0.003  0.01   0.03   0.1    0.3    1.0    3.0    10     30     100
        R²   +.337  +.308  +.304  +.294  +.336  +.383  +.409  +.416  +.319  +.047  +.078
        rho  +.676  +.657  +.638  +.626  +.683  +.695  +.676  +.680  +.631  +.222  +.035

    * จุดสูงสุดอยู่ **ข้างในกริด** (ไต่ขึ้นถึง 3 แล้วตกที่ 10, 30, 100)
      -> ไม่ใช่ค่าที่ติดขอบ แปลว่ากริดกว้างพอแล้วจริง
    * ที่ราบ (plateau) คือช่วง l2 = 0.3–3 ซึ่งต่างกันน้อยกว่าค่าเบี่ยงเบนระหว่าง
      fold (±0.05) -> เลือกกึ่งกลางเชิงเรขาคณิตของที่ราบ = **1.0**
    * เคสอ้างอิงสุดขั้ว: ไม่ fit เลย ใช้ค่าเริ่มต้น X0 + affine ได้ R² −0.026
      -> การ fit มีประโยชน์จริง ไม่ใช่แค่ affine ที่ทำงาน

    ข้อจำกัดที่ต้องเขียนในบทความ: l2 ถูกเลือกที่ k=2 แล้วนำไปใช้กับ k=3,4,5 ด้วย
    ค่า k อื่นจึงเป็นการทดสอบนอกกลุ่มที่ใช้เลือก แต่ k=2 ไม่ใช่ (มี selection bias
    เล็กน้อย)  ที่ราบกว้างถึง 10 เท่าช่วยลดผลกระทบข้อนี้
    ═════════════════════════════════════════════════════════════════════════
    z = (x - prior)/span อยู่ในช่วง [-1, 1] ดังนั้น z² อยู่ใน [0, 1] และค่า l2
    ตีความได้ตรง ๆ ว่า "ถ้าพารามิเตอร์ทุกตัวเลื่อนไปสุดขอบ จะเสียคะแนนเท่ากับ l2"
    เทียบกับ loss ที่วัดได้จริงราว 0.19 -> ที่ค่าปริยาย l2 = 1.0 โทษสูงสุดจึงใหญ่
    กว่าตัวข้อมูลมาก แต่ค่าที่ fit ได้จริงอยู่ห่างจากสุดขอบมาก โทษที่เกิดขึ้นจริง
    จึงเป็นเศษเสี้ยว  (ข้อความรุ่นก่อนเขียนว่า "l2 = 0.1 คือโทษ ~20 % ของ loss"
    ซึ่งค้างมาจากตอนที่ค่าปริยายยังเป็น 0.1 -> แก้แล้ว)

    ═══ ค่า huber_delta = 1.345 มาจากไหน ═══════════════════════════════════
    เดิมใช้ 2.0 ซึ่ง **ตั้งขึ้นเองโดยไม่มีที่มา**
    ค่ามาตรฐานของ Huber (1964) คือ δ = 1.345·σ ให้ประสิทธิภาพเชิงเส้นกำกับ 95 %
    เทียบกับกำลังสองน้อยสุดเมื่อข้อมูลกระจายแบบปกติ พร้อมกับยังทนค่าผิดปกติ
    งานนี้เป้าหมาย y_c ถูกทำเป็นคะแนนมาตรฐานแล้ว จึงมี σ ≈ 1 -> ใช้ 1.345 ได้ตรง ๆ
    (δ สูง = ประสิทธิภาพดีขึ้นแต่ทนค่าผิดปกติน้อยลง ; 2.0 อยู่กลางทางแบบไร้เหตุผล)
    ★ huber_delta **ไม่มี** ตัวแปรสภาพแวดล้อมให้ตั้งทับ (ข้อความรุ่นก่อนเขียนว่า
      ตั้งทับได้ด้วย FIT_L2 ซึ่งไม่จริง -> ลบแล้ว)  มีเฉพาะ l2 ที่ตั้งทับได้ด้วย FIT_L2
    """
    prior, span = _PRIOR, _SPAN
    l2 = float(os.environ.get('FIT_L2', l2))
    def loss(x):
        pred = _predict(x, df, free_idx, base_vec, use_fish, use_mu_base, r, t,
                        use_basal_death=use_basal_death)
        if not np.all(np.isfinite(pred)):
            return 1e6
        co = solve_affine(pred, y, w, groups)
        res = apply_affine(pred, groups, co) - y
        a = np.abs(res)
        hub = np.where(a <= huber_delta, 0.5 * res ** 2,
                       huber_delta * (a - 0.5 * huber_delta))
        # ★ โทษดึงเข้าหาค่าเริ่มต้น X0; นอกจาก tf_sat ค่าเหล่านี้เป็น analysis constants
        #   ไม่ใช่ดึงเข้าหาศูนย์ในสเกล optimizer; หารด้วยช่วงเพื่อทำสเกลให้เท่ากัน
        z = (x - prior[free_idx]) / span[free_idx]
        return float(np.average(hub, weights=w) + l2 * np.mean(z ** 2))
    return loss


def fit(df, y, w, groups, use_fish=False, use_mu_base=True,
        r=R_COSENZA, t=T_ASSAY, maxiter=300, popsize=15, seed=42, polish=True,
        use_basal_death=False):
    free_idx = M.free_indices(fit_fish=use_fish, use_mu_base=use_mu_base,
                              fit_basal_death=use_basal_death)
    base_vec = M.to_opt(M.X0)
    bounds = [M.OPT_BOUNDS[i] for i in free_idx]
    L = make_loss(df, y, w, groups, free_idx, base_vec, use_fish, use_mu_base, r, t,
                  use_basal_death=use_basal_death)
    res = differential_evolution(L, bounds, maxiter=maxiter, popsize=popsize,
                                 strategy='currenttobest1bin', mutation=(0.5, 1.5),
                                 recombination=0.9, tol=1e-8, seed=seed,
                                 polish=False, init='latinhypercube', workers=1)
    x = res.x
    if polish:
        pl = minimize(L, x, method='L-BFGS-B', bounds=bounds,
                      options={'maxiter': 3000, 'ftol': 1e-12})
        if pl.fun < res.fun:
            x = pl.x
    full = base_vec.copy()
    full[free_idx] = x
    return M.vec_to_params(M.to_phys(full)), float(L(x))


# ════════════════════════════════════════════════════════════════════════════
# cross-validation
# ════════════════════════════════════════════════════════════════════════════
def cv(df, k, use_fish=False, use_mu_base=True, r=R_COSENZA, t=T_ASSAY,
       maxiter=200, popsize=12, seed=42, verbose=True, rebuild=None,
       use_basal_death=False, oof_sink=None):
    """GroupKFold ตามสูตร + affine จาก train + เมตริกบน hi-fidelity เท่านั้น

    oof_sink : dict ที่ (ถ้าส่งมา) จะถูกเติมค่าทำนายนอกกลุ่ม **รายแถว** ลงไป
               เพื่อนำไปทำรูป observed-vs-predicted ได้โดยไม่ต้อง fit ซ้ำ
               คีย์: form_id, dataset, IS, y_obs, y_pred, y_start_pred,
               scored, fold.  y_start_pred ใช้ค่าเริ่มต้น X0 กับ affine ที่หา
               จาก train fold เดียวกัน จึงเป็น baseline ที่ไม่แตะ test target.

    rebuild : ฟังก์ชัน rebuild(train_form_ids) -> DataFrame ที่เรียงแถวเหมือนเดิม
              ใช้คำนวณ y_c ใหม่จากสถิติของ **train fold เท่านั้น**
              ถ้าไม่ส่งมา y_c จะถูกคำนวณจากข้อมูลทั้งชุดตั้งแต่ตอน finalize()
              ซึ่งทำให้แถว test มีส่วนกำหนดค่าเป้าหมายของตัวเอง = รั่ว
              (วัดผลกระทบแล้วอยู่ที่ −0.019 ถึง +0.033 ของ R² คือจมในสัญญาณรบกวน
               เพราะ affine ต่อกลุ่มที่ fit จาก train ดูดกลืนการเลื่อนสเกลไปเกือบหมด
               แต่ยังต้องแก้ให้ถูกหลัก และต้องรายงานตัวเลขนี้ในบทความ)
    """
    form = df['form_id'].to_numpy()
    # ★ ชุดที่ใช้ "วัดผล" ต้องเป็นชุดเดียวกันทุกรูปแบบการฝึก มิฉะนั้นเทียบกันไม่ได้
    #   และ reliability reference ของ IS0/IS1 จะใช้กับเป้าหมายคนละชนิดไม่ได้
    #   -> วัดผลบน "การนับเซลล์จริง" เท่านั้นเสมอ ส่วน assay 96-well ใช้ได้แค่ตอนฝึก
    folds = list(GroupKFold(n_splits=k).split(df, groups=form))
    R2, RHO, R2all, n_te = [], [], [], []
    oof_y = np.full(len(df), np.nan)
    oof_pred = np.full(len(df), np.nan)
    oof_start_pred = np.full(len(df), np.nan)
    oof_hi = np.zeros(len(df), dtype=bool)
    fold_manifest = []
    for fold, (tr, te) in enumerate(folds):
        fold_df = df
        if rebuild is not None:
            #  คำนวณ y_c ใหม่โดยใช้สถิติจาก train fold นี้เท่านั้น
            fold_df = rebuild(set(form[tr]))
            assert np.array_equal(fold_df['form_id'].to_numpy(), form), \
                'rebuild() คืนตารางที่ลำดับแถวไม่ตรงกับของเดิม'
        y = fold_df['y_c'].to_numpy(float)
        w = fold_df['w'].to_numpy(float)
        grp = fold_df['affine_group'].to_numpy()
        hi = eval_mask_of(fold_df)
        params, _ = fit(fold_df.iloc[tr], y[tr], w[tr], grp[tr],
                        use_fish=use_fish, use_mu_base=use_mu_base, r=r, t=t,
                        maxiter=maxiter, popsize=popsize, seed=seed + fold,
                        use_basal_death=use_basal_death)
        ptr = M.predict_N_over_N0(params, fold_df.iloc[tr], r, t,
                                  use_fish_terms=use_fish, use_mu_base=use_mu_base,
                                  use_basal_death=use_basal_death)
        pte = M.predict_N_over_N0(params, fold_df.iloc[te], r, t,
                                  use_fish_terms=use_fish, use_mu_base=use_mu_base,
                                  use_basal_death=use_basal_death)
        # ★ affine หาจาก train เท่านั้น
        co = solve_affine(ptr, y[tr], w[tr], grp[tr])
        yhat = apply_affine(pte, grp[te], co)
        # Unfitted mechanistic baseline under exactly the same split and affine
        # protocol.  This is saved with the OOF rows so the manuscript baseline
        # cannot be reconstructed later using test-fold information.
        start_params = M.vec_to_params(M.X0)
        start_ptr = M.predict_N_over_N0(
            start_params, fold_df.iloc[tr], r, t,
            use_fish_terms=use_fish, use_mu_base=use_mu_base,
            use_basal_death=use_basal_death)
        start_pte = M.predict_N_over_N0(
            start_params, fold_df.iloc[te], r, t,
            use_fish_terms=use_fish, use_mu_base=use_mu_base,
            use_basal_death=use_basal_death)
        start_co = solve_affine(start_ptr, y[tr], w[tr], grp[tr])
        oof_start_pred[te] = apply_affine(start_pte, grp[te], start_co)
        m_hi = hi[te]
        oof_y[te] = y[te]
        oof_pred[te] = yhat
        oof_hi[te] = m_hi
        fold_manifest.append({
            'fold': fold + 1,
            'train_form_ids': sorted(set(str(v) for v in form[tr])),
            'test_form_ids': sorted(set(str(v) for v in form[te])),
        })
        if m_hi.sum() >= 3:
            R2.append(r2_score(y[te][m_hi], yhat[m_hi]))
            # ★ ต้องใช้ yhat (หลัง affine) ไม่ใช่ pte (ก่อน affine)
            #   แถวที่ใช้วัดผล 59 แถวคร่อม 2 กลุ่ม affine คือ DBO|HI (25 แถว) กับ
            #   MOBO|HI (34 แถว) ซึ่งมีจุดตัดคนละค่า  ถ้าจัดอันดับจากค่าก่อน affine
            #   เท่ากับเอาสองการทดลองที่คนละสเกลมาเรียงปนกัน -> อันดับเพี้ยน
            #   และไม่สอดคล้องกับ R² ที่ใช้ yhat อยู่แล้ว
            RHO.append(float(stats.spearmanr(yhat[m_hi], y[te][m_hi]).statistic))
            n_te.append(int(m_hi.sum()))
        R2all.append(r2_score(y[te], yhat, w[te]))
        if verbose:
            print("    fold %d/%d  n_test=%d (hi %d)  R2(hi)=%+.3f  rho(hi)=%+.3f"
                  % (fold + 1, k, len(te), m_hi.sum(),
                     R2[-1] if R2 else np.nan, RHO[-1] if RHO else np.nan))
    scored = np.isfinite(oof_y) & np.isfinite(oof_pred) & oof_hi
    if oof_sink is not None:
        fold_of = np.full(len(df), -1, dtype=int)
        for fi, (_tr, te) in enumerate(folds, 1):
            fold_of[te] = fi
        oof_sink.update(
            form_id=[str(v) for v in form],
            dataset=[str(v) for v in df['dataset'].to_numpy()],
            IS=[str(v) for v in df['IS'].to_numpy()],
            y_obs=[float(v) for v in oof_y],
            y_pred=[float(v) for v in oof_pred],
            y_start_pred=[float(v) for v in oof_start_pred],
            scored=[bool(v) for v in scored],
            fold=[int(v) for v in fold_of])
    pooled_r2 = r2_score(oof_y[scored], oof_pred[scored]) if scored.sum() >= 3 else np.nan
    pooled_rho = (float(stats.spearmanr(oof_pred[scored], oof_y[scored]).statistic)
                  if scored.sum() >= 3 else np.nan)
    #  ★ นิยามของแต่ละคีย์ (ต้องเขียนกำกับในบทความ ไม่งั้นสับสนแน่)
    #    R2_hi          = R² ของค่าทำนายนอกกลุ่ม **ที่รวมทุก fold แล้ว** (pooled OOF)
    #    R2_hi_fold_mean= ค่าเฉลี่ยของ R² รายกอง  ** ไม่เท่ากับ R2_hi**
    #    R2_hi_sd       = ส่วนเบี่ยงเบนของ R² **รายกอง** (ddof=0) ไม่ใช่ SE ของ R2_hi
    #                     ประมาณ SE ได้ด้วย R2_hi_sd / sqrt(k)
    #    R2_all         = ค่าเฉลี่ยของ R² รายกองบน **ทุกแถว** ถ่วงน้ำหนัก
    #                     (เดิมมีคีย์ R2_all_fold_mean ที่เป็นค่าเดียวกันเป๊ะ -> ลบแล้ว)
    return dict(k=k, R2_hi=float(pooled_r2), R2_hi_sd=float(np.nanstd(R2)),
                R2_hi_fold_mean=float(np.nanmean(R2)),
                R2_hi_se=float(np.nanstd(R2) / np.sqrt(max(len(R2), 1))),
                rho_hi=float(pooled_rho), rho_hi_sd=float(np.nanstd(RHO)),
                rho_hi_fold_mean=float(np.nanmean(RHO)),
                R2_all=float(np.nanmean(R2all)),
                n_hi_total=int(scored.sum()),
                n_hi_per_fold=float(np.mean(n_te)), fold_manifest=fold_manifest)


def null_cv(df, k, ndraw=300, seed=1, rebuild=None):
    """Null predictor ต่อ formulation พร้อม fold-wise target preprocessing"""
    form = df['form_id'].to_numpy()
    folds = list(GroupKFold(n_splits=k).split(df, groups=form))
    # target preprocessing ขึ้นกับ fold แต่ไม่ขึ้นกับ random draw จึงสร้างครั้งเดียว
    # การทำซ้ำภายใน ndraw ไม่เปลี่ยนคำตอบ แต่เพิ่มเวลาหลายหมื่นเท่าใน full run
    fold_cache = []
    for tr, te in folds:
        fold_df = rebuild(set(form[tr])) if rebuild is not None else df
        assert np.array_equal(fold_df['form_id'].to_numpy(), form), \
            'rebuild() คืนตารางที่ลำดับแถวไม่ตรงกับของเดิม'
        fold_cache.append((tr, te,
                           fold_df['y_c'].to_numpy(float),
                           fold_df['w'].to_numpy(float),
                           fold_df['affine_group'].to_numpy(),
                           eval_mask_of(fold_df)))
    unique_forms = np.unique(form)
    rng = np.random.default_rng(seed)
    R2, RHO = [], []
    for _ in range(ndraw):
        # ODE ให้ raw prediction เดียวกันต่อ formulation ก่อน affine ดังนั้น null
        # ต้องสุ่มต่อ formulation ไม่ใช่สุ่มอิสระต่อ assay row
        draw = dict(zip(unique_forms, rng.normal(size=len(unique_forms))))
        pr = np.asarray([draw[v] for v in form], float)
        oof_y = np.full(len(df), np.nan)
        oof_pred = np.full(len(df), np.nan)
        oof_hi = np.zeros(len(df), dtype=bool)
        for tr, te, y, w, grp, hi in fold_cache:
            co = solve_affine(pr[tr], y[tr], w[tr], grp[tr])
            yhat = apply_affine(pr[te], grp[te], co)
            oof_y[te] = y[te]
            oof_pred[te] = yhat
            oof_hi[te] = hi[te]
        m = np.isfinite(oof_y) & np.isfinite(oof_pred) & oof_hi
        if m.sum() >= 3:
            R2.append(r2_score(oof_y[m], oof_pred[m]))
            RHO.append(float(stats.spearmanr(oof_pred[m], oof_y[m]).statistic))
    return dict(R2_mean=float(np.mean(R2)), R2_p95=float(np.percentile(R2, 95)),
                R2_max=float(np.max(R2)),
                rho_mean=float(np.mean(RHO)), rho_p95=float(np.percentile(RHO, 95)))
