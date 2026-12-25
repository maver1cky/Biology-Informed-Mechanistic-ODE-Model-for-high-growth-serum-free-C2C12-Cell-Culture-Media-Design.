# -*- coding: utf-8 -*-
"""
core/identifiability.py — ตรวจว่าพารามิเตอร์ตัวไหน "ข้อมูลระบุค่าได้จริง"
================================================================================
ทำไมต้องมีไฟล์นี้
-----------------
งานนี้เคยประกาศว่าพารามิเตอร์ตัวไหน identify ไม่ได้ **ด้วยการดูด้วยตา**
(เช่น `NON_IDENTIFIABLE = ('eta_Gal',)` ที่มาจากการสังเกตว่า Gal คงที่)
วิธีนั้นพลาดกรณีที่มองไม่เห็น เช่น ช่องที่ **เป็นพหุคูณของช่องอื่นพอดี**
ตัวอย่างจริงที่พลาดไป: ในชุด DBO ช่อง IGF1 เท่ากับ k x FBS% เป๊ะ ๆ (residual < 1e-15)
เพราะ IGF-1 มาจากซีรัมทางเดียว และในชุด MOBO เป็น 0 ทุกแถว
-> a_IGF1 กับ K_IGF1 ไม่มีข้อมูลอิสระเลย แต่ยังถูกนับเป็นพารามิเตอร์ของโมเดล

ทฤษฎีที่ใช้ (identifiability เชิงปฏิบัติ)
----------------------------------------
สร้าง **เมทริกซ์ความไวแบบไร้มิติ** ที่จุดพารามิเตอร์ theta

    S[i, j] = (d yhat_i / d z_j) / sd(yhat),

โดย z_j = (x_j - lower_j)/(upper_j-lower_j) และ x คือพิกัดที่ optimizer ใช้

จากนั้นใช้เกณฑ์สองตัวของ Brun, Reichert & Kuensch (2001)
Water Resources Research 37(4):1015-1030 "Practical identifiability analysis
of large environmental simulation models"

 1) **ความไวรวมของแต่ละพารามิเตอร์**   delta_j = ||S[:, j]|| / sqrt(n)
    ถ้า delta_j ~ 0 แปลว่าเปลี่ยนพารามิเตอร์นั้นเท่าไรก็ได้โดยที่คำทำนายไม่ขยับ
    -> ข้อมูลไม่มีข่าวสารเกี่ยวกับมันเลย

 2) **ดัชนีความเป็นเส้นตรงร่วม (collinearity index)** ของเซตย่อย K

        gamma_K = 1 / sqrt( min eigenvalue ของ (S_K^T S_K) เมื่อ normalize คอลัมน์แล้ว )

    gamma = 1 คือคอลัมน์ตั้งฉากกันสมบูรณ์ ; gamma -> inf คือพึ่งพากันเชิงเส้น
    Brun และคณะเสนอเกณฑ์ใช้งานว่า gamma > 10-20 = แยกกันไม่ได้ในทางปฏิบัติ

 3) เสริมด้วย **SVD ของ S** เพื่อดูจำนวนทิศทางที่ข้อมูลระบุได้จริง
    (rank ที่ tolerance หนึ่ง ๆ) เทียบกับจำนวนพารามิเตอร์ที่ปล่อยให้ fit

ทั้งสามอย่างเป็นการวัด **ไม่ใช่การประกาศ** จึงตรวจซ้ำได้และรายงานตัวเลขได้
"""
from __future__ import annotations
import numpy as np

from . import ode_model as M


def sensitivity_matrix(params: dict, df, r: float, t: float,
                       names: list[str] | None = None,
                       rel_step: float = 1e-4,
                       use_fish_terms: bool = False,
                       use_mu_base: bool = True,
                       use_basal_death: bool = False) -> tuple:
    """เมทริกซ์ความไวไร้มิติ S[i, j] ของ yhat = N(t)/N0 เทียบพารามิเตอร์แต่ละตัว

    ใช้พิกัด optimizer ที่ normalize ด้วยความกว้างของ bounds เป็น [0,1]
    เพื่อให้ค่าความไวของพารามิเตอร์ต่างหน่วยเปรียบเทียบกันได้ และใช้ผลต่าง
    ด้านเดียวเมื่อค่าพารามิเตอร์อยู่ใกล้ขอบเขต (ไม่ประเมินโมเดลนอก bounds)
    """
    if names is None:
        idx = M.free_indices(fit_fish=use_fish_terms, use_mu_base=use_mu_base,
                             fit_basal_death=use_basal_death)
        names = [M.NAMES[i] for i in idx]
    x0 = M.to_opt(M.params_to_vec(params))          # สเกลของ optimizer
    base = M.predict_N_over_N0(params, df, r, t,
                               use_fish_terms=use_fish_terms,
                               use_mu_base=use_mu_base,
                               use_basal_death=use_basal_death)
    scale = float(np.std(base))
    if not np.isfinite(scale) or scale < 1e-30:
        scale = 1.0
    lo = np.asarray([b[0] for b in M.OPT_BOUNDS], float)
    hi = np.asarray([b[1] for b in M.OPT_BOUNDS], float)
    span = np.maximum(hi - lo, 1e-12)
    z0 = (x0 - lo) / span
    hz = max(float(rel_step), 1e-8)
    cols = []
    for n in names:
        j = M.IDX[n]
        if z0[j] - hz >= 0.0 and z0[j] + hz <= 1.0:
            xp, xm = x0.copy(), x0.copy()
            xp[j] += hz * span[j]
            xm[j] -= hz * span[j]
            yp = M.predict_N_over_N0(M.vec_to_params(M.to_phys(xp)), df, r, t,
                                     use_fish_terms=use_fish_terms, use_mu_base=use_mu_base,
                                     use_basal_death=use_basal_death)
            ym = M.predict_N_over_N0(M.vec_to_params(M.to_phys(xm)), df, r, t,
                                     use_fish_terms=use_fish_terms, use_mu_base=use_mu_base,
                                     use_basal_death=use_basal_death)
            deriv = (yp - ym) / (2.0 * hz)
        elif z0[j] + hz <= 1.0:
            xp = x0.copy()
            xp[j] += hz * span[j]
            yp = M.predict_N_over_N0(M.vec_to_params(M.to_phys(xp)), df, r, t,
                                     use_fish_terms=use_fish_terms, use_mu_base=use_mu_base,
                                     use_basal_death=use_basal_death)
            deriv = (yp - base) / hz
        else:
            xm = x0.copy()
            xm[j] -= hz * span[j]
            ym = M.predict_N_over_N0(M.vec_to_params(M.to_phys(xm)), df, r, t,
                                     use_fish_terms=use_fish_terms, use_mu_base=use_mu_base,
                                     use_basal_death=use_basal_death)
            deriv = (base - ym) / hz
        cols.append(deriv / scale)
    return np.column_stack(cols), names


def delta_msqr(S: np.ndarray) -> np.ndarray:
    """ความไวรวมของแต่ละพารามิเตอร์ (Brun et al. 2001, สมการ delta^msqr)"""
    return np.sqrt(np.mean(S ** 2, axis=0))


def collinearity_index(S: np.ndarray, cols: list[int]) -> float:
    """gamma_K ของเซตย่อยคอลัมน์ (Brun et al. 2001) — normalize คอลัมน์ก่อน"""
    A = S[:, cols]
    nrm = np.linalg.norm(A, axis=0)
    keep = nrm > 1e-300
    if keep.sum() < len(cols):
        return np.inf                      # มีคอลัมน์ที่เป็นศูนย์ -> แยกไม่ได้แน่นอน
    A = A / nrm
    ev = np.linalg.eigvalsh(A.T @ A)
    lo = float(np.min(ev))
    return float('inf') if lo <= 1e-15 else float(1.0 / np.sqrt(lo))


def report(params: dict, df, r: float, t: float,
           use_fish_terms: bool = False, use_mu_base: bool = True,
           delta_tol: float = 1e-6, gamma_tol: float = 20.0,
           use_basal_death: bool = False) -> dict:
    """สรุปว่าพารามิเตอร์ตัวไหนระบุค่าไม่ได้ และคู่ไหนแยกกันไม่ออก

    delta_tol : ต่ำกว่านี้ถือว่า "ข้อมูลไม่มีข่าวสารเลย"
                ค่าเริ่มต้น 1e-6 เทียบกับ sd ของคำทำนาย = ต่ำกว่าความละเอียดของการวัด
                หลายลำดับขนาด (assay ที่ดีที่สุดในงานนี้มี CV ~5 %)
    gamma_tol : เกณฑ์ของ Brun et al. (2001) สำหรับ "แยกกันไม่ออกในทางปฏิบัติ"
    """
    S, names = sensitivity_matrix(params, df, r, t,
                                  use_fish_terms=use_fish_terms,
                                  use_mu_base=use_mu_base,
                                  use_basal_death=use_basal_death)
    d = delta_msqr(S)
    dead = [n for n, v in zip(names, d) if v < delta_tol]
    live = [(n, v) for n, v in zip(names, d) if v >= delta_tol]

    # คู่ที่แยกกันไม่ออก — ตรวจเฉพาะคู่ของพารามิเตอร์ที่ยังมีชีวิต
    live_idx = [i for i, v in enumerate(d) if v >= delta_tol]
    pairs = []
    for a in range(len(live_idx)):
        for b in range(a + 1, len(live_idx)):
            g = collinearity_index(S, [live_idx[a], live_idx[b]])
            if g > gamma_tol:
                pairs.append((names[live_idx[a]], names[live_idx[b]], g))
    pairs.sort(key=lambda z: -z[2])

    sv = np.linalg.svd(S, compute_uv=False)
    rank = int((sv > sv[0] * 1e-10).sum()) if len(sv) and sv[0] > 0 else 0
    return dict(names=names, delta=d, dead=dead,
                live=sorted(live, key=lambda z: -z[1]),
                collinear_pairs=pairs,
                singular_values=sv, rank=rank, n_free=len(names))
