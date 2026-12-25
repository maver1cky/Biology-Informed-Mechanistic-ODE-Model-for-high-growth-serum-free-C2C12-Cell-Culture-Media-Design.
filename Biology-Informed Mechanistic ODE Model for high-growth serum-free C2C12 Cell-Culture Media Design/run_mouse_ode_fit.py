# -*- coding: utf-8 -*-
"""run_mouse_ode_fit.py — fit โมเดล ODE เชิงกลไกกับข้อมูล C2C12 ของ Cosenza

ไฟล์นี้แทนที่ `provenance/run_mouse_fit.py` ซึ่งรันไม่ได้กับ `core/` ปัจจุบัน
(สำเนาเดิมยังเก็บไว้ใน provenance/ เพื่อการอ้างอิงเท่านั้น)

สิ่งที่เปลี่ยนจากสำเนาเดิม (2026-08-22)
---------------------------------------
1. ใช้ตัวเตรียมข้อมูลชุดเดียวกับสคริปต์อื่นทั้งหมด (`core/formula_data.py`)
   -> ไม่มีโค้ดเตรียมข้อมูลซ้ำสองที่อีกต่อไป (เดิมซ้ำ 5 ฟังก์ชัน เสี่ยง drift)
2. เขียนผลลง `canonical_inputs/` โดยตรง -> ห่วงโซ่ที่มาปิดครบ
3. รองรับ **การวิเคราะห์ความไวต่อการตัดแถวศูนย์ของ MOBO**
      MOUSE_DROP_FAILED_ZEROS=0  (**ปริยาย** ตั้งแต่ 2026-08-23) เก็บแถวศูนย์
                                 -> FIT_BASAL_DEATH เปิดเองอัตโนมัติ = ผลหลักของบทความ
      MOUSE_DROP_FAILED_ZEROS=1            ตัดแถวศูนย์ (การวิเคราะห์ความไว)
                                 -> FIT_BASAL_DEATH ปิดเองอัตโนมัติ (d_base ระบุค่าไม่ได้)
4. บันทึก metadata ที่ตรวจสอบย้อนกลับได้ครบ (เวอร์ชัน numpy/scipy/sklearn,
   จำนวนพารามิเตอร์อิสระจริง, ธงทุกตัว, จำนวนแถวที่ใช้วัดผลจริง)

กติกาการวัดผลที่บังคับใช้ (ไม่เปลี่ยนจากเดิม)
  * GroupKFold ตามสูตร ไม่ใช่รายแถว
  * affine หาจาก train fold เท่านั้น
  * target standardisation คำนวณจาก train fold เท่านั้น (ส่ง rebuild เข้า cv)
  * วัดผลบน "การนับเซลล์จริง" เท่านั้น (IS 0/1/0+1) ส่วน assay 96-well ใช้ตอนฝึก
  * null ของทุกเมตริกด้วย permutation ต่อสูตร
"""
from __future__ import annotations
import sys, os, io, json, time, platform, contextlib, hashlib
import numpy as np
import pandas as pd

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from core import data_mouse as DM, ode_model as M, fitting as F
from core import media_db as MDB
from core import identifiability as ID
from core import formula_data as RMF

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.abspath(os.environ.get('FIT_OUT_DIR', os.path.join(ROOT, 'canonical_inputs')))
os.makedirs(OUT_DIR, exist_ok=True)

ONLY = os.environ.get('FIT_VARIANTS', '').strip()
_MB = os.environ.get('FIT_MUBASE', '').strip()
MUBASES = ((_MB == 'on',) if _MB else (False, True))

#  ★ ธงสองตัวที่ต้องเปิดคู่กันเสมอเมื่อเก็บแถวศูนย์ไว้
#    ตั้งแต่ 2026-08-23 ค่าปริยายของ FIT_BASAL_DEATH **ผูกกับนโยบายแถวศูนย์**
#    เก็บศูนย์ (ปริยาย) -> ปล่อย d_base ให้ fit  ;  ตัดศูนย์ -> ปิด d_base
#    เหตุผล: ถ้าเก็บศูนย์แต่ไม่ปล่อย d_base จะได้ mu >= 0 เสมอ โมเดลเอื้อมไปหา
#    แถวศูนย์ไม่ได้เลย ซึ่งเป็นการตั้งค่าที่ไม่มีใครตั้งใจใช้ แต่เดิมเป็นค่าปริยาย
DROP_ZEROS = DM._DROP_ZEROS_DEFAULT
_BD_ENV = os.environ.get('FIT_BASAL_DEATH', '').strip().lower()
BASAL_DEATH = (_BD_ENV in ('1', 'on', 'true')) if _BD_ENV else (not DROP_ZEROS)

#  บันทึกค่าทำนายนอกกลุ่มรายแถวที่ k = PRIMARY_K เพื่อทำรูป observed-vs-predicted
SAVE_OOF = os.environ.get('FIT_SAVE_OOF', '').strip().lower() in ('1', 'on', 'true')

MAXITER = int(os.environ.get('FIT_MAXITER', '250'))
POPSIZE = int(os.environ.get('FIT_POPSIZE', '14'))
NDRAW = int(os.environ.get('NULL_DRAWS', '300'))
KS = tuple(int(v) for v in os.environ.get('FIT_KS', '2,3,4,5').split(','))
SEED = int(os.environ.get('FIT_SEED', '42'))

_TAG = os.environ.get('FIT_OUTPUT_TAG', '').strip()
if not _TAG:
    _TAG = ('dropzeros' if DROP_ZEROS else 'keepzeros') + ('_dbase' if BASAL_DEATH else '')
_TAG = ''.join(c if (c.isalnum() or c in '-_') else '_' for c in _TAG)
OUT = os.path.join(OUT_DIR, 'mouse_ode_fit_%s.json' % _TAG)


def atomic_dump(obj, path):
    """เขียนผลระหว่างรันลง <path>.partial แล้วย้ายเข้าที่ **เมื่อรันจบเท่านั้น**

    ★ แก้ 2026-08-23 หลังเสียผลไป 6 ชุด
      รุ่นก่อนเขียนทับ `path` ตั้งแต่ขั้นแรก (null) ทุกครั้ง ผลคือถ้ามีไฟล์ผล
      ที่รันจบอยู่แล้ว แล้วมีการรันซ้ำที่ถูกขัดจังหวะ **ไฟล์ที่ดีจะถูกทับด้วยไฟล์
      ที่ยังไม่จบ** และถ้าถูกฆ่าก่อนถึง dump แรกก็ไม่เหลืออะไรเลย
      ตอนนี้ผลที่ยังไม่จบอยู่ใน `.partial` ซึ่งไม่ไปแตะไฟล์ที่จบแล้ว
    """
    done = bool(obj.get('meta', {}).get('completed'))
    target = path if done else path + '.partial'
    tmp = target + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False, default=float)
    os.replace(tmp, target)
    if done and os.path.exists(path + '.partial'):
        os.remove(path + '.partial')


def environment_fingerprint() -> dict:
    import scipy, sklearn
    return {'python': platform.python_version(), 'numpy': np.__version__,
            'scipy': scipy.__version__, 'sklearn': sklearn.__version__,
            'pandas': pd.__version__, 'platform': platform.platform()}


def sha256_file(path: str) -> str:
    """Return a byte-level fingerprint for one code or raw-data dependency."""
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def provenance_hashes() -> dict:
    """Fingerprint every local file that numerically determines this fit."""
    relpaths = [
        'run_mouse_ode_fit.py',
        os.path.join('core', 'data_mouse.py'),
        os.path.join('core', 'formula_data.py'),
        os.path.join('core', 'media_db.py'),
        os.path.join('core', 'ode_model.py'),
        os.path.join('core', 'fitting.py'),
        os.path.join('core', 'identifiability.py'),
        os.path.join('GradStuff_Cosenza-main', 'DBO_Data', 'BO_data.txt'),
        os.path.join('GradStuff_Cosenza-main', 'DBO_Data', 'BO_outputs.txt'),
        os.path.join('GradStuff_Cosenza-main', 'MOBO_Data', 'X.txt'),
        os.path.join('GradStuff_Cosenza-main', 'MOBO_Data', 'Y.txt'),
    ]
    return {
        rel.replace('\\', '/'): sha256_file(os.path.join(ROOT, rel))
        for rel in relpaths
    }


def main():
    t_start = time.time()

    def active_names(use_mu_base):
        return [M.NAMES[i] for i in M.free_indices(
            fit_fish=False, use_mu_base=use_mu_base, fit_basal_death=BASAL_DEATH)]

    res = {'meta': {'schema_version': 3, 'analysis': 'mouse_ode_fit',
                    'completed': False,
                    'drop_failed_zeros': bool(DROP_ZEROS),
                    'fit_basal_death': bool(BASAL_DEATH),
                    'fit_hill': bool(M.FIT_HILL),
                    'primary_config': F.PRIMARY_CONFIG, 'primary_k': F.PRIMARY_K,
                    'maxiter': MAXITER, 'popsize': POPSIZE, 'seed': SEED,
                    'null_draws': NDRAW, 'ks': list(KS),
                    #  ★ สมมติฐานสองข้อที่ทำ sensitivity ได้ (แก้ 2026-08-23)
                    'confluent_density_per_cm2': MDB.CONFLUENT_DENSITY_PER_CM2,
                    'bsa_fraction_of_protein': MDB.BSA_FRACTION,
                    'r_cosenza': F.R_COSENZA, 't_assay': F.T_ASSAY,
                    #  ★ ความแรงของโทษ L2 ต้องอยู่ใน metadata เพราะมันกำหนดว่า
                    #    พารามิเตอร์ถูกดึงเข้าหาค่าเริ่มต้น X0 แรงแค่ไหน (ดู MODEL_SPEC §5.3)
                    'l2': float(os.environ.get('FIT_L2', 1.0)),
                    'environment': environment_fingerprint(),
                    'source_sha256': provenance_hashes(),
                    # Store evaluated values, not merely environment-variable names.
                    # This makes a result self-describing even when defaults change.
                    'media_constants': {
                        'pbs_osmolality_mOsm_per_kg': float(MDB.PBS_mOsm),
                        'mobo_trace_metals_dilution': float(
                            MDB.MOBO_TRACE_METALS_DILUTION_INFERRED),
                        'bsa_fraction_of_fbs_total_protein': float(MDB.BSA_FRACTION),
                        'fbs_surrogate_mg_per_mL': {
                            k: float(v) for k, v in MDB.FBS_MG_PER_ML.items()},
                        'mobo_trace_metals_1x_mg_per_L': {
                            k: float(v) for k, v in
                            MDB.MOBO_TRACE_METALS_1X_MG_PER_L.items()},
                    }},
           'null': {}, 'cv': {}, 'final': {}}

    # A full run takes long enough that an interrupted process used to waste every
    # completed fold.  FIT_RESUME_PARTIAL=1 now reloads the atomic ``.partial``
    # checkpoint and skips entries already present.  The scientific settings are
    # checked before reuse so a checkpoint from another protocol cannot be mixed in.
    resume = os.environ.get('FIT_RESUME_PARTIAL', '').strip().lower() in (
        '1', 'on', 'true')
    partial_path = OUT + '.partial'
    if resume and os.path.exists(partial_path):
        with open(partial_path, encoding='utf-8') as fh:
            old = json.load(fh)
        expected = res['meta']
        for field in ('schema_version', 'analysis', 'drop_failed_zeros',
                      'fit_basal_death', 'fit_hill', 'primary_config',
                      'primary_k', 'maxiter', 'popsize', 'seed', 'null_draws',
                      'ks', 'confluent_density_per_cm2',
                      'bsa_fraction_of_protein', 'r_cosenza', 't_assay', 'l2',
                      'source_sha256', 'media_constants'):
            if old.get('meta', {}).get(field) != expected.get(field):
                raise RuntimeError(
                    'checkpoint incompatible at %s: %r != %r' % (
                        field, old.get('meta', {}).get(field), expected.get(field)))
        if old.get('meta', {}).get('completed'):
            raise RuntimeError('checkpoint is already marked completed')
        res = old
        print('ดำเนินต่อจาก checkpoint -> %s' % partial_path)

    print("=" * 92)
    print("0) การตั้งค่าของการรันนี้")
    print("=" * 92)
    print("  ตัดแถวศูนย์ของ MOBO : %s" % ('ตัด (drop)' if DROP_ZEROS else 'เก็บไว้ (keep)'))
    print("  ปล่อย d_base ให้ fit : %s" % ('ใช่' if BASAL_DEATH else 'ไม่'))
    if (not DROP_ZEROS) and (not BASAL_DEATH):
        print("  *** คำเตือน: เก็บแถวศูนย์ไว้แต่ไม่ปล่อย d_base -> mu >= 0 เสมอ")
        print("      โมเดลจะเอื้อมไปหาแถวที่ผลเป็นศูนย์ไม่ได้เลย ***")
    print("  r = N0/K_cap          : %.6g  (confluent density %.4g /cm2)"
          % (F.R_COSENZA, MDB.CONFLUENT_DENSITY_PER_CM2))
    print("  สัดส่วนอัลบูมินใน FBS  : %.3f" % MDB.BSA_FRACTION)
    print("  ผลลัพธ์ -> %s" % OUT)

    print()
    print("=" * 92)
    print("1) ข้อมูล และน้ำหนักที่คำนวณจากข้อมูล")
    print("=" * 92)
    #  ตรวจแบบรันจริงว่ามีช่องไหน "คำนวณค่ามาแล้วไม่มีสมการไหนอ่าน" หรือไม่
    chan = M.assert_channels_consistent()
    live = {c: v for c, v in chan.items() if v['rel_change'] > 0}
    zero = sorted(c for c, v in chan.items() if v['rel_change'] <= 0)
    print("  ตรวจช่องแบบรันจริง: ผ่าน (ไม่มีช่องตายที่ไม่ได้ประกาศไว้)")
    print("    ช่องที่ mu ตอบสนอง %d/%d | ช่องที่ไม่ตอบสนองเลยแต่ประกาศไว้แล้ว: %s"
          % (len(live), len(chan), zero if zero else '—'))
    if live:
        cmin = min(live, key=lambda c: live[c]['rel_change'])
        print("    ช่องที่ไวน้อยที่สุดในบรรดาที่ตอบสนอง: %s = %.2e"
              % (cmin, live[cmin]['rel_change']))

    raw = RMF.build_dataset()
    W = F.derive_is_weights(raw)
    rel = F.assay_reliability(raw)
    print("\n  ความน่าเชื่อถือของแต่ละ assay (triad estimator):")
    for ds, v in rel.items():
        print("    %-5s %s" % (ds, "  ".join("IS%s rho=%.2f" % (k, x)
                                             for k, x in sorted(v['rho_triad'].items()))))
    rel_proxy = F.is01_reliability_proxy(raw)
    print("  IS0-IS1 reliability reference (Spearman-Brown proxy) = %.4f" % rel_proxy)
    print("  -> เป็นค่าอ้างอิงเชิงความไวภายใต้สมมติฐาน **ไม่ใช่เพดานสัมบูรณ์**")
    print("     IS0 = Passage 2 (6 วัน) และ IS1 = Passage 1 (3 วัน) ไม่ใช่ technical")
    print("     replicate ที่แลกเปลี่ยนกันได้ โมเดลทำคะแนนสูงกว่านี้ได้โดยไม่ขัดทฤษฎี")

    res['meta'].update({
        'is_weights': {"%s|IS%d" % (k[0], k[1]): v for k, v in W.items() if len(k) == 2},
        'is_weights_uncapped': {"%s|IS%d" % (k[1], k[2]): v
                                for k, v in W.items() if len(k) == 3},
        'assay_reliability': rel,
        'is01_reliability_proxy': rel_proxy,
        'n_params_by_mu_base': {str(mb): len(active_names(mb)) for mb in MUBASES},
        'raw_rows': int(len(raw)),
        'raw_rows_by_dataset_IS': {"%s|IS%d" % (a, b): int(n) for (a, b), n
                                   in raw.groupby(['dataset', 'IS']).size().items()},
    })

    variants = RMF.mouse_variants()
    if ONLY:
        keep = [v.strip() for v in ONLY.split(',')]
        variants = {k: v for k, v in variants.items() if k in keep}
        assert variants, "ไม่พบ variant: %s" % ONLY
    datasets = {}
    for tag in variants:
        d = RMF.build_variant_dataset(raw, W, tag)
        datasets[tag] = d
        n_hi = int(F.eval_mask_of(d).sum())
        print("  %-16s แถวฝึก %3d | สูตร %3d | น้ำหนักรวม %7.1f | **แถวที่ใช้วัดผล %d**"
              % (tag, len(d), d.form_id.nunique(), d.w.sum(), n_hi))
    res['meta']['datasets'] = {
        t: dict(rows=int(len(d)), formulations=int(d.form_id.nunique()),
                effective_n=float(d.w.sum()),
                scored_rows_high_fidelity=int(F.eval_mask_of(d).sum()))
        for t, d in datasets.items()}

    print()
    print("=" * 92)
    print("2) null ของเมตริก (predictor สุ่มต่อสูตร ผ่านโปรโตคอลเดียวกันเป๊ะ)")
    print("=" * 92)
    for tag, d in datasets.items():
        res['null'].setdefault(tag, {})
        def _rebuild_null(train_ids, _tag=tag):
            return RMF.build_training_conditioned_dataset(raw, _tag, train_ids)
        for k in KS:
            if str(k) in res['null'][tag]:
                print("  %-16s k=%d  มีใน checkpoint แล้ว -> ข้าม" % (tag, k))
                continue
            n = F.null_cv(d, k, ndraw=NDRAW, rebuild=_rebuild_null)
            res['null'][tag][str(k)] = n
            print("  %-16s k=%d  R2 null: mean %+.3f  p95 %+.3f  max %+.3f | rho null mean %+.3f"
                  % (tag, k, n['R2_mean'], n['R2_p95'], n['R2_max'], n['rho_mean']))
        atomic_dump(res, OUT)

    print()
    print("=" * 92)
    print("3) cross-validation ของโมเดลจริง")
    print("=" * 92)
    for tag, d in datasets.items():
        for mb in MUBASES:
            key = "%s|mu_base=%s" % (tag, mb)
            res['cv'].setdefault(key, {})
            for k in KS:
                if str(k) in res['cv'][key]:
                    print("\n  --- %s  k=%d มีใน checkpoint แล้ว -> ข้าม" % (key, k))
                    continue
                t0 = time.time()
                print("\n  --- %s  k=%d" % (key, k))
                def _rebuild(train_ids, _tag=tag):
                    return RMF.build_training_conditioned_dataset(raw, _tag, train_ids)
                _sink = {} if (SAVE_OOF and k == F.PRIMARY_K) else None
                out = F.cv(d, k, use_mu_base=mb, maxiter=MAXITER, popsize=POPSIZE,
                           seed=SEED, rebuild=_rebuild, use_basal_death=BASAL_DEATH,
                           oof_sink=_sink)
                if _sink:
                    _oof_path = os.path.join(
                        OUT_DIR, 'mouse_oof_predictions_%s.csv' % _TAG)
                    pd.DataFrame(_sink).to_csv(_oof_path, index=False,
                                               encoding='utf-8')
                    print("      บันทึกค่าทำนายนอกกลุ่มรายแถว -> %s" % _oof_path)
                out['seconds'] = time.time() - t0
                nl = res['null'][tag][str(k)]
                out['R2_excess_over_null'] = out['R2_hi'] - nl['R2_mean']
                out['rho_excess_over_null'] = out['rho_hi'] - nl['rho_mean']
                #  ★ ชื่อคีย์ต้องบอกให้ชัดว่าเป็น reference ไม่ใช่ ceiling
                out['R2_over_is01_reliability_reference'] = (
                    out['R2_hi'] / rel_proxy if rel_proxy > 0 else np.nan)
                res['cv'][key][str(k)] = out
                print("      => R2(hi) %+.3f (fold SD %.3f, SE %.3f) | rho(hi) %+.3f | "
                      "เหนือ null %+.3f | n_scored %d | %.0f s"
                      % (out['R2_hi'], out['R2_hi_sd'], out['R2_hi_se'], out['rho_hi'],
                         out['R2_excess_over_null'], out['n_hi_total'], out['seconds']))
                atomic_dump(res, OUT)

    print()
    print("=" * 92)
    print("4) fit สุดท้ายบนข้อมูลทั้งหมด")
    print("=" * 92)
    for tag, d in datasets.items():
        for mb in MUBASES:
            key = "%s|mu_base=%s" % (tag, mb)
            if key in res['final']:
                print("  %-30s มีใน checkpoint แล้ว -> ข้าม" % key)
                continue
            y = d['y_c'].to_numpy(float); w = d['w'].to_numpy(float)
            grp = d['affine_group'].to_numpy()
            p, l = F.fit(d, y, w, grp, use_mu_base=mb,
                         maxiter=MAXITER * 2, popsize=POPSIZE, seed=SEED,
                         use_basal_death=BASAL_DEATH)
            active_params = active_names(mb)
            at_bound = [n for n in active_params
                        if abs(p[n] - M.LO[M.IDX[n]]) < 1e-9 * max(1, M.LO[M.IDX[n]])
                        or abs(p[n] - M.HI[M.IDX[n]]) < 1e-6 * M.HI[M.IDX[n]]]
            ident = ID.report(p, d, F.R_COSENZA, F.T_ASSAY,
                              use_fish_terms=False, use_mu_base=mb,
                              use_basal_death=BASAL_DEATH)
            res['final'][key] = {
                'loss': l,
                #  ★ บันทึกเฉพาะพารามิเตอร์ที่ **fit จริง** เพื่อไม่ให้ใครนับผิด
                'params_fitted': {n: float(p[n]) for n in active_params},
                #  ค่าที่ตรึงไว้ ต้องบันทึกด้วยเพื่อให้ทำซ้ำได้ แต่แยกคีย์ให้ชัด
                'params_fixed_at_default': {
                    n: float(p[n]) for n in M.MOUSE_PARAMS if n not in active_params},
                'n_params_fitted': len(active_params),
                'n_at_bound': len(at_bound), 'names_at_bound': at_bound,
                'identifiability': {
                    'n_free': int(ident['n_free']), 'rank': int(ident['rank']),
                    'delta_msqr': {n: float(v) for n, v
                                   in zip(ident['names'], ident['delta'])},
                    'no_information': list(ident['dead']),
                    'collinear_pairs': [[a, b, float(g)] for a, b, g
                                        in ident['collinear_pairs'][:20]],
                }}
            print("  %-30s loss %.5f | fit จริง %d ตัว | ชนขอบ %d ตัว %s"
                  % (key, l, len(active_params), len(at_bound), at_bound))
            print("      identifiability: rank %d/%d | ไม่มีข่าวสารเลย: %s"
                  % (ident['rank'], ident['n_free'], ident['dead'] or '—'))
            if ident['collinear_pairs']:
                a, b, g = ident['collinear_pairs'][0]
                print("      คู่ที่แยกกันยากที่สุด %s <-> %s  gamma = %.0f" % (a, b, g))
            atomic_dump(res, OUT)

    res['meta']['total_seconds'] = time.time() - t_start
    res['meta']['completed'] = True
    atomic_dump(res, OUT)
    print("\nเสร็จใน %.0f วินาที -> %s" % (res['meta']['total_seconds'], OUT))


if __name__ == '__main__':
    main()
