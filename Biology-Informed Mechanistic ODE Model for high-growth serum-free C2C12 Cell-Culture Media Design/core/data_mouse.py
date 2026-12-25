# -*- coding: utf-8 -*-
"""
core/data_mouse.py — โหลดข้อมูล Cosenza (DBO + MOBO) ให้อยู่ใน "หน่วยจริง" ชุดเดียวกัน
================================================================================
สิ่งที่ไฟล์นี้แก้จากโค้ดเดิม (ดู GROUND_TRUTH.md §4 ; บันทึกการตรวจเก่าอยู่ใน archive/)

1. **แก้บั๊กสเกล DBO vs MOBO**
   โค้ดเดิม: DBO หารด้วย MOL_MAX แล้ว clip [0,1] ; MOBO ใช้ค่า x ดิบ [0,1] ตรง ๆ
   ผลคือ "normalized 1.0" ของสองฝั่งเป็นคนละความเข้มข้น — IL-6 ต่างกัน 17,857 เท่า,
   FGF2 ต่างกัน 571 เท่า, EGF 143 เท่า พารามิเตอร์ตัวเดียวถูกบังคับให้อธิบายทั้งสองสเกล
   ที่นี่: ทั้งสองฝั่งใช้กติกาเดียวกัน  conc = x × Conc.Max  แล้วแปลงเป็น µM

2. **คิดการเจือจางด้วย PBS 25 %**
   ทั้ง 6-well และ 96-well มีอาหาร 75 % ของปริมาตรรวม -> เซลล์เห็น 0.75 × ค่าในตาราง

3. **IS = การทดลองจริง 4 แบบ ไม่ใช่ค่าที่ GP ทำนาย** (Cosenza 2022 Table 2)
   IS0 = Passage 2 (นับเซลล์, 6-well, 6 วัน)   IS1 = Passage 1 (นับเซลล์, 6-well, 72 ชม.)
   IS2 = AlamarBlue (96-well, 72 ชม.)          IS3 = LIVE stain (96-well, 72 ชม.)

4. **ยุบสูตรที่ซ้ำกันเป๊ะ** ให้เหลือจุดข้อมูลเดียว (ไม่ใช่แค่ GroupKFold)

5. **โหลด Y_var และจำนวน replicate มาด้วย** และใช้เป็นน้ำหนักจริงในแบบ
   `E_cosenza_invvar` (w = 1/Var ของค่าเฉลี่ย **ในหน่วยของ y_c** ตามวิธีของ Cosenza เอง)
   ส่วนแบบ A/B/C/D ใช้น้ำหนักรายระดับ IS ที่ derive_is_weights() คำนวณให้
   -> ทั้งสองแนวทางรันคู่กันเพื่อให้เห็นว่าข้อสรุปไวต่อการเลือกน้ำหนักหรือไม่

6. **จำนวนรีเพลิเคตของ DBO ขึ้นกับรูปแบบเพลต ไม่ใช่ค่าเดียวทั้งชุด** (แก้ 2026-08-22)
   Cosenza 2022 §2.2 เขียนว่า 6-well มี "three replicates" ส่วน 96-well มี
   "four replicates and two control wells" -> IS0/IS1 = 3 , IS2/IS3 = 4
   รุ่นก่อนตั้ง n_rep = 3 ทั้งชุด ทำให้ Var(ค่าเฉลี่ย) ของ 160 แถวผิดไป 4/3 เท่า

7. **แถวที่ผลเป็นศูนย์ทั้งแถวของ MOBO เป็นการตัดสินใจ ไม่ใช่ข้อเท็จจริง** (แก้ 2026-08-22)
   ดูเหตุผลเต็มใน load_raw() -> ควบคุมด้วย MOUSE_DROP_FAILED_ZEROS และต้องรายงาน
   ผลทั้งสองแบบเสมอ
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd

from . import media_db as MDB

_HERE = os.path.dirname(os.path.abspath(__file__))
GRAD = os.path.normpath(os.path.join(_HERE, '..', 'GradStuff_Cosenza-main'))

# ── ชื่อช่องโมเลกุลกลางของโปรเจกต์ (ใช้เหมือนกันทุกสปีชีส์) ────────────────────
#   หน่วย: µM ทุกช่อง ยกเว้นที่ระบุใน CHANNEL_UNITS
CHANNELS = [
    # growth factors / receptor ligands  (µM)
    'FGF2', 'EGF', 'HGF', 'PDGF', 'IL6', 'LIF', 'Ins', 'IGF1', 'Tf',
    'TGFb1', 'TGFb3', 'PEDF',
    # nutrients / energy (µM)
    'Glc', 'Gal', 'Gln', 'Pyr', 'EAA', 'NEAA',
    #   Gal = กาแลกโตส : DMEM ใช้กลูโคส -> 0 ในหนู ; L-15 ใช้กาแลกโตส -> >0 ในปลา
    # micronutrients / antioxidants (µM)
    'AA', 'SS', 'Glutath', 'Ethan',
    # steroids (µM)
    'Hydro', 'Dexa', 'Prog', 'E2',
    # ions (µM)
    'Mg', 'NaCl',
    'Fe_free',    # เหล็กอิสระ : Cosenza ไม่เคยเติม -> 0 ในหนู ; ปลาเติม FeSO4
    # สารผสม — คงหน่วยเดิม
    'Albu',       # mg/mL   (AlbuMAX / BSA + ไขมันที่ผูกอยู่)
    'LipidFBS',   # mg/mL   ★ ไขมันที่มากับ FBS — DBO เท่านั้น
    'LipidSup',   # ×stock  ★ Fat supplement ของ MOBO — MOBO เท่านั้น
    'FBS',        # % v/v
    'Vit',        # ×stock  (DMEM supplement fraction in DBO; custom stock in MOBO)
    'DNA',        # ×stock  (MOBO เท่านั้น)
    'Salt',       # ×stock  (MOBO เท่านั้น)
    'Metals',     # ×stock  (MOBO เท่านั้น)
    # ★ ออสโมลาริตีของเกลือที่โมเดลไม่มีช่องแยก + PBS ที่ใช้เจือจาง
    #   จำเป็นเพราะถ้าไม่นับ ออสโมลาริตีของหนูจะต่ำกว่าจริง ~150 mOsm อย่างเป็นระบบ
    #   (NaHCO3 ของ DMEM = 88 mOsm , PBS 25% = 72 mOsm)
    'Osm_extra',  # mOsm
]
# ★ แยก LipidFBS / LipidSup ออกจากกัน เพราะหน่วยคนละอย่าง (mg/mL vs ×stock)
#   การรวมไว้ช่องเดียวแบบโค้ดเดิมทำให้พารามิเตอร์ตัวเดียวอ่านสองหน่วย = ผิด
CHANNEL_UNITS = {c: 'uM' for c in CHANNELS}
CHANNEL_UNITS.update({'Albu': 'mg/mL', 'LipidFBS': 'mg/mL', 'LipidSup': 'x_stock',
                      'FBS': '%v/v', 'Vit': 'x_stock', 'DNA': 'x_stock',
                      'Salt': 'x_stock', 'Metals': 'x_stock',
                      'Osm_extra': 'mOsm'})
# หมายเหตุ: เดิมมี `CHANNEL_AVAILABILITY` ที่ **พิมพ์ไว้ด้วยมือ** ว่าช่องไหนมีเฉพาะชุดไหน
#   ลบทิ้งแล้ว เพราะ (ก) ไม่มีใครเรียกใช้ (ข) เป็นการประกาศ ไม่ใช่การวัด
#   ตอนนี้ใช้ `core/identifiability.py` ซึ่ง **วัดจริง** จากเมทริกซ์ความไวที่จุดที่ fit ได้
#   แล้วบันทึกผลลง results_new/mouse_fit_*.json คีย์ 'identifiability'

#  พื้นความแปรปรวนของ Cosenza — MOBO_Solver.py:42,54
#      min_var_standardized = 0.02
#      Y_var_ = torch.clamp(Y_var_, min = min_var_standardized)
#  กันไม่ให้แถวที่บังเอิญได้รีเพลิเคตใกล้กันมาก ได้น้ำหนักมหาศาลจนกลบทุกแถว
#  ★ นิยามอยู่ที่นี่ที่เดียว (เดิมพิมพ์ซ้ำใน run_mouse_fit.py และ formula_data.py)
MIN_VAR_COSENZA = 0.02

IS_META = {
    0: dict(name='Passage 2', assay='cell count (trypan blue)', plate='6-well',
            n_seed=60000, t_hours=72, note='วัดหลังหว่านใหม่รอบที่ 2 (รวม 6 วัน)'),
    1: dict(name='Passage 1', assay='cell count (trypan blue)', plate='6-well',
            n_seed=60000, t_hours=72, note='ตรงกับสมการ N(72) มากที่สุด'),
    2: dict(name='AlamarBlue', assay='mitochondrial activity', plate='96-well',
            n_seed=2000, t_hours=72, note='สัญญาณเคมี ไม่ใช่จำนวนเซลล์'),
    3: dict(name='LIVE stain', assay='nuclear fluorescence', plate='96-well',
            n_seed=2000, t_hours=72, note='สัญญาณเรืองแสง ไม่ใช่จำนวนเซลล์'),
}


# ════════════════════════════════════════════════════════════════════════════
# การแตกองค์ประกอบ — DBO
# ════════════════════════════════════════════════════════════════════════════
def _fbs_contribution_uM(fbs_percent: float) -> dict:
    """สิ่งที่ FBS x %v/v ใส่เข้าไปในแต่ละช่อง (µM ยกเว้นที่ระบุ)

    ═══ ทำไมกลับมาแตกองค์ประกอบ FBS อีกครั้ง ═══════════════════════════════
    รอบก่อนเราเลิกแตก เพราะ Cosenza เขียนว่า FBS เป็น "undefined serum"
    และค่าที่โค้ดรุ่นเก่าใช้เป็นค่าเฉลี่ยจากวรรณกรรมที่ตรวจสอบไม่ได้

    แต่การไม่แตกทำให้เกิดปัญหาที่ร้ายแรงกว่า — ตรวจแล้วพบว่าในปลาตะกรับ
        แขน RTK      = 0 %   (ไม่มีอินซูลิน IGF-1 ทรานสเฟอร์รินเลย)
        แขนไซโตไคน์  = 0 %
    -> พารามิเตอร์ 14 จาก 56 ตัวที่ fit มาจากหนู **ไม่ถูกใช้เลย**
    ซึ่งทำลายแก่นของงาน เพราะเราอ้างว่าถ่ายทอดกลไกสัญญาณข้ามสปีชีส์

    ทางออกที่โค้ดใช้: ใบวิเคราะห์ Gibco lot 1883442 เป็น **surrogate** ที่สืบย้อน
    และตรวจความสอดคล้องภายในได้ (ทรานสเฟอร์ริน x 2 = TIBC ต่างกัน 1 %), พร้อม
    ค่าเฉลี่ย growth-factor ของ Cytiva Defined FBS. Cosenza ใช้ BioWest ไม่ใช่ Gibco/
    Cytiva จึงห้ามเรียกค่าพวกนี้ว่าองค์ประกอบที่วัดใน experiment; ดู evidence status
    รายบรรทัดใน media_db SECTION 4 และการวิเคราะห์ความไว.

    ★ ตรวจ algebra ของ surrogate: ทรานสเฟอร์ริน 1.849 mg/mL ให้ความจุจับเหล็ก
      4.65 µM ที่ FBS 10 %, ตรงกับ TIBC ของ CoA 4.60 µM. นี่ไม่ยืนยัน BioWest lot.
    """
    fv = fbs_percent / 100.0          # สัดส่วนปริมาตร
    F = MDB.FBS_MG_PER_ML
    out = {c: 0.0 for c in CHANNELS}
    # โปรตีน/เปปไทด์/โมเลกุลเล็ก -> µM
    for chan, sp in [('Tf', 'Transferrin'), ('Ins', 'Insulin'), ('IGF1', 'IGF1'),
                     ('EGF', 'EGF'), ('FGF2', 'FGF2'), ('PDGF', 'PDGF_BB'),
                     ('HGF', 'HGF'), ('IL6', 'IL6'), ('TGFb1', 'TGFb1'),
                     ('Glc', 'Glucose'), ('Gln', 'Gln'), ('Pyr', 'Pyruvate_Na'),
                     ('Hydro', 'Hydrocortisone'), ('E2', 'Estradiol'),
                     ('Prog', 'Progesterone'), ('Glutath', 'Glutathione'),
                     ('SS', 'Na2SeO3'), ('AA', 'AscorbicAcid')]:
        out[chan] = MDB.mg_per_mL_to_uM(fv * F[sp], sp)
    # กรดอะมิโนรวม: วรรณกรรมให้เป็นมวลรวมของกลุ่ม ไม่ได้แจกแจงรายตัว [วรรณ]
    mw_eaa = np.mean([MDB.MW[a] for a in MDB.EAA_MEMBERS])
    mw_neaa = np.mean([MDB.MW[a] for a in MDB.NEAA_MEMBERS])
    out['EAA'] = fv * F['_EAA_total'] / mw_eaa * 1.0e6
    out['NEAA'] = fv * F['_NEAA_total'] / mw_neaa * 1.0e6
    # สารผสม -> คงหน่วยมวล
    out['Albu'] = fv * F['BSA']                              # mg/mL [คำนวณ]
    out['LipidFBS'] = fv * (F['Cholesterol'] + F['Triglycerides'])   # mg/mL [วัด]
    out['FBS'] = fbs_percent                                 # เก็บค่า %v/v ไว้เป็นช่องหนึ่ง
    # ★ ออสโมลาลิตีใช้ค่าที่ **วัดจริง** ไม่ต้องคำนวณจากองค์ประกอบ
    #   (การคำนวณจะนับไม่ครบ เพราะซีรัมมีสารอีกมากที่เราไม่ได้ใส่ในโมเดล)
    #
    # ★★ แก้การนับซ้ำ ★★
    #   ค่าออสโมลาลิตีที่วัดได้ (323 mOsm/kg) เป็น **ยอดรวมของสารทุกตัวในซีรัม** อยู่แล้ว
    #   แต่ osmolarity_mOsm() ยังเอาช่อง Glc/Gln/Pyr/EAA/NEAA/AA/Glutath/Ethan/NaCl/Mg
    #   ที่ _fbs_contribution_uM ใส่ไว้ ไปบวกซ้ำอีกรอบ -> ซีรัมถูกนับสองครั้งบางส่วน
    #   วิธีที่ถูกคือให้ Osm_extra ของซีรัม = (ยอดที่วัดได้) ลบ (ส่วนที่ช่องโมเลกุลจะบวกเอง)
    #   เพื่อให้ผลรวมสุดท้ายเท่ากับค่าที่วัดได้พอดี ไม่ขาดไม่เกิน
    #   ขนาดที่แก้: 1.66 mOsm ที่ FBS 10 % (0.45 % ของอาหารปลา ~369 mOsm)
    osm_from_channels = (2.0 * out['NaCl'] + 3.0 * out['Mg']
                         + sum(out[k] for k in ('Glc', 'Gal', 'Gln', 'Pyr', 'EAA',
                                                'NEAA', 'AA', 'Glutath', 'Ethan'))) / 1000.0
    out['Osm_extra'] = (fv * MDB.FBS_MEASURED_DIRECT['osmolality_mOsm_per_kg']
                        - osm_from_channels)
    return out


def decompose_dbo_row(x_norm: dict, medium_fraction: float = 0.75) -> dict:
    """DBO 1 แถว (ค่า normalized 0-1) -> โปรไฟล์โมเลกุลในหน่วยจริง

    ขั้นตอน
    1. x_normalized × DBO_MAX  -> ความเข้มข้นในอาหาร (mg/mL หรือ %v/v)
    2. + พื้นหลัง DMEM supplement 54.3 %v/v
    3. + สิ่งที่ FBS ใส่เข้ามา
    4. × medium_fraction (0.75) เพราะในหลุมมี PBS ปน 25 %
    """
    m = {c: 0.0 for c in CHANNELS}

    # ── 1) สารที่เติมตรง ────────────────────────────────────────────────────
    raw = {k: float(x_norm.get(k, 0.0)) * MDB.DBO_MAX[k] for k in MDB.DBO_COLS}
    chan_of = {'T': 'Tf', 'I': 'Ins', 'SS': 'SS', 'AA': 'AA', 'Glu': 'Glc',
               'Gluta': 'Gln', 'H': 'Hydro', 'D': 'Dexa', 'P': 'Prog',
               'Esd': 'E2', 'Ethan': 'Ethan', 'Glutath': 'Glutath'}
    for col, chan in chan_of.items():
        sp = MDB.DBO_SPECIES[col]
        m[chan] += MDB.mg_per_mL_to_uM(raw[col], sp)
    m['Albu'] += raw['Albu']            # mg/mL (AlbuMAX = สารผสม)
    # ★ GlutaMAX = L-alanyl-L-glutamine : ไฮโดรไลซ์แล้วได้ Ala + Gln อย่างละ 1 โมล
    #   เทอมบนใส่ฝั่งกลูตามีนไปแล้ว ตรงนี้ต้องใส่อะลานีนที่ปล่อยออกมาเข้ากลุ่ม NEAA ด้วย
    #   (Ala อยู่ใน NEAA_MEMBERS) มิฉะนั้นจะนับกรดอะมิโนขาดไปครึ่งหนึ่งของสิ่งที่เติมจริง
    m['NEAA'] += MDB.mg_per_mL_to_uM(raw['Gluta'], 'AlaGln')

    # ── 2) พื้นหลัง DMEM supplement ─────────────────────────────────────────
    f = MDB.DMEM_SUPPLEMENT_FRACTION
    g = MDB.amino_acid_groups_uM(MDB.DMEM_SUPP_uM_at_1x)
    m['EAA'] += g['EAA'] * f
    m['NEAA'] += g['NEAA'] * f
    m['Gln'] += g['Gln'] * f            # = 0 (DMEM supplement ไม่มี glutamine)
    # ★ เหล็กจาก ferric nitrate ของ DMEM — เคยตกหล่น
    #   สำคัญมากเพราะ g_Fe เป็นเกตที่ **คูณ** อัตราการเจริญทั้งก้อน ถ้าเหล็ก = 0 -> mu = 0
    #   และเหล็กจาก DMEM (0.248 µM) มากกว่าเหล็กที่มากับทรานสเฟอร์รินของ FBS 10 % หลายสิบเท่า
    m['Fe_free'] += (MDB.DMEM_SUPP_uM_at_1x.get('FeNO3_9H2O', 0.0)
                     + MDB.DMEM_SUPP_uM_at_1x.get('FeSO4_7H2O', 0.0)) * f
    m['Mg'] += (MDB.DMEM_SUPP_uM_at_1x.get('MgSO4', 0.0)
                + MDB.DMEM_SUPP_uM_at_1x.get('MgCl2', 0.0)) * f
    m['NaCl'] += MDB.DMEM_SUPP_uM_at_1x.get('NaCl', 0.0) * f
    m['Vit'] += f                       # ×(วิตามินของ DMEM 1x) : DMEM supplement ที่ 54.3 %
    # เกลือที่โมเดลไม่มีช่องแยก (NaHCO3, KCl, CaCl2, ฟอสเฟต) -> ส่งผ่าน Osm_extra
    m['Osm_extra'] += MDB.osm_of_unmodelled_salts(MDB.DMEM_SUPPLEMENT_MG_PER_L) * f

    # ── 3) FBS ─────────────────────────────────────────────────────────────
    fbs = raw['FBS']                    # % v/v
    for k, v in _fbs_contribution_uM(fbs).items():
        if k == 'FBS':
            m[k] = v
        else:
            m[k] += v

    # ── 4) การเจือจางด้วย PBS ───────────────────────────────────────────────
    for k in m:
        m[k] *= medium_fraction
    # ★ PBS ที่เหลือ 25 % **ไม่ใช่น้ำเปล่า**; ค่า 295 mOsm มาจาก surrogate Gibco PBS CoA
    m['Osm_extra'] += (1.0 - medium_fraction) * MDB.PBS_mOsm
    return m


# ════════════════════════════════════════════════════════════════════════════
# การแตกองค์ประกอบ — MOBO  (serum-free)
# ════════════════════════════════════════════════════════════════════════════
def decompose_mobo_row(x_norm: dict, medium_fraction: float = 0.75) -> dict:
    """MOBO 1 แถว (ค่า normalized 0-1) -> โปรไฟล์โมเลกุลในหน่วยจริง

    กติกา: conc = x × MOBO_MAX   (ยืนยันจาก Table 1 + MOBO_Solver.py bounds[0][:17]=0.1)
    MOBO ไม่มี FBS, ไม่มี albumin, ไม่มี hydrocortisone/dexamethasone, ไม่มี IGF-1,
    ไม่มี ethanolamine, ไม่มี glutathione  (ยืนยันจากรายชื่อ 26 คอลัมน์)
    """
    m = {c: 0.0 for c in CHANNELS}
    raw = {k: float(x_norm.get(k, 0.0)) * MDB.MOBO_MAX[k] for k in MDB.MOBO_COLS}

    molar = {'SS': 'SS', 'AA': 'AA', 'Gluc': 'Glc', 'Glut': 'Gln',
             'Pyruvate': 'Pyr', 'NaCl': 'NaCl', 'I': 'Ins', 'T': 'Tf',
             'FGF2': 'FGF2', 'TGFb1': 'TGFb1', 'EGF': 'EGF', 'P': 'Prog',
             'Estra': 'E2', 'IL6': 'IL6', 'LIF': 'LIF', 'TGFb3': 'TGFb3',
             'HGF': 'HGF', 'PDGF': 'PDGF', 'PEDF': 'PEDF'}
    for col, chan in molar.items():
        m[chan] += MDB.mg_per_mL_to_uM(raw[col], MDB.MOBO_SPECIES[col])
    # ★ GlutaMAX ปล่อย Ala เท่าโมล -> เข้ากลุ่ม NEAA (เหมือนฝั่ง DBO)
    m['NEAA'] += MDB.mg_per_mL_to_uM(raw['Glut'], 'AlaGln')

    # กลุ่ม stock หลายสาร: Appendix C.1 ของวิทยานิพนธ์ Cosenza (2022) ระบุ
    # เอกลักษณ์และสูตร stock แล้ว แต่ช่องเหล่านี้ยังคงเป็น x_stock เพราะแต่ละกลุ่ม
    # มีหลายโมเลกุลและไม่มี scalar โมลาร์เดียวที่รักษาความหมายทางชีวเคมีได้
    m['Vit'] += raw['V']
    m['DNA'] += raw['DNA']
    m['Salt'] += raw['Salt']
    m['Metals'] += raw['Metals']
    m['LipidSup'] += raw['Fat']         # ×stock — คนละหน่วยกับ LipidFBS จึงแยกช่อง

    # EAA/NEAA แปลงได้โดยตรง: Appendix ระบุทั้งสูตรเคมีและความแรง stock ที่ซื้อ
    # (MEM-NEAA 100x และ MEM-EAA 50x). ค่าคงที่ใน media_db เป็นองค์ประกอบ 1x
    # หลังหาร stock factor แล้ว จึงไม่ต้องอาศัยสมมติฐาน "เท่ากับ DMEM 1x" อีก
    neaa = MDB.amino_acid_groups_uM(MDB.medium_to_uM(MDB.MOBO_NEAA_1X_MG_PER_L))
    eaa = MDB.amino_acid_groups_uM(MDB.medium_to_uM(MDB.MOBO_EAA_1X_MG_PER_L))
    m['EAA'] += (eaa['EAA'] + neaa['EAA']) * raw['EAA']
    m['NEAA'] += neaa['NEAA'] * raw['NEAA'] + eaa['NEAA'] * raw['EAA']

    # เหล็กของ MOBO มาทาง trace-metal stock. Table C.5 ตรงกับสูตร DMEM/F-12
    # 100x ทีละเกลือ จึงแปลงเป็น 1x ได้เชิงสโตอิชิโอเมทรี; สถานะของ factor 100x
    # ยังเป็น INFERRED และต้องรายงาน/ทดสอบความไว ไม่ใช่เรียกว่า measured.
    fe1x = MDB.medium_to_uM(MDB.MOBO_TRACE_METALS_1X_MG_PER_L)
    m['Fe_free'] += (fe1x.get('FeNO3_9H2O', 0.0)
                     + fe1x.get('FeSO4_7H2O', 0.0)) * raw['Metals']

    # NaHCO3 2.44 mg/mL ในทุกสูตรของ MOBO (Cosenza 2023 Table 1 note)
    m['Osm_extra'] += MDB.osm_of_unmodelled_salts({'NaHCO3': 2440.0})
    m['FBS'] = 0.0
    for k in m:
        m[k] *= medium_fraction
    m['Osm_extra'] += (1.0 - medium_fraction) * MDB.PBS_mOsm
    return m


# ════════════════════════════════════════════════════════════════════════════
# LOADER
# ════════════════════════════════════════════════════════════════════════════
def _formulation_key(arr: np.ndarray, prefix: str) -> np.ndarray:
    return np.array([prefix + '|' + '|'.join(np.round(r, 10).astype(str)) for r in arr])


#  จำนวนรีเพลิเคตของ DBO ต่อระดับ IS (Cosenza 2022 §2.2 — อ้างตรงตัว)
#    "For the high-fidelity IS, 750 ul of cell suspension containing 60,000 cells
#     were placed in a six well plate (three replicates) with 2.25 ml of the test
#     medium. For low-fidelity IS, 25 ul ... in 96 well plates (four replicates
#     and two control wells without cells) with 75 ul of the test medium."
DBO_N_REP_BY_IS = {0: 3, 1: 3, 2: 4, 3: 4}

#  ค่าปริยายของการตัดแถวศูนย์ = **ไม่ตัด** (แก้ 2026-08-23 ตามหลักฐานใน load_raw)
#  ตั้ง MOUSE_DROP_FAILED_ZEROS=1 เพื่อรันการวิเคราะห์ความไวแบบตัดศูนย์
_DROP_ZEROS_DEFAULT = os.environ.get(
    'MOUSE_DROP_FAILED_ZEROS', '0').strip().lower() not in ('0', 'off', 'false', 'no')


def load_raw(drop_failed_zeros: bool | None = None, verbose: bool = True) -> pd.DataFrame:
    """คืนตาราง long: 1 แถว = 1 การวัด (สูตร × IS)

    คอลัมน์: dataset, form_id, IS, y, y_var, n_rep, + ช่องโมเลกุลทั้งหมด

    ═══ drop_failed_zeros — การตัดสินใจที่ต้องรายงาน ไม่ใช่ข้อเท็จจริง ═══════
    ไฟล์ Y ของ MOBO มี 24 แถวที่ทุกรีเพลิเคตเป็น 0 พอดี (93 เซลล์)

    เหตุผลที่ **เคย** ใช้อ้างว่า 0 คือ "รหัสการทดลองล้มเหลว":
        "ไม่มีแถวไหนที่ 0 ปนกับค่าจริงเลย -> เป็นรหัสแน่นอน"
    ★ เหตุผลนี้ **ไม่ถูกต้องเชิงตรรกะ** : ถ้าอาหารสูตรหนึ่งเลี้ยงเซลล์ไม่ขึ้นจริง
      ทุกรีเพลิเคตก็จะได้ 0 เหมือนกันหมดอยู่ดี รูปแบบ "ศูนย์ทั้งแถว" จึงเข้ากันได้
      กับทั้งสองสมมติฐาน และแยกไม่ออก

    หลักฐานที่ **ค้าน** การตีความว่าเป็นรหัสความล้มเหลว (คำนวณสดใน validate_source_data.py):
      สูตรที่การนับเซลล์เป็นศูนย์มี proxy assay ต่ำกว่าสูตรอื่นอย่างมีนัยสำคัญ
      (Mann--Whitney ทางเดียว p=0.00049 สำหรับ IS2 และ 0.00032 สำหรับ IS3),
      และการเก็บศูนย์ทำให้ความสอดคล้อง IS0--IS1 สูงขึ้น (r² 0.278 -> 0.495).
      อย่างไรก็ตาม 2 ใน 5 สูตรที่ศูนย์ทั้งสอง passage มี proxy สูงกว่า percentile 25,
      จึงยังแยก “ศูนย์ชีวภาพ” กับ “รหัสล้มเหลว” ไม่ได้เด็ดขาด.
    และ **Cosenza เองเก็บแถวเหล่านี้ไว้** (MOBO_Solver.py:35-36 ใช้ Y_df ทั้งก้อน)

    ผลของการตัด: หายไป 24 แถว โดยเป็นการนับเซลล์ 15 แถว (IS0 10 , IS1 5)
      = 26 % ของ IS0 ทั้งหมดในชุด MOBO และเป็นสูตรที่ **แย่ที่สุด** ทั้งหมด
      -> เป็นการตัดข้อมูลที่เอนเข้าข้างโมเดล และเป็นสาเหตุเดียวที่ทำให้ d_base
         ระบุค่าไม่ได้

    ★★ ค่าปริยายเปลี่ยนเป็น **เก็บศูนย์ (False)** เมื่อ 2026-08-23 ★★
    เดิมปริยายเป็น True "เพื่อความเข้ากันได้ย้อนหลัง" ซึ่งเป็นเหตุผลเชิงกระบวนการ
    ไม่ใช่เชิงหลักฐาน  ตอนนี้มีหลักฐานจากการรันจริงแล้วว่าการเก็บศูนย์ไว้
    **ดีกว่าในทุกค่า k ทั้ง R² และ ρ และเสถียรกว่า** (ดู GROUND_TRUTH.md §4.4)
    และถูกต้องตามหลักการมากกว่า (ไม่ตัดสูตรที่แย่ที่สุดทิ้ง) จึงเป็นค่าปริยาย
    -> ผลของทุกสคริปต์จึงอยู่บนโปรโตคอลเดียวกันโดยอัตโนมัติ ไม่ต้องพึ่งการตั้ง env
    ตั้ง MOUSE_DROP_FAILED_ZEROS=1 เพื่อทำการวิเคราะห์ความไวแบบเดิม (ตัดศูนย์)

    ⚠ เมื่อเก็บศูนย์ไว้ ต้องเปิด use_basal_death / fit_basal_death ด้วย มิฉะนั้น
      mu >= 0 เสมอ และโมเดลจะเอื้อมไปหาแถวศูนย์ไม่ได้เลย
      -> run_mouse_ode_fit.py ตั้งค่าปริยายของธงนั้นให้ตามนโยบายนี้อัตโนมัติแล้ว
    """
    if drop_failed_zeros is None:
        drop_failed_zeros = _DROP_ZEROS_DEFAULT
    recs = []

    # ── DBO ────────────────────────────────────────────────────────────────
    X = np.loadtxt(os.path.join(GRAD, 'DBO_Data', 'BO_data.txt'))
    Y = np.loadtxt(os.path.join(GRAD, 'DBO_Data', 'BO_outputs.txt'))
    xi, isd, ym, yv = X[:, :-1], X[:, -1].astype(int), Y[:, 0], Y[:, 1]
    keys = _formulation_key(xi, 'DBO')
    for i in range(len(xi)):
        row = dict(zip(MDB.DBO_COLS, xi[i]))
        mol = decompose_dbo_row(row)
        recs.append(dict(dataset='DBO', form_id=keys[i], IS=int(isd[i]),
                         y=float(ym[i]), y_var=float(yv[i]),
                         n_rep=DBO_N_REP_BY_IS[int(isd[i])], **mol))

    # ── MOBO ───────────────────────────────────────────────────────────────
    XM = np.loadtxt(os.path.join(GRAD, 'MOBO_Data', 'X.txt'))
    with open(os.path.join(GRAD, 'MOBO_Data', 'Y.txt'), encoding='utf-8') as fh:
        rows = [[float(v) for v in ln.strip().split('\t') if v.strip() != '']
                for ln in fh]
    xm, ism = XM[:, :-1], XM[:, -1].astype(int)
    maxc = max(len(r) for r in rows)
    Ydf = pd.DataFrame([r + [np.nan] * (maxc - len(r)) for r in rows])
    n_zero_cells = int((Ydf == 0.0).sum().sum())
    if drop_failed_zeros:
        Ydf = Ydf.replace(0.0, np.nan)
    # ★ ใช้ ddof=1 ให้ตรงกับ MOBO_Solver.py (pandas .std() เป็น ddof=1)
    # ⚠ แต่ **ค่าเฉลี่ย/SD จะตรงกับของ Cosenza ก็ต่อเมื่อ drop_failed_zeros=False**
    #   เพราะ .stack() ตัด NaN ทิ้ง  ตัวเลขจริงที่วัดได้:
    #     เก็บศูนย์ (แบบ Cosenza) : mean 0.51819  std 0.46359
    #     ตัดศูนย์ (แบบเดิมของเรา): mean 0.54289  std 0.46016   -> ค่าเฉลี่ยต่างกัน 4.8 %
    #   ผลกระทบถูกดูดกลืนเกือบหมดโดย z-score ต่อ (dataset, IS) ใน finalize()
    #   แต่ต้องเขียนไว้ให้ชัดว่า **ไม่ได้ตรงกับ Cosenza ทุกจุด** ตอนตัดศูนย์
    cm = float(Ydf.stack().mean())
    cs = float(Ydf.stack().std())
    Ystd = (Ydf - cm) / cs
    y_row = Ystd.mean(axis=1)
    yv_row = Ystd.var(axis=1)
    nrep_row = Ystd.notna().sum(axis=1)
    keysm = _formulation_key(xm, 'MOBO')
    n_failed = 0
    for i in range(len(xm)):
        if not np.isfinite(y_row.iloc[i]):
            n_failed += 1
            continue
        row = dict(zip(MDB.MOBO_COLS, xm[i]))
        mol = decompose_mobo_row(row)
        recs.append(dict(dataset='MOBO', form_id=keysm[i], IS=int(ism[i]),
                         y=float(y_row.iloc[i]),
                         y_var=float(yv_row.iloc[i]) if np.isfinite(yv_row.iloc[i]) else np.nan,
                         n_rep=int(nrep_row.iloc[i]), **mol))

    df = pd.DataFrame(recs)
    if verbose:
        print("[data_mouse] DBO %d rows | MOBO %d rows (drop failed %d) -> total %d"
              % ((df.dataset == 'DBO').sum(), (df.dataset == 'MOBO').sum(),
                 n_failed, len(df)))
        print("             MOBO failed-zero cells = %d ; standardisation mean=%.4f std=%.4f"
              % (n_zero_cells, cm, cs))
        print("             unique formulations = %d" % df.form_id.nunique())
        for lev in sorted(df.IS.unique()):
            s = df[df.IS == lev]
            print("             IS=%d  %-12s n=%3d  formulations=%3d"
                  % (lev, IS_META[lev]['name'], len(s), s.form_id.nunique()))
    return df


def finalize(df: pd.DataFrame,
             use_is: tuple = (0, 1),
             merge_is01: bool = True,
             low_fid_weight: float = 0.0,
             verbose: bool = True,
             yc_train_ids=None) -> pd.DataFrame:
    """แปลงตาราง long -> ชุดข้อมูลสุดท้ายที่จะป้อนโมเดล

    use_is        : IS ที่ถือเป็นข้อมูลหลัก (น้ำหนัก 1.0)
    merge_is01    : รวม IS0 กับ IS1 ของสูตรเดียวกันเป็นจุดเดียว
                    (ตัด systematic offset ของแต่ละ assay ออกก่อนเฉลี่ย)
    low_fid_weight: น้ำหนักของ IS ที่ไม่ได้อยู่ใน use_is  (0 = ไม่ใช้เลย)

    ทำไมต้องตัด offset ก่อนเฉลี่ย:
      ทดสอบแบบจับคู่พบว่า Passage 2 ต่ำกว่า Passage 1 อย่างเป็นระบบใน MOBO
      (mean diff −0.67, paired t p = 0.017) การเฉลี่ยดิบ ๆ จะทำให้สูตรที่มีทั้งสอง
      การวัด ถูกดึงลงเทียบกับสูตรที่มีการวัดเดียว
    """
    d = df.copy()
    # พาทุกช่องที่มีจริงไปด้วย (รวมช่องเฉพาะสปีชีส์ที่ผู้เรียกเติมเข้ามา)
    _meta = {'dataset', 'form_id', 'IS', 'y', 'y_var', 'n_rep', 'y_c', 'w',
             'affine_group', 'n_meas', 'var_mean', 'y_sd_group'}
    chans = [c for c in d.columns if c not in _meta]

    # ── ตัด offset/สเกลของแต่ละ (dataset, IS) ให้อยู่บนแกนกลางเดียวกัน ─────
    #   จำเป็นเพราะแต่ละ assay มีอคติของตัวเอง (Cosenza เขียนเป็น δ(x,m) ใน GP ของเขา)
    #
    #   ★ yc_train_ids : เซตของ form_id ที่อยู่ใน train fold
    #     ถ้าไม่ส่งมา จะใช้ทุกแถวคำนวณ mu/sd ซึ่ง **รั่ว** เพราะแถว test มีส่วน
    #     กำหนดค่าเป้าหมายของตัวเอง  ตอนทำ cross-validation ต้องส่งมาเสมอ
    #     ถ้ากลุ่มไหนมีแถว train < 2 ให้หยุดทันที ห้ามถอยไปใช้ทุกแถว เพราะนั่น
    #     เท่ากับนำ target ของ test fold มาคำนวณ preprocessing โดยตรง
    d['y_c'] = np.nan
    d['y_sd_group'] = np.nan
    for (_ds, _lev), g in d.groupby(['dataset', 'IS']):
        src = g
        if yc_train_ids is not None:
            src = g[g.form_id.isin(yc_train_ids)]
            if len(src) < 2:
                raise ValueError(
                    "train fold มีข้อมูลไม่พอสำหรับ target standardization: "
                    "%s|IS%s มีเพียง %d แถว (ต้องมีอย่างน้อย 2); "
                    "ห้ามใช้ข้อมูล test เป็น fallback" % (_ds, _lev, len(src)))
        mu, sd = src.y.mean(), src.y.std(ddof=1)
        sd_used = float(sd) if sd > 1e-12 else 1.0
        d.loc[g.index, 'y_c'] = (g.y - mu) / sd_used
        d.loc[g.index, 'y_sd_group'] = sd_used

    # ── (1) ข้อมูลหลัก: รวม IS ที่เลือกไว้ ให้เหลือ 1 จุดต่อสูตร ──────────────
    #  ── ความแปรปรวนของ "ค่าเฉลี่ย" ของแต่ละแถว ──────────────────────────
    #  จำเป็นสำหรับการถ่วงน้ำหนักแบบ 1/ความแปรปรวน ซึ่งเป็นวิธีที่ Cosenza ใช้จริง
    #  (MOBO_Solver.py ป้อน Y_var เข้า FixedNoiseGaussianLikelihood)
    #  Var(ค่าเฉลี่ยของรีเพลิเคต) = ความแปรปรวนระหว่างรีเพลิเคต / จำนวนรีเพลิเคต
    #
    #  ★★ แก้ 2026-08-22 — บั๊กหน่วย ★★
    #  เป้าหมายที่โมเดล fit จริงคือ `y_c` ไม่ใช่ `y`  โดย y_c = (y - mu_g)/sd_g
    #  ดังนั้น Var(y_c) = Var(y) / sd_g^2  ซึ่ง sd_g **ต่างกันในแต่ละกลุ่ม
    #  (dataset x IS)**  รุ่นก่อนใช้ 1/Var(y) เป็นน้ำหนักโดยตรง จึงถ่วงน้ำหนัก
    #  ข้ามกลุ่มผิดอย่างเป็นระบบ (กลุ่มที่ sd ใหญ่ถูกให้น้ำหนักมากเกินไป)
    #
    #  ★ ตำแหน่งของพื้นความแปรปรวน: MOBO_Solver.py:42,54 clamp **y_var**
    #    (ความแปรปรวนระหว่างรีเพลิเคต) ที่ 0.02 -> ต้อง clamp ที่นั่น ไม่ใช่ที่
    #    Var(ค่าเฉลี่ย)  รุ่นก่อน clamp ผิดตำแหน่ง ทำให้พื้นแรงกว่าที่ตั้งใจ ~n เท่า
    #
    #  ⚠ ข้อแตกต่างจาก Cosenza ที่ต้องเขียนในบทความ: เขาป้อน y_var ดิบเข้า
    #    FixedNoiseGaussianLikelihood โดย **ไม่หารด้วย n** (จึงเป็นความแปรปรวน
    #    ของการวัดเดี่ยว ไม่ใช่ของค่าเฉลี่ย) ที่นี่หารด้วย n เพราะ y ที่เราใช้คือ
    #    ค่าเฉลี่ยของรีเพลิเคตจริง ๆ
    _yv = d['y_var'].clip(lower=MIN_VAR_COSENZA)
    d['var_mean'] = _yv / d['n_rep'].clip(lower=1) / d['y_sd_group'] ** 2

    hi = d[d.IS.isin(use_is)].copy()
    if merge_is01 and len(hi):
        agg = {c: 'first' for c in chans}
        agg.update({'y_c': 'mean', 'y': 'mean', 'n_rep': 'sum', 'dataset': 'first'})
        #  ★ ต้องพา var_mean ข้ามการรวม IS0+IS1 ไปด้วย ไม่งั้นแถววัดผลจะไม่มี
        #    ความแปรปรวน -> ได้น้ำหนัก 0 -> หายไปจากการฝึกทั้งหมด
        #    ค่าเฉลี่ยของ m ค่าที่เป็นอิสระกัน มีความแปรปรวน = Σ Var_i / m²
        agg['var_mean'] = lambda v: float(np.sum(np.asarray(v, float))
                                          / max(len(v), 1) ** 2)
        hi_m = hi.groupby('form_id', as_index=False).agg(agg)
        hi_m['IS'] = hi.groupby('form_id')['IS'].apply(
            lambda s: '+'.join(str(v) for v in sorted(set(s)))).values
        hi_m['n_meas'] = hi.groupby('form_id').size().values
        hi = hi_m
    else:
        hi['IS'] = hi['IS'].astype(str)
        hi['n_meas'] = 1
    hi['w'] = 1.0
    # กลุ่มสำหรับ affine: ข้อมูลหลักทั้งหมดอยู่บนแกน z เดียวกันแล้ว -> กลุ่มเดียวต่อ dataset
    hi['affine_group'] = hi['dataset'] + '|HI'

    parts = [hi]

    # ── (2) ข้อมูล fidelity ต่ำ: **ห้ามรวมกับข้อมูลหลัก** เก็บเป็นแถวแยก ────────
    #     เพราะเป็นคนละ assay (สัญญาณเคมี/เรืองแสง ไม่ใช่จำนวนเซลล์)
    #     ให้ affine ของตัวเองต่อ (dataset × IS) และน้ำหนักต่ำ
    if low_fid_weight > 0:
        lo = d[~d.IS.isin(use_is)].copy()
        lo['IS'] = lo['IS'].astype(str)
        lo['n_meas'] = 1
        lo['w'] = low_fid_weight
        lo['affine_group'] = lo['dataset'] + '|IS' + lo['IS']
        parts.append(lo)

    out = pd.concat(parts, ignore_index=True, sort=False)

    if verbose:
        n_hi = int((out.w == 1.0).sum())
        print("[finalize] use_is=%s  merge=%s  low_fid_w=%.3g" %
              (list(use_is), merge_is01, low_fid_weight))
        print("           ข้อมูลหลัก (นับเซลล์จริง) : %d จุด / %d สูตร"
              % (n_hi, out[out.w == 1.0].form_id.nunique()))
        if low_fid_weight > 0:
            print("           ข้อมูล fidelity ต่ำ       : %d จุด / %d สูตร (น้ำหนัก %.3g)"
                  % (len(out) - n_hi, out[out.w < 1.0].form_id.nunique(), low_fid_weight))
        print("           รวม %d แถว | กลุ่ม affine: %s"
              % (len(out), sorted(out.affine_group.unique())))
    return out.reset_index(drop=True)


if __name__ == '__main__':
    import sys
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    pd.set_option('display.width', 250)
    df = load_raw()

    print("\n" + "=" * 90)
    print("ตรวจสอบสเกล: ช่วงของแต่ละช่องในหน่วยจริง (ควรทับกันระหว่าง DBO กับ MOBO)")
    print("=" * 90)
    print("%-8s %-8s %14s %14s %14s %14s" % ('channel', 'unit', 'DBO min', 'DBO max', 'MOBO min', 'MOBO max'))
    for c in CHANNELS:
        a = df[df.dataset == 'DBO'][c]
        b = df[df.dataset == 'MOBO'][c]
        print("%-8s %-8s %14.4g %14.4g %14.4g %14.4g"
              % (c, CHANNEL_UNITS[c], a.min(), a.max(), b.min(), b.max()))

    print("\n" + "=" * 90)
    print("ชุดข้อมูลสุดท้ายแต่ละแบบ")
    print("=" * 90)
    for tag, kw in [('A: IS0+IS1 หลัก, IS2/3 น้ำหนัก 0.1',
                     dict(use_is=(0, 1), merge_is01=True, low_fid_weight=0.1)),
                    ('B: IS0+IS1 เท่านั้น',
                     dict(use_is=(0, 1), merge_is01=True, low_fid_weight=0.0))]:
        print("\n--- " + tag)
        finalize(df, **kw)
