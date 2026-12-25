# -*- coding: utf-8 -*-
"""
core/media_db.py — SINGLE SOURCE OF TRUTH for every medium composition, in REAL units.
================================================================================
ทุกตัวเลขในไฟล์นี้สืบย้อนไปยังเอกสารต้นฉบับได้ (ดู GROUND_TRUTH.md) ห้ามใส่ค่าที่เดาเอง
ถ้าค่าไหนไม่มีในเอกสาร ต้องทำเครื่องหมาย ASSUMED และอธิบายเหตุผล

หน่วยมาตรฐานของโปรเจกต์
------------------------
* สารที่แปลงเป็นโมลได้  -> **µM (micromolar)** ทุกช่อง ทุกสปีชีส์ ทุกชุดข้อมูล
* สารที่แปลงไม่ได้ (สารผสม) -> คงหน่วยเดิม และประกาศไว้ใน NON_MOLAR_UNITS
    - FBS               : % v/v
    - AlbuMAX           : mg/mL  (BSA + ไขมัน เป็นสารผสม)
    - Lipid             : mg/mL  (cholesterol + fatty acids)
    - DMEM supplement   : % v/v
    - MOBO group stocks : ×stock (NEAA/EAA/V/Salt/Metals/DNA/Fat)

ทำไมต้องเป็นหน่วยจริง
---------------------
ค่า K ในสมการ Hill/Michaelis-Menten คือ "ความเข้มข้นที่ให้ผลครึ่งหนึ่งของผลสูงสุด"
เป็นปริมาณทางกายภาพที่มีหน่วย ถ้าใช้หน่วย normalized ([0,1] เทียบ max ของการทดลองหนึ่ง)
ค่า K จะเปลี่ยนไปตาม design ของการทดลองนั้น เทียบกับวรรณกรรมไม่ได้ และถ่ายโอนข้ามสปีชีส์ไม่ได้
"""
from __future__ import annotations
import os

# ════════════════════════════════════════════════════════════════════════════
# SECTION 0 — น้ำหนักโมเลกุล (g/mol)
# ════════════════════════════════════════════════════════════════════════════
# กรดอะมิโนใช้ค่าของ "รูปกรดอิสระ (free base)" เสมอ
# ค่าที่ทำเครื่องหมาย [L15] ยืนยันตรงกับคอลัมน์ MW ใน
# paused_fish_track/Spotted_scat_data/L-15 component.txt (งานปลาที่พักไว้)
MW = {
    # ── กรดอะมิโน (free base) ──────────────────────────────────────────────
    'Gly':  75.07,   # [L15] 75
    'Ala':  89.09,   # [L15] 89
    'Arg': 174.20,   # [L15] 174
    'Asn': 132.12,   # [L15] 132  (anhydrous)
    'Asp': 133.10,
    'Cys': 121.16,   # [L15] 121
    'Glu': 147.13,
    'Gln': 146.15,   # [L15] 146
    'His': 155.15,   # [L15] 155
    'Ile': 131.17,   # [L15] 131
    'Leu': 131.17,   # [L15] 131
    'Lys': 146.19,   # [L15] 146
    'Met': 149.21,   # [L15] 149
    'Phe': 165.19,   # [L15] 165
    'Pro': 115.13,
    'Ser': 105.09,   # [L15] 105
    'Thr': 119.12,   # [L15] 119
    'Trp': 204.23,   # [L15] 204
    'Tyr': 181.19,   # [L15] 181
    'Val': 117.15,   # [L15] 117
    # ── รูปเกลือ/ไฮเดรตที่พบในสูตร DMEM (ใช้แปลงมวล -> โมลของกรดอิสระ) ────────
    'Arg_HCl':        210.66,
    'Cystine_2HCl':   313.22,   # ให้ Cys 2 โมลต่อ 1 โมล
    'His_HCl_H2O':    209.63,
    'Lys_HCl':        182.65,
    'Tyr_2Na_2H2O':   261.20,
    # ★ L-cysteine-HCl-H2O — รูปที่ Gibco DMEM/F-12 (11320) ระบุในฉลาก
    #   เดิมโค้ดแปลง 17.56 mg/L ด้วย MW ของกรดอิสระ (121.16) -> 144.9 uM
    #   ค่าที่ถูกคือ 17.56 / 175.63 x 1000 = 100.0 uM  (เดิมสูงเกินไป 45 %)
    'Cys_HCl_H2O':    175.63,
    # ★ L-asparagine monohydrate — รูปที่ Sigma L-15 (L4386) ระบุ
    #   250 mg/L / 150.13 = 1665 uM  (เดิมใช้ 132.12 anhydrous -> 1892 uM สูงเกิน 13.6 %)
    'Asn_H2O':        150.13,
    # ★★ GlutaMAX = L-alanyl-L-glutamine (ไดเปปไทด์) C8H15N3O4
    #    Cosenza 2022 Table 1 เขียนชื่อองค์ประกอบว่า "Glutamine (GlutaMAX)"
    #    หลักฐานเชิงตัวเลขที่ปิดประเด็นว่าต้องใช้ MW ของไดเปปไทด์ ไม่ใช่ของกลูตามีนอิสระ:
    #      คอลัมน์ control ของ Cosenza 2022 Table 3 และ Cosenza 2023 Table 2
    #      ระบุตรงกันทั้งสองเปเปอร์ว่า Gluta = 0.43 mg/mL
    #        0.43 / 217.22 = 1.98 mM  ~= 2 mM  = GlutaMAX 1x พอดี
    #                                   (Gibco GlutaMAX-I stock 100x = 200 mM)
    #        0.43 / 146.15 = 2.94 mM  = ไม่ตรงกับความเข้มข้นมาตรฐานใด ๆ
    #        (DMEM มาตรฐาน = 4 mM = 0.584 mg/mL ซึ่งก็ไม่ใช่ 0.43)
    #    ไดเปปไทด์ถูกไฮโดรไลซ์ได้ Ala + Gln อย่างละ 1 โมล -> ดู _DIPEPTIDE_TO_FREE
    'AlaGln':         217.22,
    # ── น้ำตาล / พลังงาน ──────────────────────────────────────────────────
    'Glucose':        180.16,
    'Galactose':      180.16,
    'Pyruvate_Na':    110.04,
    # ── วิตามิน / สารต้านอนุมูลอิสระ ────────────────────────────────────────
    'AscorbicAcid':   176.12,
    'Na2SeO3':        172.94,   # sodium selenite
    'Glutathione':    307.32,   # reduced GSH
    'Ethanolamine':    61.08,
    'PABA':           137.14,
    'Choline_Cl':     139.62,
    'Ca_pantothenate':476.53,   # [L15] 477
    'FolicAcid':      441.40,   # [L15] 441
    'Niacinamide':    122.12,   # [L15] 122
    'Pyridoxine_HCl': 205.64,   # [L15] 206
    'Riboflavin_5P_Na':478.33,  # [L15] 478 — L-15 และ DMEM/F-12 ใช้รูปนี้
    'Riboflavin':     376.36,   # ★ DMEM 11965 ใช้ไรโบฟลาวินรูปอิสระ
    'Thiamine_MP':    442.00,   # [L15] 442 (thiamine monophosphate salt form ตามที่ระบุ)
    'Thiamine_HCl':   337.27,   # ★ DMEM 11965 / DMEM-F12 ใช้รูปไฮโดรคลอไรด์
    'Inositol':       180.16,   # [L15] 180
    # ── เกลืออนินทรีย์ ────────────────────────────────────────────────────
    'CaCl2':          110.98,   # [L15] 111 (anhydrous)
    'MgCl2':           95.21,   # [L15] 95  (anhydrous)
    'MgSO4':          120.37,   # [L15] 120 (anhydrous)
    'KCl':             74.55,   # [L15] 75
    'KH2PO4':         136.09,   # [L15] 136
    'NaCl':            58.44,   # [L15] 58
    'Na2HPO4':        141.96,
    'NaH2PO4_H2O':    137.99,   # sodium phosphate monobasic monohydrate (DMEM 11965)
   # [L15] 142
    'NaHCO3':          84.01,
    'FeNO3_9H2O':    404.00,   # Ferric nitrate nonahydrate — เกลือเหล็กของ DMEM
    'FeSO4':          151.91,   # anhydrous
    'FeSO4_7H2O':     278.01,
    # ── ฮอร์โมนสเตียรอยด์ ─────────────────────────────────────────────────
    'Hydrocortisone': 362.46,
    'Dexamethasone':  392.46,
    'Progesterone':   314.46,
    'Estradiol':      272.38,
    # ── โปรตีน / เปปไทด์  (Da) ────────────────────────────────────────────
    #    ใช้ค่ามวลของรูปที่ใช้จริงในการทดลอง (recombinant human ถ้าไม่ระบุ)
    'Insulin':      5808.0,     # bovine/human insulin
    'Transferrin': 79570.0,     # human serotransferrin
    'IGF1':         7649.0,     # human IGF-I (70 aa)
    'EGF':          6222.0,     # human EGF (53 aa)
    'FGF2':        17200.0,     # human FGF-2, 18 kDa isoform
    'PDGF_BB':     24300.0,     # homodimer
    'HGF':         84000.0,     # ASSUMED: heterodimer ~82-90 kDa, ใช้ 84 kDa
    'IL6':         20900.0,     # recombinant human IL-6 (non-glycosylated)
    'LIF':         19700.0,     # ASSUMED: recombinant human LIF ~20 kDa
    'TGFb1':       25000.0,     # mature homodimer
    'TGFb3':       25000.0,     # mature homodimer
    'PEDF':        46000.0,     # ASSUMED: SERPINF1 ~46-50 kDa
    'BSA':         66430.0,     # bovine serum albumin
    'Cholesterol':   386.65,
    # ── สารที่ใช้เฉพาะกับ Larimichthys crocea (Zhang 2024) ────────────────────
    'LinoleicAcid':  280.45,   # C18H32O2
    'VitaminE':      430.71,   # alpha-tocopherol C29H50O2
    'L_carnitine':   161.20,   # C7H15NO3
    'LipoicAcid':    206.33,   # C8H14O2S2
    'HEPES':         238.30,   # C8H18N2O4S
    'Folate':        441.40,   # = FolicAcid (ชื่อที่เปเปอร์ใช้)
}

# ช่องที่ "แปลงเป็นโมลไม่ได้" เพราะเป็นสารผสม -> คงหน่วยเดิม
#   หน่วยจริงของทุกช่องประกาศไว้ที่เดียวคือ `core/data_mouse.CHANNEL_UNITS`
#   (เดิมมี NON_MOLAR_UNITS ที่นี่อีกชุด ไม่มีใครเรียกใช้ และเสี่ยงขัดกันเอง -> ลบแล้ว)

# ════════════════════════════════════════════════════════════════════════════
# SECTION 1 — นิยามกลุ่มกรดอะมิโน (ใช้ร่วมกันทุกสปีชีส์ ห้ามนิยามซ้ำที่อื่น)
# ════════════════════════════════════════════════════════════════════════════
# เหตุผลของการแบ่ง:
#   Gln แยกเป็นช่องของตัวเอง (anaplerosis, มีสมการเฉพาะใน Module 3)
#   EAA = กรดอะมิโนจำเป็น 9 ตัว + Arg (conditionally essential) -> ป้อนเซนเซอร์ mTORC1
#   NEAA = ที่เหลือทั้งหมด -> ภาระ osmotic/metabolic (เกตความเป็นพิษ)
# หมายเหตุ: Pro และ Gly อยู่ในกลุ่ม NEAA ด้วย และมีช่องของตัวเองด้วย
#   -> ไม่ใช่การนับซ้ำ แต่เป็นสองกลไกที่อ่านโมเลกุลเดียวกัน (ภาระรวม vs กลไกจำเพาะ)
EAA_MEMBERS  = ['His', 'Ile', 'Leu', 'Lys', 'Met', 'Phe', 'Thr', 'Trp', 'Val', 'Arg']
NEAA_MEMBERS = ['Ala', 'Asn', 'Asp', 'Cys', 'Glu', 'Gly', 'Pro', 'Ser', 'Tyr']

# ════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Leibovitz's L-15  (ฐานของปลาตะกรับ)
# ที่มา: paused_fish_track/Spotted_scat_data/L-15 component.txt
#        (ตรงกับ Sigma L4386 / HiMedia AT207; งานปลาที่พักไว้)
# หน่วยในตารางต้นฉบับ: mg/L
# ════════════════════════════════════════════════════════════════════════════
L15_MG_PER_L = {
    # กรดอะมิโน (ต้นฉบับระบุเป็นรูปกรดอิสระทั้งหมด — MW ในไฟล์ยืนยัน)
    #  ★ Asn ระบุในฉลาก Sigma L4386 เป็น L-asparagine-H2O -> ใช้ MW 150.13
    'Gly': 200.0, 'Ala': 225.0, 'Arg': 500.0, 'Asn_H2O': 250.0, 'Cys': 120.0,
    'Gln': 300.0, 'His': 250.0,
    'Ile': 250.0,      # ★ ค่าทางการ = 250 (โค้ดเก่าใส่ 125 = ผิด 2 เท่า)
    'Leu': 125.0, 'Lys': 75.0, 'Met': 75.0, 'Phe': 125.0, 'Ser': 200.0,
    'Thr': 300.0, 'Trp': 20.0, 'Tyr': 300.0, 'Val': 100.0,
    # วิตามิน
    'Choline_Cl': 1.0, 'Ca_pantothenate': 1.0, 'FolicAcid': 1.0,
    'Niacinamide': 1.0, 'Pyridoxine_HCl': 1.0, 'Riboflavin_5P_Na': 0.1,
    'Thiamine_MP': 1.0, 'Inositol': 2.0,
    # เกลืออนินทรีย์
    'CaCl2': 140.0, 'MgCl2': 93.7, 'MgSO4': 97.67, 'KCl': 400.0,
    'KH2PO4': 60.0, 'NaCl': 8000.0, 'Na2HPO4': 190.0,
    # อื่น ๆ
    'Galactose': 900.0,      # ★ L-15 ไม่มีกลูโคส ใช้ galactose เป็นแหล่งพลังงาน
    'Pyruvate_Na': 550.0,
    # Phenol Red 10.0 mg/L — ตัวบ่งชี้ pH ไม่มีผลต่อการเจริญ จึงไม่ใส่ในโมเดล
}
# ★ L-15 ไม่มี: Glucose, Proline, Asp, Glu  (ยืนยันจากตารางต้นฉบับ)
#   ข้อเท็จจริงนี้สำคัญต่อกลไกฝั่งปลา: ชุด NEAA supplement เปลี่ยน Asp/Glu จาก 0
#   เป็นมี ซึ่งช่อง NEAA รวมมองไม่เห็น
#   (โค้ดเดิมอยู่ใน paused_fish_track/core/data_scat.py)
#   (เดิมเก็บเป็นลิสต์ L15_ABSENT ที่ไม่มีใครเรียกใช้ -> เปลี่ยนเป็นคอมเมนต์)

# ════════════════════════════════════════════════════════════════════════════
# SECTION 3 — DMEM (ฐานของหนู)
# ที่มา: Gibco DMEM high-glucose (11965) สูตรมาตรฐานที่ผู้ผลิตเผยแพร่
# ยืนยันความสอดคล้อง: ผลรวม Ile+Leu+Lys+Met+Phe+Thr+Trp+Val = 657 mg/L
#   ตรงกับค่า DMEM_EAA_1X = 0.657 mg/mL ที่โค้ดเดิมใช้  ✓
#   และ Gly+Cys+Ser+Tyr = 239 mg/L ตรงกับ DMEM_NEAA_1X = 0.238  ✓
# Cosenza ใช้ "DMEM supplement" = DMEM ที่ไม่มี glucose / glutamine / FBS
# ════════════════════════════════════════════════════════════════════════════
DMEM_MG_PER_L = {
    # กรดอะมิโน — ระบุเป็นรูปเกลือตามฉลากผู้ผลิต แล้วแปลงเป็นกรดอิสระใน to_micromolar()
    'Gly': 30.0,
    'Arg_HCl': 84.0,
    'Cystine_2HCl': 63.0,
    'Gln': 584.0,             # ★ ไม่มีใน DMEM supplement ของ Cosenza (ดู DMEM_SUPPLEMENT)
    'His_HCl_H2O': 42.0,
    'Ile': 105.0, 'Leu': 105.0, 'Lys_HCl': 146.0, 'Met': 30.0,
    'Phe': 66.0, 'Ser': 42.0, 'Thr': 95.0, 'Trp': 16.0,
    'Tyr_2Na_2H2O': 104.0, 'Val': 94.0,
    # วิตามิน
    'Choline_Cl': 4.0, 'FolicAcid': 4.0, 'Niacinamide': 4.0,
    #  ★ Gibco DMEM 11965 ระบุ Riboflavin (รูปอิสระ MW 376.36) ไม่ใช่เกลือ 5'-ฟอสเฟต
    #    และมี Thiamine-HCl 4 mg/L ซึ่งเดิมตกหล่นทั้งรายการ
    'Ca_pantothenate': 4.0, 'Pyridoxine_HCl': 4.0, 'Riboflavin': 0.4,
    'Thiamine_HCl': 4.0, 'Inositol': 7.2,
    # เกลือ
    'CaCl2': 200.0, 'KCl': 400.0, 'MgSO4': 97.67, 'NaCl': 6400.0,
    'NaHCO3': 3700.0,
    # ★ Gibco DMEM 11965 ระบุ Sodium Phosphate **monobasic** (NaH2PO4-H2O) 125 mg/L
    #   รุ่นก่อนใส่เป็น Na2HPO4 (dibasic) -> MW ผิด และนับ 3 อนุภาคแทน 2 ใน osmolarity
    'NaH2PO4_H2O': 125.0,
    # ★ เหล็ก — เคยตกหล่น ทั้งที่เป็นตัวเปิด/ปิดเกต g_Fe ที่คูณอัตราการเจริญทั้งก้อน
    #   Gibco DMEM (11965) มี Ferric nitrate (Fe(NO3)3·9H2O) 0.1 mg/L
    #   = 0.248 µM Fe ซึ่งอยู่ในลำดับเดียวกับเหล็กที่มากับทรานสเฟอร์รินของ FBS 10 %
    #   ถ้าไม่ใส่ อาหารไร้ซีรัมจะได้ g_Fe = 0 พอดี -> โมเดลทำนายว่าไม่โตเลย (ผิด)
    'FeNO3_9H2O': 0.1,
    # น้ำตาล
    'Glucose': 4500.0,        # ★ ไม่มีใน DMEM supplement ของ Cosenza
}
# DMEM supplement ที่ Cosenza ใช้: เอา glucose + glutamine ออก (ระบุในเปเปอร์)
DMEM_SUPPLEMENT_MG_PER_L = {k: v for k, v in DMEM_MG_PER_L.items()
                            if k not in ('Glucose', 'Gln')}
DMEM_SUPPLEMENT_FRACTION = 0.543      # 54.3 %v/v ในทุกสูตรของ Cosenza (Table 1 note)

# DMEM/F12 (1:1) — ฐานของ Larimichthys (Zhang 2024)
# ที่มา: Gibco DMEM/F-12 (11320) สูตรมาตรฐาน
DMEM_F12_MG_PER_L = {
    'Gly': 18.75, 'Ala': 4.45, 'Arg_HCl': 147.5, 'Asn': 7.5, 'Asp': 6.65,
    #  ★ Gibco 11320 ระบุ L-cysteine-HCl-H2O (ไม่ใช่กรดอิสระ) -> MW 175.63
    'Cystine_2HCl': 31.29, 'Cys_HCl_H2O': 17.56, 'Glu': 7.35, 'Gln': 365.0,
    'His_HCl_H2O': 31.48, 'Ile': 54.47, 'Leu': 59.05, 'Lys_HCl': 91.25,
    'Met': 17.24, 'Phe': 35.48, 'Pro': 17.25, 'Ser': 26.25, 'Thr': 53.45,
    'Trp': 9.02, 'Tyr_2Na_2H2O': 55.79, 'Val': 52.85,
    'Choline_Cl': 8.98, 'FolicAcid': 2.65, 'Niacinamide': 2.02,
    #  ★ Gibco 11320 ระบุ Riboflavin รูปอิสระ 0.219 mg/L (= ค่าเฉลี่ยของ DMEM 0.4
    #    กับ Ham F-12 0.038) และ Thiamine-HCl 2.17 mg/L ซึ่งเดิมตกหล่น
    'Ca_pantothenate': 2.24, 'Pyridoxine_HCl': 2.031, 'Riboflavin': 0.219,
    'Thiamine_HCl': 2.17, 'Inositol': 12.6,
    'CaCl2': 116.6, 'KCl': 311.8, 'MgCl2': 28.64, 'MgSO4': 48.84,
    'NaCl': 6995.5, 'NaHCO3': 1200.0, 'Na2HPO4': 71.02, 'KH2PO4': 62.5,
    'Glucose': 3151.0, 'Pyruvate_Na': 55.0,
    # ★ เหล็ก : DMEM/F-12 (1:1) ได้จากทั้งสองฝั่ง
    #   จาก DMEM  : Fe(NO3)3·9H2O 0.1 mg/L  -> ครึ่งหนึ่ง = 0.05
    #   จาก Ham F-12 : FeSO4·7H2O 0.834 mg/L -> ครึ่งหนึ่ง = 0.417
    #   รวมเป็นเหล็ก 0.124 + 1.500 = 1.62 µM  (มากกว่าใน DMEM ล้วน 6.6 เท่า)
    'FeNO3_9H2O': 0.05, 'FeSO4_7H2O': 0.417,
}

# ════════════════════════════════════════════════════════════════════════════
# SECTION 4 — องค์ประกอบของ FBS  (surrogate reconstruction; ไม่ใช่ lot ของ Cosenza)
#
# ที่มาหลัก: Gibco Certificate of Analysis, Fetal Bovine Serum Certified US Origin
#            Cat. 10082, Lot 1883442  (Life Technologies, Grand Island NY)
#            https://documents.thermofisher.com/TFS-Assets/LSG/certificate/
#                    Certificates-of-Analysis/1883442_10082-LSG.pdf
#
# ข้อจำกัดสำคัญที่สุด
#   Cosenza ใช้ BioWest แต่ไม่มี CoA ของ lot ที่ใช้ในแหล่งข้อมูลสาธารณะ. ใบนี้เป็น
#   **Gibco lot อื่น** จึงเป็น surrogate ที่วัดจริงสำหรับ lot นั้น ไม่ใช่ค่าที่วัดใน
#   การทดลองต้นทาง. การตรงกันของ osmolality/pH ระหว่างสเปก BioWest กับ Gibco ไม่ได้
#   พิสูจน์ว่าโมเลกุลทุกตัวเท่ากัน และห้ามเขียนว่าเป็น "lot used in the experiment".
#
# ★ CHECK ความสอดคล้องภายในของใบวิเคราะห์
#     ทรานสเฟอร์ริน 184.9 mg/dL = 23.24 µM ; แต่ละโมเลกุลจับเหล็กได้ 2 อะตอม
#     -> ความจุจับเหล็ก = 46.47 µM
#     ใบวิเคราะห์รายงาน Total Iron Binding Capacity = 257 µg/dL = 46.02 µM
#     ต่างกัน 1 %  -> ตัวเลขสองตัวนี้ยืนยันกันเอง
#
# ★ CHECK ภายใน surrogate CoA (ไม่ใช่ external validation ของ experiment)
#     TIBC ที่ 10 % = 4.60 µM อยู่ในช่วงดัชนีที่โมเดลสร้าง แต่เพราะเป็นคนละยี่ห้อ/
#     คนละ lot จึงใช้ตรวจ algebra ได้เท่านั้น ไม่ใช่ยืนยันความเข้มข้นใน BioWest lot.
#
# ระดับหลักฐานของแต่ละค่า (ต้องรายงานในเปเปอร์)
#   [วัด-surrogate] = วัดโดยตรงใน Gibco lot 1883442 ไม่ใช่ BioWest lot ของการทดลอง
#   [คำนวณ-surrogate] = คำนวณจากค่าของ surrogate ด้วยสมมติฐานที่ระบุชัด
#   [วรรณ-proxy] = ค่าเฉลี่ย HyClone Defined FBS 3 lots ของ Cytiva ไม่ใช่ยี่ห้อ/ล็อตที่ใช้จริง
#   0.0 = ไม่มีค่าที่สืบกลับได้ใน evidence table; ไม่ได้หมายความว่ารู้ว่าไม่มีในซีรัม
# ════════════════════════════════════════════════════════════════════════════
#
# ★★ กติกาที่บังคับใช้ตั้งแต่รอบนี้ (แก้ปัญหา "ตั้งค่าเองโดยไม่มีที่มา") ★★
#   ทุกค่าต้องอยู่ในหนึ่งในสามสถานะเท่านั้น
#     [วัด-surrogate] = อยู่บน Gibco CoA ที่อ้างเลขบรรทัดได้ แต่ไม่ใช่ล็อตจริงของ Cosenza
#     [วรรณ-proxy] = มีเอกสารระบุค่า แต่มาจาก FBS คนละยี่ห้อ/คนละล็อต
#     0.0     = **ไม่มีหลักฐานว่ามีอยู่** -> ต้องเป็นศูนย์ ห้ามใส่ตัวเลขที่ "ดูสมเหตุสมผล"
#   ค่าที่เคยเป็น "[วรรณ] ไม่มีค่าที่เชื่อถือได้ -> ใส่ตัวเลขไปก่อน" ถูกยกเลิกทั้งหมด
#   เหตุผลเชิงสถิติที่ทำได้โดยไม่เสียอะไร: ในชุด DBO ช่องที่มาจากซีรัมทางเดียวเป็น
#   **พหุคูณของ FBS% อย่างสมบูรณ์**
#   ★ วัดใหม่ 2026-08-22 บนโค้ดปัจจุบัน: บล็อกนั้นมี **6 ช่อง** คือ
#     FGF2 · IGF1 · Pyr · TGFb1 · LipidFBS · FBS
#     (residual สัมพัทธ์ < 1e-15 ทุกช่อง ; SVD ของบล็อกหลัง normalize ได้ rank = 1
#      ค่าเอกฐาน = [2.449, 0, 0, 0, 0, 0])
#     ตัวเลข "11 ช่อง" ในคอมเมนต์รุ่นก่อน **ค้างมาจากก่อนตั้ง EGF/PDGF/HGF/IL6 = 0**
#     และก่อนแยกว่าช่องอื่น (Tf, Ins, Glc, Gln, Hydro, E2, Prog, Glutath, SS, AA,
#     Albu) มีการเติมตรงจากคอลัมน์ออกแบบด้วย จึงไม่ได้เป็นพหุคูณของ FBS
#   จึงแยกไม่ออกจากเทอม w_FBS x MM(FBS, K_FBS) ที่มีอยู่แล้วในโมเดล
#   ⚠ FGF2 / TGFb1 / Pyr ถูก **กู้คืนความสามารถในการระบุค่า** โดยชุด MOBO ซึ่งแปร
#     ทั้งสามตัวเป็นตัวแปรออกแบบและไม่มี FBS เลย -> ยัง identify ได้ในชุดรวม
#     ต่างจาก IGF1 ที่เป็น 0 ทุกแถวใน MOBO จึงแยกไม่ออกตลอดกาล (ดู ALIASED_NOTE)
#   -> การถอดออกไม่ลดความสามารถในการฟิตหนูเลย มีผลเฉพาะตอนถ่ายทอดไปปลา
#      ซึ่งต้องรายงานตรง ๆ ว่า "อินพุต RTK ที่มากับซีรัมยังไม่ถูกวัด"
# ════════════════════════════════════════════════════════════════════════════
#  ★ สัดส่วนอัลบูมินต่อโปรตีนรวม — ตั้งทับได้ด้วยตัวแปรสภาพแวดล้อม BSA_FRACTION
#    (ใช้ทำ sensitivity ; ค่าปริยาย 0.60 = ค่าที่ประกาศไว้เดิม)
BSA_FRACTION = float(os.environ.get('BSA_FRACTION', '0.60'))

FBS_MG_PER_ML = {
    # ── [วัด] จากใบวิเคราะห์โดยตรง (เลขบรรทัดบน CoA lot 1883442) ──────────────
    'Transferrin':     1.849,      # [วัด-surrogate] #40  184.9 mg/dL
    'Glucose':         1.280,      # [วัด-surrogate] #13  128 mg/dL
    'Cholesterol':     0.340,      # [วัด-surrogate] #8   34 mg/dL
    'Triglycerides':   0.610,      # [วัด-surrogate] #41  61 mg/dL
    'Insulin':         2.59e-7,    # [วัด-surrogate] #17  7.46 µIU/mL ; 1 IU = 0.0347 mg
    'Estradiol':       3.78e-8,    # [วัด-surrogate] #16  37.80 pg/mL
    '_TotalProtein':  38.0,        # [วัด-surrogate] #39  3.8 g/dL
    # ── ข้อมูลที่ถูกตัดปลายซ้าย (left-censored) ────────────────────────────────
    #   ใบวิเคราะห์ #18 รายงาน "< 0.05 ng/mL" ซึ่งเป็น **ขีดจำกัดการตรวจวัด**
    #   ไม่ใช่ค่าที่วัดได้  ค่าจุดเดียวที่ใส่ได้โดยไม่ต้องสมมติคือขอบล่างของช่วง = 0
    #   ขอบบน (= LOD) เก็บไว้ใน FBS_CENSORED_UPPER แล้วทดสอบใน sensitivity_fbs.py
    'Progesterone':    0.0,        # [censored] 0 <= c < 0.05 ng/mL -> base case = 0
    # ── [คำนวณ] จากค่าที่วัด — เป็นสมมติฐาน ต้องเข้า sensitivity ────────────────
    #   ใบวิเคราะห์ **ไม่ได้วัดอัลบูมิน** (มีแต่ "Electrophoretic Pattern: Normal")
    #   สัดส่วน 0.60 จึงเป็นสมมติฐาน ไม่ใช่การวัด -> ดู BSA_FRACTION_OF_PROTEIN
    'BSA':            38.0 * BSA_FRACTION,  # [ASSUMED] ปริยาย 60 % ของโปรตีนรวม
    # ── [วรรณ-proxy] ค่าเฉลี่ยของ HyClone Defined FBS 3 lots, ไม่ใช่ BioWest ──
    #   Cytiva (2020), CY12584-20Jun20-DF. หน่วยในตารางต้องรักษาให้ตรง:
    #   IGF-1/TGF-beta เป็น ng/mL แต่ FGF-2 เป็น **pg/mL** (รุ่นก่อนอ่านผิด 1000 เท่า).
    'IGF1':            1.11e-4,    # 111 ng/mL
    'FGF2':            3.73e-8,    # 37.3 pg/mL = 0.0373 ng/mL
    'TGFb1':           1.26e-5,    # 12.6 ng/mL
    # ไม่มีค่าที่สืบกลับได้สำหรับ BioWest lot -> base case = 0, ไม่ใส่ค่าที่ "ดูสมเหตุผล"
    'Hydrocortisone':  0.0,
    # ── ★ ไม่มีหลักฐานว่ามีอยู่ -> 0.0 (เดิมเป็นตัวเลขที่ตั้งขึ้นเอง) ────────────
    #   EGF / PDGF-BB / IL-6 : ไม่มีบนใบวิเคราะห์ และไม่มีค่าที่อ้างอิงได้
    #     คอมเมนต์รุ่นก่อนเขียนเองว่า "ไม่มีค่าที่เชื่อถือได้" แล้วยังใส่
    #     1, 15 และ 0.02 ng/mL ตามลำดับ -> เป็นการตั้งค่าเอง ต้องถอดออก
    #   HGF : รุ่นก่อนกล่าวถึงผล ELISA แต่ไม่ได้เก็บ citation ที่ตรวจย้อนกลับได้ แล้วใส่
    #     5 ng/mL. ภายใต้กติกาปัจจุบันจึงถือว่า "ไม่มีค่าที่สืบกลับได้" และใช้ 0
    #     เป็น base case; 0 ในที่นี้ไม่ใช่ข้ออ้างว่า HGF ไม่มีอยู่จริงใน FBS.
    #   ผลกระทบที่วัดได้: ที่พื้นหลังปลาตะกรับ สามช่องนี้เคยให้ 37.2 % ของ Phi (RTK)
    #   ทั้งที่ไม่มีที่มาเลย
    'EGF':             0.0,        # ไม่มีหลักฐาน -> 0
    'PDGF_BB':         0.0,        # ไม่มีหลักฐาน -> 0
    'HGF':             0.0,        # ไม่มีค่าที่สืบกลับได้ -> base case 0
    'IL6':             0.0,        # ไม่มีหลักฐาน -> 0
    # ── ไม่มีค่า lot-specific ที่สืบกลับได้: ใช้ 0 ใน base case ─────────────
    #   รุ่นก่อนใส่ตัวเลขที่ติดป้าย [วรรณ] แต่ไม่มี citation/เอกสารต้นทางที่ตรวจซ้ำได้.
    #   การเก็บเลขเหล่านั้นต่อจะขัดกับกติกา evidence ledger จึงถอดออกอย่างเปิดเผย.
    'Gln':             0.0,
    'Pyruvate_Na':     0.0,
    'Glutathione':     0.0,
    'Na2SeO3':         0.0,
    'AscorbicAcid':    0.0,
    '_EAA_total':      0.0,
    '_NEAA_total':     0.0,
}

# ── ขอบบนของค่าที่ถูกตัดปลายซ้าย (สำหรับ sensitivity) ───────────────────────
#   ค่าจริงอยู่ในช่วง [0, ค่านี้)  base case ใช้ 0
FBS_CENSORED_UPPER = {
    'Progesterone': 5.0e-8,        # ใบวิเคราะห์ #18 "< 0.05 ng/mL"
    # Testosterone #19 "< 0.10 ng/mL" — ไม่มีช่องในโมเดล จึงไม่ใช้
}

# ── สัดส่วนอัลบูมินต่อโปรตีนรวมของ FBS (ASSUMED — ไม่มีบนใบวิเคราะห์) ────────
#   ต้องเข้า sensitivity เสมอ; Hong et al., J Biol Methods 2016, PMID 27631018,
#   DOI 10.14440/jbm.2016.129 รายงานว่า albumin เป็น 60–67 % ของโปรตีน FBS.
#   ใช้ base 0.60 และช่วง 0.50–0.70 ซึ่งครอบคลุมรายงานและเผื่อ lot/วิธีวัด.
#   ★ ตั้งทับได้ด้วย BSA_FRACTION เพื่อรัน sensitivity จริง (แก้ 2026-08-23)
#     เดิมค่านี้ประกาศไว้แต่ไม่มีทางเปลี่ยนโดยไม่แก้โค้ด จึงไม่เคยถูกทดสอบเลย
BSA_FRACTION_OF_PROTEIN = dict(base=BSA_FRACTION, lo=0.50, hi=0.70,
                               declared_base=0.60)

# ── ★ ช่องที่ถูกตั้งเป็น 0 เพราะไม่มีหลักฐาน (ต้องรายงานในบทความ) ─────────────
#   ไม่ใช่ "สมมติว่าไม่มี" แต่เป็น "ไม่มีการวัดใด ๆ ที่บอกว่ามี"
FBS_NO_EVIDENCE = {
    'EGF':     'ไม่มีบนใบวิเคราะห์ และไม่พบค่าที่อ้างอิงได้สำหรับ FBS',
    'PDGF_BB': 'ไม่มีบนใบวิเคราะห์ และไม่พบค่าที่อ้างอิงได้สำหรับ FBS',
    'IL6':     'ไม่มีบนใบวิเคราะห์ และไม่พบค่าที่อ้างอิงได้สำหรับ FBS',
    'HGF':     'ไม่มีบน surrogate CoA และไม่มีค่าที่สืบกลับได้สำหรับ FBS',
    'Hydrocortisone': 'ไม่มีบน surrogate CoA และไม่มีค่า BioWest lot-specific',
    'Gln': 'ไม่มีค่า BioWest lot-specific ที่สืบกลับได้',
    'Pyruvate_Na': 'ไม่มีค่า BioWest lot-specific ที่สืบกลับได้',
    'Glutathione': 'ไม่มีค่า BioWest lot-specific ที่สืบกลับได้',
    'Na2SeO3': 'ไม่มีค่า BioWest lot-specific ที่สืบกลับได้',
    'AscorbicAcid': 'ไม่มีค่า BioWest lot-specific ที่สืบกลับได้',
    '_EAA_total': 'ไม่มีค่า BioWest lot-specific ที่สืบกลับได้',
    '_NEAA_total': 'ไม่มีค่า BioWest lot-specific ที่สืบกลับได้',
}

# ── ค่าที่วัดได้และใช้ตรง ๆ โดยไม่ต้องแปลง ──────────────────────────────────
FBS_MEASURED_DIRECT = {
    'osmolality_mOsm_per_kg': 323.0,   # [วัด-surrogate] -> FBS 10 % ให้ 32.3 mOsm
    'TIBC_uM':                46.02,   # [วัด-surrogate] 257 µg/dL ความจุจับเหล็ก
    'pH':                      7.2,    # [วัด-surrogate]
    'Na_mM':                 140.0,    # [วัด-surrogate]
    'K_mM':                   11.40,   # [วัด-surrogate]
    'Cl_mM':                  96.0,    # [วัด-surrogate]
    'HCO3_mM':                15.0,    # [วัด-surrogate]
    'Ca_mg_per_dL':           14.00,   # [วัด-surrogate]
    'P_mg_per_dL':            10.10,   # [วัด-surrogate]
}

# ── ยี่ห้อ FBS ไม่ตรงกัน — cross-brand surrogate ที่ยังพิสูจน์การแทนกันไม่ได้ ──
#   ปัญหา: Cosenza ใช้ FBS ของ BioWest ส่วนใบวิเคราะห์ที่มีอยู่คือของ Gibco
#          ตัวเลข Gibco จึงเป็น surrogate และห้ามเรียกว่าค่า BioWest lot-specific
#
#   ตรวจแล้ว: BioWest เผยแพร่ตัวเลขจำเพาะแค่ 2 ค่าใน Technical Data Sheet
#             FT.FBSan (ครอบคลุม S1300–S1810 ทุกแหล่งกำเนิด, 31/03/2023)
#             ค่าอื่นทั้งหมดเขาบอกว่า "ดูในใบวิเคราะห์ประจำล็อต" ซึ่งไม่เปิด
#             สาธารณะ -> ไม่มีตารางองค์ประกอบของ BioWest ให้ใช้
#
#     รายการ         BioWest (สเปกโรงงาน)   Gibco (ที่ใช้)     ต่างกัน
#     ออสโมลาลิตี    322.5 ± 42.5 mOsm/kg   323.0              +0.15 %
#     pH             7.4 ± 0.6              7.2                อยู่ในช่วง
#
#   -> pH/osmolality ของ Gibco อยู่ในช่วงสเปกกว้างของ BioWest เท่านั้น
#   -> การเทียบนี้ไม่ยืนยันว่าองค์ประกอบโมเลกุลของสองยี่ห้อเท่ากัน
#   ที่มา: https://biowest.net/wp-content/uploads/2023/01/fbs-tds.pdf
FBS_BRAND_CROSSCHECK = {
    'cosenza_brand': 'BioWest',
    'coa_brand': 'Gibco',
    'osmolality_biowest_spec': (322.5, 42.5),
    'osmolality_gibco_measured': 323.0,
    'pH_biowest_spec': (7.4, 0.6),
    'pH_gibco_measured': 7.2,
    'source': 'BioWest TDS FT.FBSan v.31/03/2023',
}

# ── ความแปรผันระหว่างล็อต (จากใบวิเคราะห์ใบที่สอง Cat. A4736401) ────────────
#   โปรตีนรวม 3.8 vs 3.7 g/dL (ต่าง 2.6 %) ; ออสโมลาลิตี 323 vs 313 (ต่าง 3.1 %)
#   -> ค่าที่วัดด้วยเคมีคลินิกมีความแปรผันระหว่างล็อตต่ำ (< 5 %)
FBS_LOT_VARIATION = {'_TotalProtein': 0.05, 'osmolality': 0.03}

# ความไม่แน่นอนของค่า [วรรณ] ที่ต้องใช้ทำ sensitivity analysis
# หมายเหตุ: `FBS_UNCERTAINTY_MG_PER_ML` ถูกลบทิ้ง — ไม่มีใครเรียกใช้ และยังเก็บ
#   ค่าที่ถอดออกไปแล้ว (EGF/PDGF/HGF/IL6) ไว้ซ้ำอีกชุดหนึ่ง ซึ่งเสี่ยงต่อการหยิบ
#   ค่าเก่ากลับมาใช้โดยไม่รู้ตัว  รายการที่ต้องทำ sensitivity อยู่ที่
#   `sensitivity_fbs.UNCERTAIN` และ `sensitivity_fbs.FBS_IF_PRESENT_UPPER` ที่เดียว

# ════════════════════════════════════════════════════════════════════════════
# SECTION 5 — Cosenza DBO design space (Table 1, Cosenza 2022 Biotechnol Bioeng)
# กติกาแปลง:  conc_จริง = x_normalized × MAX   (min = 0 ทุกตัว)
# หน่วย: mg/mL ยกเว้น FBS ที่เป็น % v/v
# ════════════════════════════════════════════════════════════════════════════
DBO_COLS = ['T', 'I', 'SS', 'AA', 'Glu', 'Gluta', 'Albu',
            'FBS', 'H', 'D', 'P', 'Esd', 'Ethan', 'Glutath']

DBO_MAX = {           # ← ยืนยันตรงกับ Table 1 ทั้ง 14 ตัว
    'T':       0.026,     'I':       0.035,     'SS':      1.75e-5,
    'AA':      8.75e-3,   'Glu':    15.75,      'Gluta':   1.519,
    'Albu':    1.40,      'FBS':    17.5,       'H':       1.75e-5,
    'D':       7.0e-4,    'P':       1.75e-5,   'Esd':     8.75e-6,
    'Ethan':   6.65e-3,   'Glutath': 3.50e-3,
}
# คอลัมน์ DBO -> ชื่อโมเลกุลใน MW  (None = สารผสม ใช้หน่วยเดิม)
DBO_SPECIES = {
    'T': 'Transferrin', 'I': 'Insulin', 'SS': 'Na2SeO3', 'AA': 'AscorbicAcid',
    #  ★ 'Gluta' คือ GlutaMAX (L-alanyl-L-glutamine) ไม่ใช่กลูตามีนอิสระ — ดู MW['AlaGln']
    'Glu': 'Glucose', 'Gluta': 'AlaGln', 'Albu': None, 'FBS': None,
    'H': 'Hydrocortisone', 'D': 'Dexamethasone', 'P': 'Progesterone',
    'Esd': 'Estradiol', 'Ethan': 'Ethanolamine', 'Glutath': 'Glutathione',
}

# ════════════════════════════════════════════════════════════════════════════
# SECTION 6 — Cosenza MOBO design space (Table 1, Cosenza 2023 Eng Life Sci)
# กติกาแปลง:  conc_จริง = x_normalized × MAX
#   ยืนยัน 2 ทาง: (1) ทุกตัวใน 17 ตัวแรกมี Max/Min = 10 พอดี
#                 (2) MOBO_Solver.py:68  bounds[0][:17] = 0.1
# ════════════════════════════════════════════════════════════════════════════
MOBO_COLS = ['NEAA', 'EAA', 'V', 'Salt', 'Metals', 'DNA', 'Fat', 'SS', 'AA',
             'Gluc', 'Glut', 'Pyruvate', 'NaCl', 'I', 'T', 'FGF2', 'TGFb1',
             'EGF', 'P', 'Estra', 'IL6', 'LIF', 'TGFb3', 'HGF', 'PDGF', 'PEDF']

MOBO_MAX = {          # mg/mL ยกเว้นกลุ่ม ×stock
    'NEAA': 5.0, 'EAA': 5.0, 'V': 5.0, 'Salt': 5.0, 'Metals': 5.0,
    'DNA': 5.0, 'Fat': 5.0,                       # หน่วย ×stock
    'SS':   7.00e-5, 'AA':   0.30,   'Gluc': 13.50, 'Glut': 2.20,
    'Pyruvate': 0.30, 'NaCl': 14.0,  'I':    0.10,  'T':    0.05,
    'FGF2': 3.00e-4, 'TGFb1': 1.00e-5, 'EGF': 2.50e-5, 'P': 2.50e-5,
    'Estra': 1.25e-5, 'IL6': 6.25e-5, 'LIF': 1.25e-5, 'TGFb3': 1.60e-5,
    'HGF': 2.50e-5, 'PDGF': 2.50e-5, 'PEDF': 2.50e-5,
}
MOBO_MIN = {          # ขอบล่างของ design (17 ตัวแรก = MAX/10, ที่เหลือ = 0)
    **{k: MOBO_MAX[k] / 10.0 for k in MOBO_COLS[:17]},
    **{k: 0.0 for k in MOBO_COLS[17:]},
}
MOBO_SPECIES = {
    'NEAA': None, 'EAA': None, 'V': None, 'Salt': None, 'Metals': None,
    'DNA': None, 'Fat': None,
    #  ★ 'Glut' ของ MOBO เป็น GlutaMAX เช่นเดียวกับ 'Gluta' ของ DBO
    #    หลักฐาน: คอลัมน์ control ของ Cosenza 2023 Table 2 = 0.43 mg/mL ซึ่งตรงกับ
    #    คอลัมน์ DMEM control ของ Cosenza 2022 Table 3 เป๊ะ = GlutaMAX 1x (2 mM)
    'SS': 'Na2SeO3', 'AA': 'AscorbicAcid', 'Gluc': 'Glucose', 'Glut': 'AlaGln',
    'Pyruvate': 'Pyruvate_Na', 'NaCl': 'NaCl', 'I': 'Insulin', 'T': 'Transferrin',
    'FGF2': 'FGF2', 'TGFb1': 'TGFb1', 'EGF': 'EGF', 'P': 'Progesterone',
    'Estra': 'Estradiol', 'IL6': 'IL6', 'LIF': 'LIF', 'TGFb3': 'TGFb3',
    'HGF': 'HGF', 'PDGF': 'PDGF_BB', 'PEDF': 'PEDF',
}

# ── องค์ประกอบ stock ที่กู้จากแหล่งปฐมภูมิ ──────────────────────────────────
# Cosenza ZA. Sequential Learning Methods for the Experimental Optimization of
# Cell Culture Media for Cellular Agriculture. UC Davis dissertation (2022),
# Appendix C.1, Tables C.1--C.7.
# https://escholarship.org/uc/item/119489fc
#
# บทความวารสาร Cosenza 2023 อ้าง "Appendix 1" แต่ไฟล์เสริมไม่ได้มากับสำเนา PDF
# ในโครงการ รุ่นก่อนจึงสมมติว่า stock 1x = DMEM 1x. วิทยานิพนธ์ของผู้แต่งคนเดียวกัน
# มี appendix ฉบับเต็มและทำให้แก้สมมติฐานนั้นได้:
#   * MEM-NEAA ซื้อเป็น 100x -> หารความเข้มข้น stock ด้วย 100 เพื่อได้ 1x ในหลุม
#   * MEM-EAA ซื้อเป็น 50x   -> หารด้วย 50
# ตารางด้านล่างเก็บความเข้มข้น 1x หลังการเจือจางแล้ว (mg/L) และใช้รูปเกลือ/ไฮเดรต
# ตามที่ Appendix ระบุ เพื่อให้การแปลงเป็นโมลไม่ใช้ MW ผิดชนิด
MOBO_NEAA_1X_MG_PER_L = {
    'Gly': 7.50, 'Ala': 8.90, 'Glu': 14.70, 'Pro': 11.50,
    'Ser': 10.50, 'Asp': 13.30, 'Asn_H2O': 13.20,
    'Cys_HCl_H2O': 17.60,
}
MOBO_EAA_1X_MG_PER_L = {
    'His_HCl_H2O': 42.00, 'Ile': 52.40, 'Leu': 52.40,
    'Lys_HCl': 72.80, 'Met': 15.20, 'Phe': 33.00, 'Thr': 47.60,
    'Trp': 10.20, 'Val': 46.80, 'Tyr_2Na_2H2O': 36.00,
    'Arg_HCl': 126.40, 'Cystine_2HCl': 24.00,
}

# Tables C.3--C.7 ยืนยันเอกลักษณ์ของสารในกลุ่มเหล่านี้ แต่บทต้นทางไม่ได้ระบุ
# ปริมาตร stock ที่นิยาม 1x สำหรับ stock ทำเองทุกกลุ่มอย่างครบถ้วน จึงยังคงช่อง
# V/Salt/Metals/DNA/Fat เป็นหน่วย x_stock ในโมเดล ห้ามเรียกค่า K ของช่องเหล่านี้
# ว่าเป็นความเข้มข้นโมลาร์ของสารใดสารหนึ่ง
MOBO_GROUP_STOCK_COMPONENTS = {
    'V': ('Choline chloride', 'calcium pantothenate', 'folic acid',
          'nicotinamide', 'pyridoxine HCl', 'riboflavin', 'thiamine HCl',
          'inositol', 'biotin', 'cobalamin'),
    'Salt': ('CaCl2', 'KCl', 'MgSO4', 'MgCl2', 'Na2HPO4', 'NaH2PO4'),
    'Metals': ('ferric sulfate', 'ferric nitrate', 'zinc sulfate',
               'cupric sulfate pentahydrate'),
    'DNA': ('hypoxanthine sodium', 'putrescine dihydrochloride', 'thymidine'),
    'Fat': ('linoleic acid', 'lipoic acid'),
}

# Trace-metal stock ต้องอนุมานทั้ง factor และรูปเกลือ. Table C.5 พิมพ์ว่า "Ferric
# Sulfate" กับ "Ferric Nitrate" โดยไม่ระบุ hydrate และไม่พิมพ์ stock factor.
# แต่ตัวเลข 0.0417/0.005 mg/mL เมื่อหาร 100 ตรง DMEM/F-12 ทีละรายการ ซึ่งผู้ผลิต
# ระบุ **ferrous sulfate heptahydrate** 0.417 mg/L และ ferric nitrate nonahydrate
# 0.050 mg/L. โค้ดจึงใช้ chemical identity + factor ชุดนั้นเป็น INFERENCE ไม่ใช่
# การถอดข้อความตรงจาก Appendix และต้องเข้า sensitivity.
MOBO_TRACE_METALS_DILUTION_INFERRED = float(os.environ.get(
    'MOBO_TRACE_METALS_DILUTION', '100.0'))
MOBO_TRACE_METALS_STOCK_MG_PER_ML = {
    'FeSO4_7H2O': 0.0417, 'FeNO3_9H2O': 0.0050,
}
MOBO_TRACE_METALS_1X_MG_PER_L = {
    k: v * 1000.0 / MOBO_TRACE_METALS_DILUTION_INFERRED
    for k, v in MOBO_TRACE_METALS_STOCK_MG_PER_ML.items()
}

# ค่าใช้จ่ายจริงต่อหน่วย normalized (torchtoolbox.Compute_Cost_Media) — เรียงตาม MOBO_COLS
MOBO_COST = dict(zip(MOBO_COLS, [
    1.0e-08, 1.0e-08, 1.0e-08, 1.0e-08, 1.0e-08, 1.0e-08, 1.0e-08,
    1.0e-08, 1.0e-08, 1.0e-08, 1.0e-08, 1.0e-08, 1.0e-08,
    0.030447656, 0.003889299, 0.633400136, 0.088898265, 0.003583711,
    1.0e-08, 1.0e-08, 0.083342123, 0.015557196, 0.036981678,
    0.033336849, 0.027225094, 0.043337904]))
# ค่าใช้จ่ายของ DBO (Table 1, Cosenza 2022)
DBO_COST = {'T': 6.53e-3, 'I': 1.43e-2, 'SS': 6.4e-9, 'AA': 9.8e-6, 'Glu': 0.2,
            'Gluta': 2.09e-2, 'Albu': 4.94, 'FBS': 14.00, 'H': 1.1e-5,
            'D': 7.2e-3, 'P': 4.0e-7, 'Esd': 1.6e-6, 'Ethan': 6.1e-6,
            'Glutath': 6.0e-4, 'DMEM_supp': 2.1e-2}

# ════════════════════════════════════════════════════════════════════════════
# SECTION 7 — สภาพการเพาะเลี้ยง (ยืนยันจากเปเปอร์ต้นฉบับทั้งหมด)
# ════════════════════════════════════════════════════════════════════════════
CULTURE = {
    # ★★ หมายเหตุสำคัญเรื่อง "25 % ที่ไม่ใช่อาหาร" ★★
    #   ตัวบท Cosenza 2022 §2.2 เขียนว่า
    #     "750 ul of **cell suspension** containing 60,000 cells were placed in a
    #      six well plate (three replicates) with 2.25 ml of the test medium"
    #     "25 ul of **cell suspension** containing 2000 cells ... with 75 ul"
    #   วิทยานิพนธ์ของผู้แต่งคนเดียวกันระบุวิธีนี้ตรง ๆ (บท 5, PDF หน้า 83):
    #      96-well: 25 uL "PBS / cell inoculum" + 75 uL test medium
    #      6-well : 750 uL "PBS / cell inoculum" + 2,250 uL test medium
    #   -> ทั้งชนิดตัวพาและ medium_fraction=0.75 เป็น SOURCE FACT ไม่ใช่สมมติฐาน
    #      (Cosenza 2022 dissertation, https://escholarship.org/uc/item/119489fc)
    'cosenza_high_fid': dict(   # IS 0 (Passage 2) และ IS 1 (Passage 1)
        plate='6-well', area_cm2=9.6, n_seed=60000,
        vol_cell_suspension_uL=750, vol_medium_uL=2250, total_uL=3000,
        suspension_vehicle='PBS (documented in Cosenza 2022 dissertation, Ch. 5)',
        medium_fraction=2250 / 3000,          # = 0.75  ★ อาหารถูกเจือจาง 25 %
        n_replicates=3,                       # §2.2 "three replicates"
        t_hours=72,
    ),
    'cosenza_low_fid': dict(    # IS 2 (AlamarBlue) และ IS 3 (LIVE stain)
        plate='96-well', area_cm2=0.32, n_seed=2000,
        vol_cell_suspension_uL=25, vol_medium_uL=75, total_uL=100,
        suspension_vehicle='PBS (documented in Cosenza 2022 dissertation, Ch. 5)',
        medium_fraction=75 / 100,             # = 0.75  (เท่ากัน)
        n_replicates=4,                       # §2.2 "four replicatesและ 2 control"
        t_hours=72,
    ),
    'scat': dict(               # ปลาตะกรับ (ข้อมูลของโครงงานนี้เอง — ยืนยันโดยเจ้าของงาน)
        plate='96-well', area_cm2=0.32,
        n_seed=10000,           # 10,000 เซลล์/หลุม
        vol_medium_uL=100,      # ใน 100 µL
        medium_fraction=1.0,    # เติมสารลงในอาหารโดยตรง ไม่มี PBS เจือจาง
        t_hours=(24, 48, 72),
        fbs_percent=10.0,
        base='L-15',
    ),
    'larimichthys': dict(       # Zhang 2024
        plate='96-well', area_cm2=0.32, n_seed=3000,
        medium_fraction=1.0, t_hours=48, base='DMEM/F12', fbs_percent=0.0,
    ),
    'trout': dict(              # Castillo 2004, Fig. 6
        plate='6-well', area_cm2=9.6, n_seed=1.75e6,   # ระบุ 1.5-2 x 10^6
        # ★ แก้จาก 48 -> 24 : ตัวบทเขียนว่า อดซีรัม (DMEM + FBS 0.02 %) 24 ชม. *ก่อน*
        #   แล้วจึง "changed to DMEM containing different concentrations of FBS and
        #   peptides ... maintained for 24 additional hours" -> ช่วงที่มีสารคือ 24 ชม.
        #   ช่วงอดซีรัมไม่นับ เพราะยังไม่มีตัวแปรที่ศึกษาอยู่ในหลุม
        #  ★★ แก้กลับเป็น 48 : ประโยคเต็มใน Castillo 2004 คือ
        #    "changed to DMEM containing different concentrations of FBS and peptides ...
        #     maintained for 24 additional hours ..., and cell proliferation was analyzed
        #     by quantifying the [3H]thymidine uptake (0.2 uCi/ml) **for 24 additional hours**"
        #    คอมเมนต์รุ่นก่อนตัดประโยคทิ้งตรงคำสุดท้ายพอดี แล้วสรุปว่า 24 ชม.
        #    ของจริง: สารอยู่ในหลุมรวม 48 ชม. โดย label วัดอัตราในช่วง ชม. 24-48
        medium_fraction=1.0, t_hours=48, label_window_hours=(24, 48),
        starve_fbs_percent=0.02, starve_hours=24,
        base='DMEM', fbs_percent=(2.0, 5.0),
        # readout = [3H]thymidine incorporation = อัตราสังเคราะห์ DNA (เทียบกับ mu)
        assay='thymidine', assay_is_rate=True,
    ),
}
# ความหนาแน่นต่อพื้นที่ของ Cosenza เท่ากันทั้งสองรูปแบบเพลต -> K_cap/N0 เท่ากัน
#   6-well : 60000 / 9.6  = 6250 cells/cm2
#   96-well:  2000 / 0.32 = 6250 cells/cm2
#  ASSUMED: ความหนาแน่นตอน confluence ของ myoblast — ไม่มีการวัด
#  ★ ตั้งทับได้ด้วย CONFLUENT_DENSITY_PER_CM2 เพื่อรัน sensitivity (แก้ 2026-08-23)
#    ค่านี้กำหนด r = N0/K_cap โดยตรง ซึ่งกำหนดว่าเทอมโลจิสติกโค้งแค่ไหน
#    เดิมเป็นค่าคงที่ในโค้ด จึงไม่เคยถูกทดสอบความไวเลยทั้งที่เป็น [สมมติ] ล้วน
CONFLUENT_DENSITY_PER_CM2 = float(os.environ.get(
    'CONFLUENT_DENSITY_PER_CM2', '1.0e5'))

# ★ ความหนาแน่นเริ่มต้นต่อพื้นที่ ต่างกันมากระหว่างการทดลอง -> N0/K_cap ต่างกัน
#   ซึ่งกำหนดว่าเทอม logistic (1 - N/K) จะ "โค้ง" แค่ไหน
def seeding_density_per_cm2(key: str) -> float:
    c = CULTURE[key]
    return c['n_seed'] / c['area_cm2'] if c.get('n_seed') else float('nan')


def N0_over_Kcap(key: str) -> float:
    return seeding_density_per_cm2(key) / CONFLUENT_DENSITY_PER_CM2
#   cosenza (ทั้งสองเพลต) :  6,250 /cm2 -> N0/K = 0.063  (โตได้ ~16 เท่าก่อนชน K)
#   spotted scat          : 31,250 /cm2 -> N0/K = 0.313  (โตได้ ~3.2 เท่าก่อนชน K)
#   -> ปลาตะกรับหว่านหนาแน่นกว่าหนู 5 เท่า เทอม logistic จึงมีผลจริงในปลา
#      แต่แทบไม่มีผลในหนู  ต้องใช้ค่า N0/K_cap ของแต่ละการทดลอง ห้ามใช้ค่าเดียวกันหมด


# ════════════════════════════════════════════════════════════════════════════
# SECTION 8 — ฟังก์ชันแปลงหน่วย
# ════════════════════════════════════════════════════════════════════════════
def mg_per_L_to_uM(mg_per_L: float, species: str) -> float:
    """mg/L -> µM   (µM = mg/L ÷ MW × 1000)"""
    return mg_per_L / MW[species] * 1000.0


def mg_per_mL_to_uM(mg_per_mL: float, species: str) -> float:
    """mg/mL -> µM"""
    return mg_per_mL / MW[species] * 1.0e6


# รูปเกลือ -> (ชื่อกรดอิสระ, จำนวนโมลของกรดอิสระต่อ 1 โมลของเกลือ)
_SALT_TO_FREE = {
    'Arg_HCl':      ('Arg', 1.0),
    'Cystine_2HCl': ('Cys', 2.0),      # cystine 1 โมล = cysteine 2 โมล
    'His_HCl_H2O':  ('His', 1.0),
    'Lys_HCl':      ('Lys', 1.0),
    'Tyr_2Na_2H2O': ('Tyr', 1.0),
    'Cys_HCl_H2O':  ('Cys', 1.0),      # ★ รูปที่ DMEM/F-12 ใช้จริง
    'Asn_H2O':      ('Asn', 1.0),      # ★ รูปที่ L-15 ใช้จริง
}

# ── ไดเปปไทด์ -> กรดอะมิโนอิสระ (1 โมล ให้ทั้งสองตัวอย่างละ 1 โมล) ─────────────
#   GlutaMAX (L-alanyl-L-glutamine) ถูกไฮโดรไลซ์โดย peptidase ที่ผิวเซลล์และในซีรัม
#   ปลดปล่อย L-alanine และ L-glutamine ในอัตราส่วนโมล 1 : 1
#   -> ต้องนับ **ทั้งสองตัว** ไม่ใช่นับเฉพาะกลูตามีน
_DIPEPTIDE_TO_FREE = {
    'AlaGln': (('Ala', 1.0), ('Gln', 1.0)),
}


def medium_to_uM(mg_per_L: dict) -> dict:
    """แปลงสูตรอาหาร (mg/L) -> ความเข้มข้นโมลาร์ (µM) ของกรดอิสระ/โมเลกุลจริง

    รูปเกลือถูกแปลงเป็นกรดอิสระด้วยอัตราส่วนโมลที่ถูกต้อง
    (เช่น Lys·HCl 146 mg/L = 146/182.65 × 1000 = 799 µM ของไลซีน
     ไม่ใช่ 146/146.19 × 1000 = 999 µM ซึ่งเป็นค่าที่ผิด)
    """
    out: dict[str, float] = {}
    for k, v in mg_per_L.items():
        if k in _SALT_TO_FREE:
            free, n = _SALT_TO_FREE[k]
            out[free] = out.get(free, 0.0) + n * v / MW[k] * 1000.0
        elif k in _DIPEPTIDE_TO_FREE:
            for free, n in _DIPEPTIDE_TO_FREE[k]:
                out[free] = out.get(free, 0.0) + n * v / MW[k] * 1000.0
        elif k in MW:
            out[k] = out.get(k, 0.0) + v / MW[k] * 1000.0
        else:
            raise KeyError(f"ไม่มีน้ำหนักโมเลกุลของ '{k}' ใน MW — เพิ่มก่อนใช้งาน")
    return out


# ── ออสโมลาริตี ──────────────────────────────────────────────────────────────
# จำนวนอนุภาคที่แตกตัวได้ต่อ 1 โมเลกุล (ใช้คำนวณ osmolarity)
OSMOTIC_PARTICLES = {
    'NaCl': 2, 'KCl': 2, 'CaCl2': 3, 'MgCl2': 3, 'MgSO4': 2,
    'KH2PO4': 2, 'Na2HPO4': 3, 'NaH2PO4_H2O': 2, 'NaHCO3': 2,
}
# CoA ของ Gibco PBS pH 7.4 lot 2658924 วัด 295 mOsm/kg (สเปกผลิตภัณฑ์ 280--315).
# ไม่ใช่ lot ที่ Cosenza ใช้ จึงเป็น surrogate numerical constant และเปิด sensitivity ได้.
PBS_mOsm = float(os.environ.get('PBS_OSMOLALITY_MOSM', '295.0'))


def osm_of_unmodelled_salts(mg_per_L: dict) -> float:
    """ออสโมลาริตีของเกลือที่โมเดลไม่มีช่องแยก (mOsm)

    โมเดลมีช่องเฉพาะ NaCl และ Mg -> เกลือที่เหลือ (NaHCO3, KCl, CaCl2, ฟอสเฟต)
    ต้องส่งเข้าโมเดลผ่านช่อง `Osm_extra` ไม่งั้นออสโมลาริตีจะต่ำกว่าจริงอย่างเป็นระบบ
    """
    uM = medium_to_uM(mg_per_L)
    o = 0.0
    for k in ('NaHCO3', 'KCl', 'CaCl2', 'KH2PO4', 'Na2HPO4', 'NaH2PO4_H2O'):
        o += OSMOTIC_PARTICLES[k] * uM.get(k, 0.0)
    return o / 1000.0


# ── ดัชนีวิตามิน ────────────────────────────────────────────────────────────
# ปัญหา: ช่อง 'Vit' ของโมเดลนิยามว่า "กี่เท่าของวิตามินใน DMEM 1x" แต่สูตรต่าง ๆ
#   มีวิตามินคนละชุดและคนละรูปเกลือ จึงไม่มีตัวคูณเดียวที่ถูกต้องกับวิตามินทุกตัว
# รุ่นก่อนใช้ **โคลีนเป็นตัวแทน** ซึ่งเป็นการเลือกโดยพลการ (ทำไมต้องโคลีน?)
#   และในโค้ด croaker ยังบวกโฟเลต/อิโนซิทอลแบบ `vit += (add/base) * vit`
#   ซึ่งคูณทบกันไปเรื่อย ๆ และผลขึ้นกับ **ลำดับการวนลูป** = ไม่มีนิยามที่แน่นอน
# ที่ใช้ตอนนี้: **ความเข้มข้นโมลาร์รวมของวิตามินทุกตัว หารด้วยของ DMEM 1x**
#   เป็นปริมาณเดียว นิยามชัด ไม่ต้องเลือกตัวแทน และสอดคล้องกับวิธีที่ใช้ยุบ
#   กรดอะมิโนเป็นกลุ่ม (amino_acid_groups_uM) ซึ่งก็รวมเชิงโมลเหมือนกัน
#   ข้อจำกัดที่ยังเหลือ (ต้องรายงาน): การรวมเชิงโมลถือว่าวิตามินทุกตัวมีน้ำหนัก
#   เท่ากันต่อโมล ซึ่งไม่จริงเชิงชีวเคมี แต่ไม่มีข้อมูลใดในงานนี้ที่จะให้ค่าน้ำหนักได้
_VITAMIN_FORM_TO_PARENT = {
    'Choline_Cl': 'Choline', 'Ca_pantothenate': 'Pantothenate',
    'FolicAcid': 'Folate', 'Folate': 'Folate', 'Niacinamide': 'Niacinamide',
    'Pyridoxine_HCl': 'Pyridoxine',
    'Riboflavin': 'Riboflavin', 'Riboflavin_5P_Na': 'Riboflavin',
    'Thiamine_HCl': 'Thiamine', 'Thiamine_MP': 'Thiamine',
    'Inositol': 'Inositol',
}


def total_vitamin_uM(medium_uM: dict) -> float:
    """ผลรวมโมลาร์ของวิตามินทุกตัวในสูตร (µM) — รวมทุกรูปเกลือเป็นตัวเดียวกัน"""
    return sum(v for k, v in medium_uM.items() if k in _VITAMIN_FORM_TO_PARENT)


def vitamin_index(medium_uM: dict, extra_uM: dict | None = None) -> float:
    """ดัชนีวิตามิน = (วิตามินรวมของสูตรนี้ + ที่เติมเพิ่ม) / (วิตามินรวมของ DMEM 1x)

    extra_uM : วิตามินที่เติมเข้าไปนอกเหนือจากสูตรพื้นฐาน {ชื่อรูปเกลือ: µM}
    """
    tot = total_vitamin_uM(medium_uM)
    if extra_uM:
        for k, v in extra_uM.items():
            if k not in _VITAMIN_FORM_TO_PARENT:
                raise KeyError("'%s' ไม่อยู่ในรายชื่อวิตามินที่รู้จัก" % k)
            tot += float(v)
    ref = total_vitamin_uM(DMEM_SUPP_uM_at_1x)
    return tot / max(ref, 1e-30)


def amino_acid_groups_uM(medium_uM: dict) -> dict:
    """สรุปสูตร (µM) เป็นช่อง EAA / NEAA / Gln ตามนิยามกลางของโปรเจกต์

    คืน dict {'EAA': µM รวม, 'NEAA': µM รวม, 'Gln': µM}
    การรวมเป็น **โมลาร์** ไม่ใช่มวล เพราะการขนส่ง/การรับรู้ของเซลล์เป็นเชิงโมล
    (รวมเชิงมวลจะให้น้ำหนัก Trp MW 204 มากกว่า Gly MW 75 ถึง 2.7 เท่าโดยไม่มีเหตุผล)
    """
    return {
        'EAA':  sum(medium_uM.get(a, 0.0) for a in EAA_MEMBERS),
        'NEAA': sum(medium_uM.get(a, 0.0) for a in NEAA_MEMBERS),
        'Gln':  medium_uM.get('Gln', 0.0),
    }


# ── ค่าที่คำนวณล่วงหน้า (ใช้บ่อย) ───────────────────────────────────────────
L15_uM              = medium_to_uM(L15_MG_PER_L)
L15_AA_GROUPS       = amino_acid_groups_uM(L15_uM)
DMEM_SUPP_uM_at_1x  = medium_to_uM(DMEM_SUPPLEMENT_MG_PER_L)
DMEM_F12_uM         = medium_to_uM(DMEM_F12_MG_PER_L)


# ════════════════════════════════════════════════════════════════════════════
# SECTION 9 — การแปลงโดสของการทดลองปลาตะกรับ (ยืนยันโดยเจ้าของงาน)
# ════════════════════════════════════════════════════════════════════════════
# GlutaMAX: stock 100× = 200 mM  ->  1x = 2 mM = 2000 µM
GLUTAMAX_1X_uM = 2000.0
# NEAA supplement: 1x = กรดอะมิโนแต่ละตัว 0.1 mM
#   ชุดมาตรฐาน MEM-NEAA 100× ประกอบด้วย 7 ตัว: Gly, Ala, Asn, Asp, Glu, Pro, Ser
NEAA_SUPPLEMENT_MEMBERS = ['Gly', 'Ala', 'Asn', 'Asp', 'Glu', 'Pro', 'Ser']
NEAA_SUPPLEMENT_1X_uM_EACH = 100.0        # 0.1 mM ต่อกรดอะมิโนแต่ละตัว

# หมายเหตุ: นิยามของสารที่ทดสอบในปลาตะกรับ (ชื่อโมเลกุล หน่วยโดส และเหตุผลที่ตัดออก)
#   อยู่ที่ `paused_fish_track/core/data_scat.py` ในงานปลาที่พักไว้
#   เดิมไฟล์นี้มี `SCAT_COMPOUNDS` ซึ่งเป็นนิยามคู่ขนานที่ไม่มีใครเรียกใช้ ->
#   ลบทิ้งแล้ว เพราะถ้าแก้ที่หนึ่งแล้วลืมอีกที่ จะได้หน่วยไม่ตรงกันแบบเงียบ ๆ


if __name__ == '__main__':
    import sys
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    print("=" * 78)
    print("L-15 (Leibovitz) — ความเข้มข้นโมลาร์")
    print("=" * 78)
    for k, v in sorted(L15_uM.items(), key=lambda kv: -kv[1]):
        print("  %-18s %12.3f µM" % (k, v))
    print("\n  กลุ่มกรดอะมิโน: EAA %.1f µM | NEAA %.1f µM | Gln %.1f µM"
          % (L15_AA_GROUPS['EAA'], L15_AA_GROUPS['NEAA'], L15_AA_GROUPS['Gln']))
    print("\n" + "=" * 78)
    print("DMEM supplement (1x, ไม่มี glucose/glutamine) — ความเข้มข้นโมลาร์")
    print("=" * 78)
    g = amino_acid_groups_uM(DMEM_SUPP_uM_at_1x)
    print("  กลุ่มกรดอะมิโน: EAA %.1f µM | NEAA %.1f µM | Gln %.1f µM"
          % (g['EAA'], g['NEAA'], g['Gln']))
    print("  ที่ %.1f%% v/v ในสูตรจริง -> EAA %.1f | NEAA %.1f µM"
          % (DMEM_SUPPLEMENT_FRACTION * 100,
             g['EAA'] * DMEM_SUPPLEMENT_FRACTION, g['NEAA'] * DMEM_SUPPLEMENT_FRACTION))
    print("\n  ตรวจสอบย้อนกลับกับค่าที่โค้ดเดิมใช้ (mg/mL):")
    eaa_mass = sum(DMEM_SUPPLEMENT_MG_PER_L[k] for k in
                   ['Ile', 'Leu', 'Lys_HCl', 'Met', 'Phe', 'Thr', 'Trp', 'Val'])
    neaa_mass = sum(DMEM_SUPPLEMENT_MG_PER_L[k] for k in
                    ['Gly', 'Cystine_2HCl', 'Ser', 'Tyr_2Na_2H2O'])
    print("    Ile+Leu+Lys+Met+Phe+Thr+Trp+Val = %.1f mg/L (โค้ดเดิม DMEM_EAA_1X = 657) %s"
          % (eaa_mass, "OK" if abs(eaa_mass - 657) < 1 else "MISMATCH"))
    print("    Gly+Cys+Ser+Tyr                 = %.1f mg/L (โค้ดเดิม DMEM_NEAA_1X = 238) %s"
          % (neaa_mass, "OK" if abs(neaa_mass - 239) < 2 else "MISMATCH"))
