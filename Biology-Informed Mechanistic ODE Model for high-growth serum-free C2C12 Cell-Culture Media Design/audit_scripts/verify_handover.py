# -*- coding: utf-8 -*-
"""ตรวจว่าของที่ส่งต่อยังเชื่อถือได้อยู่ไหม รันก่อนเริ่มทำอะไรต่อ

    python audit_scripts/verify_handover.py

มันตรวจ 3 อย่าง
  1 ไฟล์ผลลัพธ์ทุกไฟล์จด hash ของโค้ดต้นทางไว้ ยังตรงกับโค้ดตอนนี้ไหม
  2 ไฟล์ที่ถูกล็อกไว้ใน manifest ของ benchmark ยังไม่ถูกแก้ใช่ไหม
  3 ตัวเลขที่เอกสารใน handover/ อ้าง ยังตรงกับไฟล์ผลจริงไหม

ข้อ 3 สำคัญที่สุด เพราะเอกสารกับไฟล์ผลอาจเพี้ยนจากกันได้โดยไม่มีใครรู้
ถ้าข้อไหนไม่ผ่าน ให้อ่าน handover/04_RESULT_AND_TRUST.md ก่อน อย่าเพิ่งแก้ hash เอง

exit code: 0 = ผ่านหมด, 1 = มีอะไรไม่ตรง
"""
import glob
import hashlib
import json
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

# โฟลเดอร์ที่ไม่ต้องตรวจ ของเก่าที่เก็บไว้เฉย ๆ กับของคนอื่น
SKIP = ("archive_", "archive/", ".codex", "tmp/", "manuscript/versions", ".venv",
        "GradStuff", "node_modules", ".git/", "paused_fish_track", "run_logs",
        "els-cas-templates",
        #  upload_github/ เป็นสำเนาที่คัดไว้อัปขึ้น repo ใหม่ ไม่ใช่ไฟล์ผล ไม่ต้องนับซ้ำ
        #  results/reproducibility/ เป็นภาพถ่ายตอนตรวจเดือนตุลา ไม่ได้อยู่ในชุดที่ส่งต่อ
        "upload_github", "results/reproducibility")

# ไฟล์ผลที่รู้อยู่แล้วว่า hash ไม่ตรง และรู้ว่าทำไม
# คือมันมาจากการรันรุ่นเก่าที่ถูกแทนที่ไปแล้ว ไม่ลบทิ้งเพราะยังอยากเก็บประวัติไว้
# แต่ก็ "ห้ามเอาตัวเลขในไฟล์พวกนี้ไปใช้" เพราะมันไม่ตรงกับโค้ดตอนนี้
# รูปแบบคือ (ชิ้นของเส้นทางไฟล์ผล, ชื่อไฟล์ต้นทางที่ไม่ตรง)
KNOWN_STALE = [
    ("identifiability_outputs/profiles/", "canonical_inputs/mouse_ode_fit_keepzeros_dbase.json"),
    ("identifiability_outputs/profiles/profile_d_base.json", "run_profile_likelihood.py"),
    ("identifiability_outputs/ensemble_eigen.json", "run_parameter_ensemble.py"),
    ("sensitivity_outputs/mouse_ode_fit_", "run_mouse_ode_fit.py"),
    ("canonical_inputs/mouse_ode_fit_dropzeros.json", "run_mouse_ode_fit.py"),
    ("canonical_inputs/mouse_ode_fit_keepzeros_dbase.json", "run_mouse_ode_fit.py"),
    ("formula_champion_outputs/candidate_comparison.json", "run_candidate_comparison.py"),
    ("formula_champion_outputs/ode_candidates.json", "run_ode_candidates.py"),
    ("formula_discovery_outputs/formula_equation_discovery.json", "core/data_mouse.py"),
    ("formula_discovery_outputs/formula_equation_discovery.json", "core/formula_data.py"),
    ("recommender_outputs/ode_novel_candidates.json", "design_new_media.py"),
]

# manifest ของ benchmark ไฟล์พวกนี้ล็อกโค้ดไว้ ถ้าไม่ตรงแปลว่ามีคนแก้โค้ด benchmark
# แล้วผลที่เก็บไว้ใช้ไม่ได้ ต้องรันใหม่ ไม่ใช่ re-stamp
#  ชุดนี้มีแค่การทดสอบความแม่นในการทำนาย ไม่มีการแข่งเลือกสูตร
#  จึงไม่มี manifest ให้ตรวจ ข้อ 2 เลยผ่านไปเอง
BENCH_MANIFESTS = []

# ตัวเลขที่เอกสารใน handover/ เขียนไว้ กับที่อยู่ในไฟล์ผลจริง
# คอลัมน์คือ (คำอธิบาย, ไฟล์, เส้นทางในไฟล์, ค่าที่เอกสารเขียน, ค่าคลาดเคลื่อนที่ยอมได้)
# ถ้าแถวไหนไม่ตรง แปลว่าเอกสารกับไฟล์ผลเพี้ยนจากกัน ต้องไล่ว่าใครผิด
CV = "results/predictive_cv_cosenza/summary.json"

HEADLINE = [
    # เกมจำลองการเลือกการทดลอง ตารางหลักใน 01_SETUP.md กับ 05_RESULTS_AND_TRUST.md
    # ผลหลักที่ประกาศไว้ล่วงหน้า ODE ไม่ต่างจาก Cosenza
    # ความแม่นในการทำนาย grouped CV บน 64 แถวที่นับเซลล์
    ("R2  GP ของ Cosenza", CV, "pooled.CosenzaMisoGP.R2", 0.603, 5e-4),
    ("R2  ODE", CV, "pooled.MechanisticODE.R2", 0.569, 5e-4),
    ("R2  ExtraTrees", CV, "pooled.ExtraTrees.R2", 0.561, 5e-4),
    ("R2  RandomForest", CV, "pooled.RandomForest.R2", 0.552, 5e-4),
    # track A อ่านข้อมูลของ Cosenza ถูกไหม
    # โมเดลลูกผสม
    # การแก้ออสโมลาริตี ไม่รับ เพราะ R2 ลดลง
    # ข้อมูลดิบ FGF2 พันกับต้นทุน IL6 ไม่พัน
]

_cache = {}
_json = {}

def sha(path):
    """hash ของไฟล์ คืน None ถ้าไม่มีไฟล์"""
    if path not in _cache:
        try:
            with open(path, "rb") as fh:
                _cache[path] = hashlib.sha256(fh.read()).hexdigest()
        except OSError:
            _cache[path] = None
    return _cache[path]

def load(path):
    """อ่าน json แล้วจำไว้ จะได้ไม่อ่านซ้ำ"""
    if path not in _json:
        try:
            with open(path, encoding="utf-8") as fh:
                _json[path] = json.load(fh)
        except Exception as exc:                                # noqa: BLE001
            _json[path] = exc
    return _json[path]

def dig(obj, dotted):
    """ไล่เข้าไปใน dict ตามเส้นทางที่คั่นด้วยจุด
    ตัวเลขคือ index ของ list ใช้ -1 ได้ด้วย
    'assoc.<ชื่อ>.<คีย์>' เป็นทางลัดสำหรับไฟล์ raw_data_associations ที่เก็บเป็น list
    """
    parts = dotted.split(".")
    cur = obj
    i = 0
    while i < len(parts):
        p = parts[i]
        if p == "assoc":
            name = parts[i + 1]
            rows = cur.get("associations", [])
            hit = [r for r in rows if r.get("ingredient") == name]
            if not hit:
                raise KeyError("ไม่เจอส่วนผสมชื่อ " + name)
            cur = hit[0]
            i += 2
            continue
        if isinstance(cur, list):
            cur = cur[int(p)]
        else:
            # ชื่อคีย์บางอันมีจุดหรือวงเล็บอยู่ในตัว เช่น 'Hybrid (ODE + GP correction)'
            # เลยต้องลองต่อคีย์ที่เหลือเข้าด้วยกันก่อน
            if p in cur:
                cur = cur[p]
            else:
                rest = ".".join(parts[i:])
                if rest in cur:
                    return cur[rest]
                raise KeyError(dotted + "  (ติดที่ " + p + ")")
        i += 1
    return cur

def check_source_hashes():
    """ข้อ 1 ไฟล์ผลทุกไฟล์ยังชี้ไปที่โค้ดเวอร์ชันเดียวกับที่มีอยู่จริงไหม"""
    print("=" * 78)
    print("ข้อ 1  ไฟล์ผลลัพธ์ตรงกับโค้ดต้นทางไหม")
    print("=" * 78)
    files = sorted(f.replace(os.sep, "/") for f in glob.glob("**/*.json", recursive=True))
    files = [f for f in files if not any(s in f for s in SKIP)]
    n_art = n_clean = 0
    known = []
    unknown = []
    stale_files = set()
    for f in files:
        d = load(f)
        if isinstance(d, Exception) or not isinstance(d, dict):
            continue
        meta = d.get("meta") if isinstance(d.get("meta"), dict) else {}
        src = meta.get("source_sha256") or d.get("source_sha256")
        if not isinstance(src, dict) or not src:
            continue
        n_art += 1
        bad = [k for k, v in src.items()
               if isinstance(v, str) and len(v) == 64 and sha(k) != v]
        if not bad:
            n_clean += 1
            continue
        stale_files.add(f)
        for k in bad:
            # ถือว่ารู้อยู่แล้วก็ต่อเมื่อทั้งคู่ตรงกับที่จดไว้ใน KNOWN_STALE
            ok = any(frag in f and k == s for frag, s in KNOWN_STALE)
            (known if ok else unknown).append((f, k, sha(k) is None))
    print("ไฟล์ผลที่จด hash ไว้ทั้งหมด        %d ไฟล์" % n_art)
    print("ตรงกันหมดทุกต้นทาง                 %d ไฟล์  <- ใช้ตัวเลขในไฟล์พวกนี้ได้" % n_clean)
    print("มีต้นทางไม่ตรงอย่างน้อยหนึ่งไฟล์    %d ไฟล์  <- ของเก่า อย่าเอาตัวเลขไปใช้"
          % len(stale_files))
    print("  ในนั้นเป็นกรณีที่รู้อยู่แล้ว        %d การอ้างอิง" % len(known))
    if unknown:
        print()
        print("!! ไม่ตรงและไม่ได้อยู่ในรายการที่รู้  %d การอ้างอิง" % len(unknown))
        for f, k, missing in unknown[:40]:
            print("   %-62s %s%s" % (f, k, "  (ไม่มีไฟล์นี้แล้ว)" if missing else ""))
        print()
        print("   แปลว่ามีคนแก้โค้ดหลังจากที่รันผลไว้ ตัวเลขในไฟล์พวกนั้นใช้ไม่ได้")
        print("   อ่าน handover/04_RESULT_AND_TRUST.md ก่อนทำอะไรต่อ")
    print()
    return not unknown

def check_bench_manifests():
    """ข้อ 2 โค้ดของ benchmark ถูกแก้หลังรันไหม"""
    print("=" * 78)
    print("ข้อ 2  โค้ด benchmark ที่ถูกล็อกไว้ ยังเหมือนเดิมไหม")
    print("=" * 78)
    allok = True
    for mf in BENCH_MANIFESTS:
        d = load(mf)
        if isinstance(d, Exception):
            print("!! อ่าน %s ไม่ได้: %s" % (mf, d))
            allok = False
            continue
        src = d.get("source_sha256") or {}
        bad = [k for k, v in src.items() if sha(k) != v]
        print("%-44s ล็อกไว้ %2d ไฟล์  %s"
              % (mf, len(src), "ตรงหมด" if not bad else "ไม่ตรง %d" % len(bad)))
        for k in bad:
            print("   !! %s" % k)
        allok = allok and not bad
    if not allok:
        print()
        print("   ผลใน results/pool_benchmark* ใช้ไม่ได้แล้ว ต้องรันใหม่ ห้าม re-stamp")
    print()
    return allok

def check_headline():
    """ข้อ 3 ตัวเลขในเอกสารกับในไฟล์ผล ตรงกันไหม"""
    print("=" * 78)
    print("ข้อ 3  ตัวเลขที่เอกสาร handover/ อ้าง ตรงกับไฟล์ผลจริงไหม")
    print("=" * 78)
    nok = nbad = 0
    for label, f, path, want, tol in HEADLINE:
        d = load(f)
        if isinstance(d, Exception):
            print("  %-42s  อ่านไฟล์ไม่ได้: %s" % (label, f))
            nbad += 1
            continue
        try:
            got = float(dig(d, path))
        except Exception as exc:                                # noqa: BLE001
            print("  %-42s  หาคีย์ไม่เจอ: %s" % (label, exc))
            nbad += 1
            continue
        good = abs(got - want) <= tol
        nok += good
        nbad += (not good)
        print("  %-42s เอกสาร %9.4f   ไฟล์ผล %9.6f   %s"
              % (label, want, got, "ok" if good else "<<< ไม่ตรง"))
    print()
    print("ตรง %d  ไม่ตรง %d  จากทั้งหมด %d" % (nok, nbad, len(HEADLINE)))
    if nbad:
        print()
        print("   ตัวเลขในเอกสารกับในไฟล์ผลไม่ตรงกัน อย่าเพิ่งเชื่อฝั่งไหน")
        print("   ไล่ดูว่าไฟล์ผลถูกรันใหม่ หรือเอกสารพิมพ์ผิด")
    print()
    return nbad == 0

def main():
    print()
    print("ตรวจของที่ส่งต่อ  (ที่ %s)" % ROOT)
    print()
    r1 = check_source_hashes()
    r2 = check_bench_manifests()
    r3 = check_headline()
    print("=" * 78)
    print("สรุป")
    print("=" * 78)
    for name, ok in (("ไฟล์ผลตรงกับโค้ด", r1),
                     ("โค้ด benchmark ไม่ถูกแก้", r2),
                     ("ตัวเลขในเอกสารตรงกับไฟล์ผล", r3)):
        print("  %-34s %s" % (name, "ผ่าน" if ok else "ไม่ผ่าน"))
    print()
    if r1 and r2 and r3:
        print("ผ่านหมด ของที่ส่งต่อยังตรงกันทุกชั้น เริ่มทำงานต่อได้")
        return 0
    print("มีอะไรไม่ตรง อ่าน handover/04_RESULT_AND_TRUST.md ก่อน")
    return 1

if __name__ == "__main__":
    sys.exit(main())
