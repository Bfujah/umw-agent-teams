"""Check the files in this repository against the MD5 hashes listed at the end of each
pre-registration in preregistration/. Usage (repository root): python verify_hashes.py

The registered config is in configs/registered/<experiment>_config.json; the editable config
configs/p4_config.json is not expected to match. The expert tables are not distributed with the
repository; they are checked only when present.
"""
import glob, hashlib, os, re, sys

CONFIG = {"P4_PREREG.md": "E0", "P4_E2_PREREG.md": "E2", "P4_F1_PREREG.md": "F1",
          "P4_E3_PREREG.md": "E3", "P4_E4_PREREG.md": "E4"}
bad = skipped = 0
for f in sorted(glob.glob("preregistration/*.md")):
    name = os.path.basename(f)
    for h, p in re.findall(r"^([0-9a-f]{32}) +(\S+)", open(f, encoding="utf-8").read(), re.M):
        local = f"configs/registered/{CONFIG[name]}_config.json" if p == "p4_config.json" else p
        if not os.path.exists(local):
            if "/tables/" in local:
                print(f"skipped   {p}  ({name}; data not distributed)"); skipped += 1; continue
            print(f"missing   {p}  ({name})"); bad += 1; continue
        ok = hashlib.md5(open(local, "rb").read()).hexdigest() == h
        bad += not ok
        print(f"{'ok' if ok else 'MISMATCH':9} {local}  ({name})")
print(("all files present match" if not bad else f"{bad} problem(s)") + (f"; {skipped} data file(s) skipped" if skipped else ""))
sys.exit(1 if bad else 0)
