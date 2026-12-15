"""Per-cycle power-signal energy features for the 270-weld dataset (P3 tools).

Column layout of each <cycle>.csv (no header): 0 index, 1 AE, 2 LVDT, 3 horn power,
4 microphone, 5 pressure/reference, sampled at 200 kHz (checked on cycles 12798 and 12978:
column 3 is ~0 before and after the weld and ~1.1-1.4 V during it).

Weld onset = first sample where power exceeds ONSET_V; weld end = last such sample.
Outputs, per cycle (power in volts, energy in V*s, i.e. proportional to joules):
  e_initial_70ms   integral of power over the first 70 ms after onset (Nong et al. 2018, Einitial)
  e_total          integral of power from onset to end (Lee et al. 2014, Etotal)
  e_mid            integral over the middle third of the weld (Lee et al. 2014, Emid)
  weld_time_s      end - onset
  lvdt_drop        LVDT at onset minus LVDT at end (compaction, Lee et al. 2014 Dtotal)
Resumable: rows already in the output CSV are skipped. Time budget per call: --budget-s.

  python p3_tools/extract_power_energy.py --data ../UMW_Code/Dataset --budget-s 150
"""
import argparse, csv, os, time
import numpy as np
import pandas as pd

FS = 200_000
ONSET_V = 0.2
INIT_S = 0.070

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "cache", "power_energy_270.csv"))
ap.add_argument("--budget-s", type=float, default=150)
a = ap.parse_args()
params = pd.read_csv(os.path.join(a.data, "Parameter.csv"), encoding="utf-8-sig")
done = set()
if os.path.exists(a.out):
    done = {int(r["cycle"]) for r in csv.DictReader(open(a.out))}
new = not os.path.exists(a.out)
f = open(a.out, "a", newline="")
w = csv.writer(f)
if new:
    w.writerow(["cycle", "tool", "surface", "ok", "e_initial_70ms", "e_total", "e_mid", "weld_time_s", "lvdt_drop"])
t0 = time.time(); n = 0
for _, r in params.iterrows():
    c = int(r["Cycle"])
    if c in done:
        continue
    if time.time() - t0 > a.budget_s:
        break
    p = os.path.join(a.data, f"{c}.csv")
    try:
        d = pd.read_csv(p, header=None).values
        pw, lv = d[:, 3].astype(float), d[:, 2].astype(float)
        on = np.flatnonzero(pw > ONSET_V)
        i0, i1 = int(on[0]), int(on[-1])
        ei = pw[i0:i0 + int(INIT_S * FS)].clip(min=0).sum() / FS
        et = pw[i0:i1 + 1].clip(min=0).sum() / FS
        L = i1 - i0 + 1
        em = pw[i0 + L // 3:i0 + 2 * L // 3].clip(min=0).sum() / FS
        w.writerow([c, r["Tool"], r["Surface"], 1, f"{ei:.6f}", f"{et:.6f}", f"{em:.6f}", f"{L / FS:.5f}",
                    f"{lv[max(i0 - 200, 0):i0].mean() - lv[i1:i1 + 200].mean():.6f}"])
    except Exception as e:  # malformed file
        w.writerow([c, r["Tool"], r["Surface"], 0, "", "", "", "", ""])
    n += 1
    f.flush()
print(f"processed {n} cycles this call; total {len(done) + n} of {len(params)}")
