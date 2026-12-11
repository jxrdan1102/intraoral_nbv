"""
sammle_ergebnisse.py — liest alle results/auto_scan*/bericht.json und schreibt eine Vergleichstabelle

Aufruf (aus src/):
    poetry run python sammle_ergebnisse.py                    # alle Läufe
    poetry run python sammle_ergebnisse.py --enthaelt=_wf75  # nur Ordner, deren Name das enthält
Ausgabe: Tabelle auf dem Bildschirm und results/vergleich.csv (Semikolon, Excel-tauglich).
Mehrere Seeds desselben Planers/derselben Einstellung werden zusätzlich als Mittelwert ± Standardabweichung zusammengefasst.
"""
import csv
import glob
import json
import os
import sys

import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__))
FILT = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--enthaelt=")), "")

SPALTEN = [("ordner", None), ("planer", "planer"), ("karte", "karte"), ("seed", "seed"), ("scans", "scans"),
           ("rms_mm", "genauigkeit_rms_mm"), ("mittel_mm", "genauigkeit_mittel_mm"), ("p95_mm", "genauigkeit_p95_mm"),
           ("vollst_0.5mm_%", "vollst_freiliegend_0.5mm"), ("vollst_1mm_%", "vollst_freiliegend_1.0mm"),
           ("weg_mm", ("roboter", "weg_mm")), ("fahrzeit_s", ("roboter", "fahrzeit_s")),
           ("planung_s_pro_scan", "planungszeit_s_pro_scan"), ("laufzeit_s", "laufzeit_s"),
           ("punktfehler_rms_mm", "punktfehler_nach_ausgleich_rms_mm"), ("modus", "modus"), ("stopp", "stoppgrund")]


def holen(d, key):
    if key is None:
        return ""
    if isinstance(key, tuple):
        for k in key:
            d = d.get(k) if isinstance(d, dict) else None
        return d
    return d.get(key)


rows = []
for f in sorted(glob.glob(os.path.join(SRC, "results", "auto_scan*", "bericht.json"))):
    ordner = os.path.basename(os.path.dirname(f))
    if FILT and FILT not in ordner:
        continue
    try:
        d = json.load(open(f, encoding="utf-8"))
    except Exception:
        continue
    r = {n: holen(d, k) for n, k in SPALTEN}
    r["ordner"] = ordner
    rows.append(r)

if not rows:
    sys.exit("Keine bericht.json gefunden.")


def fmt(v):
    if isinstance(v, float):
        return f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"
    return "" if v is None else str(v)


kurz = ["planer", "karte", "seed", "scans", "rms_mm", "p95_mm", "vollst_0.5mm_%", "vollst_1mm_%", "weg_mm", "fahrzeit_s", "planung_s_pro_scan"]
print(f"{'ordner':<70} " + " ".join(f"{c:>12}" for c in kurz))
for r in rows:
    print(f"{r['ordner'][:70]:<70} " + " ".join(f"{fmt(r[c]):>12}" for c in kurz))

out = os.path.join(SRC, "results", "vergleich.csv")
with open(out, "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.writer(fh, delimiter=";")
    w.writerow([n for n, _ in SPALTEN])
    for r in rows:
        w.writerow([fmt(r[n]).replace(".", ",") if isinstance(r[n], float) else fmt(r[n]) for n, _ in SPALTEN])
print(f"\n{len(rows)} Läufe -> {out}")

# Mittelwert über Seeds: Gruppe = Ordnername ohne _seedN
import re
gr = {}
for r in rows:
    gr.setdefault(re.sub(r"_seed\d+", "", r["ordner"]), []).append(r)
multi = {k: v for k, v in gr.items() if len(v) > 1}
if multi:
    print("\nMittelwert ± Standardabweichung über Seeds:")
    for k, v in multi.items():
        def ms(c):
            x = np.array([float(r[c]) for r in v if r[c] is not None])
            return f"{x.mean():.3f} ± {x.std():.3f}" if len(x) else "-"
        print(f"{k[:70]:<70} n={len(v)}  RMS {ms('rms_mm')}  vollst<0,5 {ms('vollst_0.5mm_%')}  Scans {ms('scans')}  Weg {ms('weg_mm')}")