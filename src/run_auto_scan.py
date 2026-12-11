"""
run_auto_scan.py — vollautomatischer Scan (ohne Visualisierung) + Auswertung gegen die Ausgangs-STL

Ablauf: kalibrierte Startposen -> NBV (Omnicam-Modell, Pose-Rauschen + ICP) -> der Planer entscheidet selbst,
wann er fertig ist (check_complete) -> Endmodell aus allen Scans -> Vergleich mit den Original-Kiefer-STLs.
Der UR5e fährt jede Pose wirklich an (ohne Anzeige): der Planer nimmt nur Kandidaten, deren Fahrt die
Prüfung besteht (ur5e_robot.py), und am Ende stehen Fahrwege und -zeiten im Bericht.

Aufruf:
    cd intraoral_nbv/src && poetry run python run_auto_scan.py
Optionen:
    --ideal              exakte Scannerpose (kein Rauschen, kein ICP)
    --no-icp             Pose-Rauschen ohne ICP
    --noise-mm=0.5       Pose-Rauschen Translation (σ, mm)
    --noise-deg=0.3      Pose-Rauschen Rotation (σ, Grad)
    --max-scans=150      Budget
    --seed=0             Zufallszahlen (Rauschen und Kandidaten) -> gleicher Seed = gleicher Lauf
    --view-angle=60      Winkel zwischen Blickrichtung und Schaft (90 = senkrecht; Foto-Schätzung ~60)
    --planner=voxel      voxel = Baseline (nbv_blind.py), volumen = Volumenkarte mit TSDF + Freiraum
                         (nbv_volumetric.py), lookahead = Baseline mit Blick einen Scan weiter (nbv_lookahead.py),
                         randvorhersage = Baseline, Randkandidaten zielen auf die vorhergesagte Fläche (nbv_randvorhersage.py),
                         unsicherheit = Baseline + Gewinn aus abgebauter Messunsicherheit je Voxel (nbv_unsicherheit.py);
                         sonst alles gleich -> direkt vergleichbar
    --lookahead-gamma=0.5  Gewicht des Folge-Gewinns (nur --planner=lookahead; 0 = wie Baseline)
    --lookahead-top=12     so viele beste Kandidaten werden neu eingeordnet
    --lookahead-pool=30    so viele beste Kandidaten kommen als Folgepose in Frage
    --vorhersage-anteil=0.7  Anteil der Randkandidaten mit Vorhersage (nur --planner=randvorhersage; 0 = wie Baseline)
    --vorhersage-kipp=25     Blickrichtung um die vorhergesagte Flächennormale höchstens so viele Grad gekippt
    --vorhersage-kipprichtung=zufall   zufall (Kipprichtung zufällig) | unbekannt (gezielt Richtung Unbekanntes, wie der
                                       Basisplaner; sinnvoll z. B. mit --vorhersage-kipp=75)
    naazare / isler / vasquez = die drei Literatur-Verfahren des Proposals (nbv_literatur.py) auf einem probabilistischen
                         Belegungsgitter (occupancy_map.py), gleiche Basis wie die eigenen Planer:
    --naazare-wf=5 --naazare-wv=500 --naazare-richtungen=8   Gewichte (Tab. II des Papers) / Blickrichtungen je Position
    --isler-variante=rse   oa (Occlusion Aware) | uv (Unobserved Voxel) | rsv (Rear Side Voxel) | rse (Rear Side Entropy) | comb (Combined)
    --isler-kosten=1       1 = Nutzen G/ΣG - C/ΣC wie im Paper (Gl. 11), 0 = nur Informationsgewinn
    --vasquez-schwelle=5   Stopp, wenn der beste Kandidat weniger unbekannte Strahlen sieht
    --bewertung=naazare|isler|vasquez   (nur mit --planner=voxel) Baseline-Ablauf, aber der Gewinn je Kandidat kommt aus dem
                         Literatur-Verfahren (nbv_bewertung.py); Kandidaten, Fahrkosten, Stopp, Verdichtung, Lücken wie Baseline.
                         --karte=belegung (Standard) oder tsdf bestimmt dann die Karte für den Gewinn, nicht die bekannte Fläche.
    --karte=voxel        Quelle der bekannten Fläche / Karte des Planers: voxel (Messpunkte, Standard der eigenen Planer) |
                         belegung (Belegungsgitter, OctoMap-Prinzip; Standard der Literatur-Planer) | tsdf (TSDF-Zustände,
                         tsdf_belegung.py). Bei voxel/lookahead/randvorhersage/unsicherheit bleibt die Planerlogik gleich, nur
                         die bekannte Fläche kommt aus den belegten Zellen der Karte; --planner=volumen hat seine eigene Karte
    --lit-kandidaten=N     Kandidaten (Naazare: Positionen) pro Runde; Standard je Verfahren 150 / 80 / 300
    --unsicherheit-gewicht=0.5   Gewicht des Unsicherheits-Gewinns im Score (nur --planner=unsicherheit; 0 = nur Zusatzkandidaten)
    --unsicherheit-kandidaten=30 Zusatzkandidaten gezielt auf unsichere Stellen
    --ohne-roboter       nur Handstück-Kollision prüfen, keinen Roboter (so wie früher)
    --endvoxel=0.4       Voxelgröße des Endmodells in mm (kleiner = feiner, mehr Speicher/Zeit; 0.2 ≈ 1,5 GB RAM)
    --mund=mund_spalt20  anderes Mundmodell aus models/<name>/ (z. B. Lippen/Wangen 20 mm abgehalten,
                         erzeugt mit tools/build_mouth.py --gap=20 --out=../models/mund_spalt20)
    --ohne-ausgleich     kein Pose-Ausgleich gegen ICP-Drift (pose_graph.py), nur ICP beim Einfügen
    --fahrkosten=0.1     Abzug für lange Fahrten in der Kandidaten-Reihenfolge (0 = aus), siehe nbv_blind.py
    --min-randstueck=6   Randstücke mit weniger Punkten ignorieren (Standard jetzt 6, früher 12)
    --rand-radius=2.5    Randpunkte näher als so viele mm gehören zum selben Randstück
    --icp-verfahren=ebene  Registrierung: ebene (Point-to-Plane + Tukey, wie bisher) | gicp (Generalized ICP)
    --icp-ziel=punkte      punkte (alle bisherigen Messpunkte, wie bisher) | volumen (Scan-to-Model gegen eine TSDF-Oberfläche)
    --icp-filter-winkel=75 nur für die ICP-Quellpunkte: zu flach getroffene Punkte nicht benutzen (0 = aus)
    --icp-filter-kante=0.1 ... und Punkte an Tiefensprüngen, 2. Differenz in mm (0 = aus)
    --endtrunc=1.6       Trunkierung der End-TSDF in mm (Standard: 4 Voxel); unabhängig von --endvoxel
    --wachstum-min=0.002 Notbremse: weniger als so viel neue Fläche pro Scan (Anteil) ... (0 = Notbremse aus)
    --wachstum-fenster=10 ... in so vielen Scans hintereinander -> Ende (nur wenn noch Rand offen ist)
Qualitäts-Optionen (ohne Angabe verhält sich der Lauf wie bisher):
    --winkelfilter=75    Pixel verwerfen, deren Strahl flacher auf die Fläche trifft als 90° - N (N = Wert in °, 0 = aus);
                         die Normale wird nur aus dem Tiefenbild geschätzt (scan_filter.py)
    --kantenfilter=0.1   Pixel an Tiefensprüngen verwerfen, zweite Differenz in mm (0 = aus)
    --rekonstruktion=eigen   Endmodell mit eigener TSDF-Fusion (tsdf_fusion.py) statt Open3D (open3d = wie bisher)
    --min-beobachtungen=2    nur mit eigen: Voxel, die weniger Scans gesehen haben, kommen nicht ins Netz
    --fusion-gewicht=2       nur mit eigen: Messung zählt mit cos(Einfallswinkel)^Wert (0 = alle gleich, wie bisher)
    --fusion-mindestgewicht=1.5  nur mit eigen: Netz nur, wo das Gesamtgewicht der Ecken so hoch ist (0 = aus)
    --fusion-bilinear        nur mit eigen: Tiefe zwischen vier Pixeln interpolieren (glattere Fläche, aus = wie bisher)
    --netz-glaetten=10       ZUSÄTZLICH zur rekonstruktion.stl eine geglättete Kopie (Taubin, 10 Durchgänge) speichern
                             und im Bericht getrennt bewerten; die rekonstruktion.stl bleibt unverändert
    --ueberlappung=50    Mindestüberlappung für ICP in % des Messfelds (Standard: 40 mm² = etwa 15 %): ein Kandidat zählt nur,
                         wenn so viel schon bekannte Oberfläche im Messfeld liegt (nbv_blind.MIN_OVERLAP_MM2)
    --luecken-max=10     Phase 3 nach normalem Ende und Verdichtung: Löcher im Zwischennetz suchen und gezielt nachscannen,
                         höchstens so viele Zusatzscans (0 = aus; Logik in luecken_phase.py); --luecken-min=8 = kleinste
                         Randkette (Netzpunkte), die noch als Loch zählt
    --verdichtung-winkel=60  Zusatzphase nach dem normalen Ende: Stellen nachscannen, deren BESTER Einfallswinkel
                             flacher als das ist (0 = aus); --verdichtung-max=40 begrenzt die Zusatzscans
Im Bericht steht immer der Fehler der Netzpunkte nach bestem Einfallswinkel (0-30°, 30-60°, 60-75°, 75-90°).
Ergebnis in results/auto_scan[_volumen][...]/:
    rekonstruktion.stl   Endmodell (mm, gleiches Koordinatensystem wie die Kiefer-STLs)
    scan_posen.json      Posen aller Scans (für tools/coverage_analysis.py)
    planer_zustand.npz   Endzustand der Planerkarte: Randpunkte + Etikett warum nicht weiter verfolgt (dto.)
    bericht.txt/.json    Stoppgrund, Scans, Laufzeit, Fahrwege, Genauigkeit und Vollständigkeit gegen die Referenz

Quellen: siehe QUELLEN.md (Zuordnung Baustein → Quelle → Eigenanteil, Literaturverzeichnis).
Taubin-Glättung der Ansichtskopie (--netz-glaetten): Taubin 1995; die rekonstruktion.stl bleibt unverändert.
"""

import os
import sys
import time
import json
import numpy as np
import open3d as o3d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import oral_cavity
from scene import Scene
from scanner import VirtualScanner
from registration import RegisteringTSDFMap
from nbv_blind import BlindNBVPlanner
from nbv_volumetric import VolumetricNBVPlanner
from nbv_lookahead import LookaheadNBVPlanner
from nbv_randvorhersage import RandvorhersagePlanner
from nbv_unsicherheit import UnsicherheitPlanner
from nbv_literatur import LiteraturPlanner, NaazarePlanner, IslerPlanner, VasquezPlanner
from nbv_bewertung import BEW_PLANNERS
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))


def _opt(name, default):
    for a in sys.argv[1:]:
        if a.startswith(f"--{name}="):
            v = a.split("=", 1)[1]
            return v if isinstance(default, str) else type(default)(v)
    return default


_VA_DEFAULT = oral_cavity.OMNI_VIEW_ANGLE_DEG
VIEW_ANGLE = _opt("view-angle", oral_cavity.OMNI_VIEW_ANGLE_DEG)   # Winkel Blick <-> Schaft (Grad)
oral_cavity.OMNI_VIEW_ANGLE_DEG = VIEW_ANGLE
IDEAL     = "--ideal" in sys.argv
USE_ICP   = "--no-icp" not in sys.argv and not IDEAL
NOISE_MM  = 0.0 if IDEAL else _opt("noise-mm", 0.5)
NOISE_DEG = 0.0 if IDEAL else _opt("noise-deg", 0.3)
MAX_SCANS = _opt("max-scans", 150)
SEED      = _opt("seed", 0)
PLANNER   = _opt("planner", "voxel")
LA_GAMMA  = _opt("lookahead-gamma", LookaheadNBVPlanner.LOOKAHEAD_GAMMA)
LA_TOP    = _opt("lookahead-top", LookaheadNBVPlanner.LOOKAHEAD_TOP)
LA_POOL   = _opt("lookahead-pool", LookaheadNBVPlanner.LOOKAHEAD_POOL)
PV_ANTEIL = _opt("vorhersage-anteil", RandvorhersagePlanner.PRED_FRAC)
PV_KIPP   = _opt("vorhersage-kipp", RandvorhersagePlanner.PRED_TILT_DEG)
PV_RICHTUNG = _opt("vorhersage-kipprichtung", RandvorhersagePlanner.PRED_TILT_MODE)
UN_GEWICHT = _opt("unsicherheit-gewicht", UnsicherheitPlanner.UNC_WEIGHT)
UN_KAND    = _opt("unsicherheit-kandidaten", UnsicherheitPlanner.UNC_CANDS)
LIT_PLANNERS = ("naazare", "isler", "vasquez")           # Literatur-Verfahren (nbv_literatur.py)
_LIT_CLASS = {"naazare": NaazarePlanner, "isler": IslerPlanner, "vasquez": VasquezPlanner}
BEWERTUNG  = _opt("bewertung", "")                       # Baseline-Ablauf mit dem Gewinn eines Literatur-Verfahrens (nbv_bewertung.py)
if BEWERTUNG not in ("",) + tuple(BEW_PLANNERS):
    sys.exit("--bewertung=naazare, isler oder vasquez")
if BEWERTUNG and PLANNER != "voxel":
    sys.exit("--bewertung gibt es nur mit --planner=voxel (Baseline-Ablauf)")
LIT_NAME   = BEWERTUNG or PLANNER                        # welches Literatur-Verfahren (Parameter naazare-*, isler-*, vasquez-*)
KARTE      = _opt("karte", "")
if KARTE not in ("", "voxel", "belegung", "tsdf"):
    sys.exit("--karte muss voxel, belegung oder tsdf sein")
if not KARTE:
    KARTE = "belegung" if (PLANNER in LIT_PLANNERS or BEWERTUNG) else "voxel"
if KARTE == "voxel" and (PLANNER in LIT_PLANNERS or BEWERTUNG):
    sys.exit("Die Literatur-Bewertungen brauchen die Zustände frei/unbekannt/belegt: --karte=belegung oder tsdf")
if PLANNER == "volumen" and KARTE != "voxel":
    sys.exit("--planner=volumen hat seine eigene Volumenkarte (TSDF); --karte gilt dafür nicht")
MAP_LABEL = {"voxel": "Voxelkarte", "belegung": "Belegungsgitter", "tsdf": "TSDF-Karte"}[KARTE]
LIT_KAND   = _opt("lit-kandidaten", _LIT_CLASS.get(PLANNER, LiteraturPlanner).N_CANDS)
NZ_WF      = _opt("naazare-wf", NaazarePlanner.W_F)
NZ_WV      = _opt("naazare-wv", NaazarePlanner.W_V)
NZ_RICHT   = _opt("naazare-richtungen", NaazarePlanner.ORIENT_TRIES)
IS_VARIANTE = _opt("isler-variante", IslerPlanner.VARIANT)
VG_SCHWELLE = _opt("vasquez-schwelle", VasquezPlanner.SUR_MIN)
IS_KOSTEN  = _opt("isler-kosten", int(IslerPlanner.COST))
MUND      = _opt("mund", "")
END_VOXEL_MM = _opt("endvoxel", 0.4)                  # Voxelgröße des Endmodells (TSDF), Trunkierung = 4 Voxel
oral_cavity.set_mouth(MUND)
WINKELFILTER   = _opt("winkelfilter", 0.0)
KANTENFILTER   = _opt("kantenfilter", 0.0)
REKONSTRUKTION = _opt("rekonstruktion", "open3d")
MIN_BEOB       = _opt("min-beobachtungen", 1)
FUSION_GEWICHT = _opt("fusion-gewicht", 0.0)           # 0 = alle Messungen gleich; sonst Gewicht cos(Einfallswinkel)^Wert
FUSION_BILINEAR = "--fusion-bilinear" in sys.argv       # Tiefe zwischen Pixeln interpolieren (glattere Fläche)
NETZ_GLAETTEN  = _opt("netz-glaetten", 0)               # >0: ZUSÄTZLICH geglättete Kopie (Taubin, so viele Durchgänge)
FUSION_MINGEW  = _opt("fusion-mindestgewicht", 0.0)    # 0 = aus; sonst Würfel nur bei mindestens diesem Gesamtgewicht
UEBERLAPPUNG   = _opt("ueberlappung", 0.0)             # 0 = Standard (40 mm²); sonst Prozent des Messfelds
LUECKEN_MAX    = _opt("luecken-max", 0)                # 0 = Lückenphase aus
LUECKEN_MIN    = _opt("luecken-min", 8)
VERDICHTUNG_WINKEL = _opt("verdichtung-winkel", 0.0)
VERDICHTUNG_MAX = _opt("verdichtung-max", BlindNBVPlanner.DENSIFY_MAX)
MIN_RANDSTUECK = _opt("min-randstueck", BlindNBVPlanner.FRONTIER_MIN_CLUSTER)
RAND_RADIUS    = _opt("rand-radius", BlindNBVPlanner.FRONTIER_CLUSTER_MM)
ICP_VERFAHREN  = _opt("icp-verfahren", "ebene")
ICP_ZIEL       = _opt("icp-ziel", "punkte")
ICP_FILTER_WINKEL = _opt("icp-filter-winkel", 0.0)
ICP_FILTER_KANTE  = _opt("icp-filter-kante", 0.0)
ENDTRUNC_MM    = _opt("endtrunc", 0.0)                 # 0 = 4 Voxel
if ICP_VERFAHREN not in ("ebene", "gicp") or ICP_ZIEL not in ("punkte", "volumen"):
    sys.exit("--icp-verfahren=ebene|gicp  und  --icp-ziel=punkte|volumen")
WACHSTUM_MIN   = _opt("wachstum-min", BlindNBVPlanner.GROWTH_MIN)
WACHSTUM_FENSTER = _opt("wachstum-fenster", BlindNBVPlanner.GROWTH_WINDOW)
if REKONSTRUKTION not in ("open3d", "eigen"):
    sys.exit("--rekonstruktion=open3d oder --rekonstruktion=eigen")
if REKONSTRUKTION == "open3d" and MIN_BEOB > 1:
    sys.exit("--min-beobachtungen braucht --rekonstruktion=eigen")
if REKONSTRUKTION == "open3d" and (FUSION_GEWICHT or FUSION_MINGEW or FUSION_BILINEAR):
    sys.exit("--fusion-gewicht, --fusion-mindestgewicht und --fusion-bilinear brauchen --rekonstruktion=eigen")
if REKONSTRUKTION == "eigen":              # vor dem langen Lauf prüfen, nicht erst beim Endmodell
    try:
        import skimage.measure             # noqa: F401  (Marching Cubes der eigenen Fusion)
    except ImportError:
        sys.exit("--rekonstruktion=eigen braucht scikit-image: poetry add scikit-image")
USE_ROBOT = "--ohne-roboter" not in sys.argv
GLOBAL_OPT = "--ohne-ausgleich" not in sys.argv
MOTION_PENALTY = _opt("fahrkosten", BlindNBVPlanner.MOTION_PENALTY)
if PV_RICHTUNG not in ("zufall", "unbekannt"):
    sys.exit("--vorhersage-kipprichtung=zufall oder unbekannt")
if PLANNER not in ("voxel", "volumen", "lookahead", "randvorhersage", "unsicherheit") + LIT_PLANNERS:
    sys.exit("--planner=voxel, volumen, lookahead, randvorhersage, unsicherheit, naazare, isler oder vasquez")
if IS_VARIANTE not in ("oa", "uv", "rsv", "rse", "comb"):
    sys.exit("--isler-variante=oa, uv, rsv, rse oder comb")

SRC = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SRC, "results", "auto_scan" + ("" if PLANNER == "voxel" else "_" + PLANNER)
                   + ("" if PLANNER != "lookahead" else f"_g{LA_GAMMA:g}_top{LA_TOP}_pool{LA_POOL}")
                   + ("" if PLANNER != "randvorhersage" else f"_a{PV_ANTEIL:g}_kipp{PV_KIPP:g}" + ("" if PV_RICHTUNG == "zufall" else "_" + PV_RICHTUNG))
                   + ("" if PLANNER != "unsicherheit" else f"_w{UN_GEWICHT:g}_k{UN_KAND}")
                   + ("" if PLANNER != "naazare" else f"_wf{NZ_WF:g}_wv{NZ_WV:g}_r{NZ_RICHT}")
                   + ("" if PLANNER != "isler" else f"_{IS_VARIANTE}" + ("" if IS_KOSTEN else "_ohnekosten"))
                   + ("" if PLANNER != "vasquez" else f"_s{VG_SCHWELLE:g}")
                   + ("" if PLANNER not in LIT_PLANNERS else f"_n{LIT_KAND}")
                   + ("" if KARTE == ("belegung" if (PLANNER in LIT_PLANNERS or BEWERTUNG) else "voxel") else f"_karte_{KARTE}")
                   + ("" if not BEWERTUNG else f"_bew_{BEWERTUNG}")
                   + ("" if not MUND else "_" + MUND) + ("" if SEED == 0 else f"_seed{SEED}")
                   + ("" if USE_ROBOT else "_ohne_roboter") + ("_ideal" if IDEAL else ("" if USE_ICP else "_ohne_icp"))
                   + ("" if GLOBAL_OPT else "_ohne_ausgleich")
                   + ("" if MOTION_PENALTY == BlindNBVPlanner.MOTION_PENALTY else f"_fahrkosten{MOTION_PENALTY:g}")
                   + ("" if abs(VIEW_ANGLE - _VA_DEFAULT) < 1e-9 else f"_winkel{VIEW_ANGLE:g}")
                   + ("" if MIN_RANDSTUECK == BlindNBVPlanner.FRONTIER_MIN_CLUSTER else f"_randstueck{MIN_RANDSTUECK}")
                   + ("" if RAND_RADIUS == BlindNBVPlanner.FRONTIER_CLUSTER_MM else f"_randradius{RAND_RADIUS:g}")
                   + ("" if WACHSTUM_MIN == BlindNBVPlanner.GROWTH_MIN and WACHSTUM_FENSTER == BlindNBVPlanner.GROWTH_WINDOW
                      else f"_wachstum{WACHSTUM_MIN:g}x{WACHSTUM_FENSTER}")
                   + ("" if ICP_VERFAHREN == "ebene" else f"_{ICP_VERFAHREN}")
                   + ("" if ICP_ZIEL == "punkte" else "_icpvolumen")
                   + ("" if not (ICP_FILTER_WINKEL or ICP_FILTER_KANTE) else "_icpfilter")
                   + ("" if not ENDTRUNC_MM else f"_trunc{ENDTRUNC_MM:g}")
                   + ("" if END_VOXEL_MM == 0.4 else f"_voxel{END_VOXEL_MM:g}")
                   + ("" if not WINKELFILTER else f"_wf{WINKELFILTER:g}")
                   + ("" if not KANTENFILTER else f"_kf{KANTENFILTER:g}")
                   + ("" if not UEBERLAPPUNG else f"_ueb{UEBERLAPPUNG:g}")
                   + ("" if not VERDICHTUNG_WINKEL else f"_verdichtung{VERDICHTUNG_WINKEL:g}")
                   + ("" if not LUECKEN_MAX else f"_luecken{LUECKEN_MAX:g}")
                   + ("" if not VERDICHTUNG_WINKEL or VERDICHTUNG_MAX == BlindNBVPlanner.DENSIFY_MAX else f"_vmax{VERDICHTUNG_MAX:g}")
                   + ("" if REKONSTRUKTION == "open3d" else f"_{REKONSTRUKTION}")
                   + ("" if MIN_BEOB <= 1 else f"_minbeob{MIN_BEOB}")
                   + ("" if not FUSION_GEWICHT else f"_fw{FUSION_GEWICHT:g}")
                   + ("" if not FUSION_MINGEW else f"_fmg{FUSION_MINGEW:g}")
                   + ("" if not FUSION_BILINEAR else "_bil")
                   + ("" if not NETZ_GLAETTEN else f"_glatt{NETZ_GLAETTEN:g}"))
if hasattr(oral_cavity, "upper_path"):
    STL = oral_cavity.upper_path()   # Standard: models/_UpperJaw.stl, sonst die STL im Mundmodell-Ordner
else:                                # ältere oral_cavity.py (ohne Bits2Bites-Import)
    STL = os.path.join(SRC, "..", "models", "_UpperJaw.stl")


def nach_einfall(recon, reference, d_acc, frames, scanner, max_dz_mm=0.3):
    """Fehler der Netzpunkte nach dem BESTEN Einfallswinkel, unter dem ein registrierter Scan sie gesehen hat.
    Gesehen = Punkt projiziert in das Bild und die gemessene Tiefe am Pixel stimmt auf max_dz_mm mit der Tiefe des
    Punkts überein (also nicht verdeckt). Die Flächennormale kommt aus der Referenz (nur Auswertung, nie vom Planer)."""
    V = np.asarray(recon.vertices, np.float64)
    ref = o3d.t.geometry.RaycastingScene()
    ref.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(reference))
    cp = ref.compute_closest_points(o3d.core.Tensor(V.astype(np.float32)))
    reference.compute_triangle_normals()
    N = np.asarray(reference.triangle_normals)[cp["primitive_ids"].numpy()]
    best = np.zeros(len(V))
    seen_any = np.zeros(len(V), bool)
    for depth, E in frames:
        E = np.asarray(E, np.float64)
        Pc = V @ E[:3, :3].T + E[:3, 3]
        z = Pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = np.rint(scanner.fx * Pc[:, 0] / z + scanner.cx).astype(int)
            v = np.rint(scanner.fy * Pc[:, 1] / z + scanner.cy).astype(int)
        inb = (z > 0) & (u >= 0) & (u < scanner.img_width) & (v >= 0) & (v < scanner.img_height)
        idx = np.where(inb)[0]
        dz = np.abs(depth[v[idx], u[idx]] - z[idx]) * 1e3
        seen = idx[(depth[v[idx], u[idx]] > 0) & (dz < max_dz_mm)]
        if not len(seen):
            continue
        c = -E[:3, :3].T @ E[:3, 3]                                  # Projektionszentrum (Welt)
        dirv = c - V[seen]
        cosv = np.abs(np.sum(N[seen] * dirv, axis=1)) / (np.linalg.norm(dirv, axis=1) + 1e-12)
        best[seen] = np.maximum(best[seen], cosv)
        seen_any[seen] = True
    ang = np.degrees(np.arccos(np.clip(best, 0, 1)))
    out = {}
    for name, lo, hi in (("0-30", 0, 30), ("30-60", 30, 60), ("60-75", 60, 75), ("75-90", 75, 90.01)):
        m = seen_any & (ang >= lo) & (ang < hi)
        out[name] = ({"n": int(m.sum()), "mittel": float(d_acc[m].mean()), "median": float(np.median(d_acc[m])),
                      "rms": float(np.sqrt((d_acc[m] ** 2).mean())), "p95": float(np.percentile(d_acc[m], 95))} if m.any() else None)
    m = ~seen_any
    out["von_keinem_scan_gesehen"] = ({"n": int(m.sum()), "mittel": float(d_acc[m].mean()), "median": float(np.median(d_acc[m])),
                                       "rms": float(np.sqrt((d_acc[m] ** 2).mean())), "p95": float(np.percentile(d_acc[m], 95))}
                                      if m.any() else None)
    return out


def evaluate(recon, reference, n_samples=200000, frames=None, scanner=None):
    """Genauigkeit (Rekonstruktion -> Referenz) und Vollständigkeit (Referenz -> Rekonstruktion), mm."""
    ref = o3d.t.geometry.RaycastingScene()
    ref.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(reference))
    V = np.asarray(recon.vertices, dtype=np.float32)
    d_acc = ref.compute_distance(o3d.core.Tensor(V)).numpy() * 1e3

    rec = o3d.t.geometry.RaycastingScene()
    rec.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(recon))
    S = np.asarray(reference.sample_points_uniformly(n_samples).points, dtype=np.float32)
    d_cmp = rec.compute_distance(o3d.core.Tensor(S)).numpy() * 1e3
    # frei liegender Teil der Kiefer (nicht im Weichgewebe versteckt) – nur der ist überhaupt scanbar
    free = oral_cavity._tissue_sd(S.astype(np.float64), exact=True) > 0.0005
    res = {
        "genauigkeit_mittel_mm": float(d_acc.mean()),
        "genauigkeit_rms_mm": float(np.sqrt((d_acc ** 2).mean())),
        "genauigkeit_p95_mm": float(np.percentile(d_acc, 95)),
        "vollst_gesamt_0.5mm": float((d_cmp < 0.5).mean() * 100),
        "vollst_gesamt_1.0mm": float((d_cmp < 1.0).mean() * 100),
        "vollst_freiliegend_0.5mm": float((d_cmp[free] < 0.5).mean() * 100),
        "vollst_freiliegend_1.0mm": float((d_cmp[free] < 1.0).mean() * 100),
        "anteil_freiliegend": float(free.mean() * 100),
    }
    if frames is not None and scanner is not None and len(V):
        res["nach_einfall"] = nach_einfall(recon, reference, d_acc, frames, scanner)
    return res


def main():
    global MOTION_PENALTY
    os.makedirs(OUT, exist_ok=True)
    t_start = time.time()
    scene = Scene(STL, gui=False)
    VirtualScanner.FILTER_MAX_ANGLE_DEG = WINKELFILTER      # Güteprüfung der Tiefenbilder (0 = aus)
    VirtualScanner.FILTER_EDGE_MM = KANTENFILTER
    scanner = VirtualScanner(scene, seed=SEED)
    RegisteringTSDFMap.TRACK_ANGLE = bool(VERDICHTUNG_WINKEL) or PLANNER == "unsicherheit"
    RegisteringTSDFMap.ICP_QUAL_ANGLE_DEG = ICP_FILTER_WINKEL
    RegisteringTSDFMap.ICP_QUAL_EDGE_MM = ICP_FILTER_KANTE
    tsdf = RegisteringTSDFMap(scanner, voxel_size=0.001, reference_mesh=scene.mesh,
                              noise_t_mm=NOISE_MM, noise_r_deg=NOISE_DEG, use_icp=USE_ICP, seed=SEED,
                              global_opt=GLOBAL_OPT, icp_method=ICP_VERFAHREN, icp_target=ICP_ZIEL)
    if (PLANNER in LIT_PLANNERS or BEWERTUNG) and KARTE == "tsdf":
        from tsdf_belegung import TSDFBelegung
        LiteraturPlanner.MAP_CLASS = TSDFBelegung          # gilt auch für Naazare/Isler/Vasquez (erben von LiteraturPlanner)
    if PLANNER not in LIT_PLANNERS and PLANNER != "volumen" and not BEWERTUNG:
        BlindNBVPlanner.KARTE = KARTE                      # Basis, Lookahead, Randvorhersage, Unsicherheit
    planner = {"volumen": VolumetricNBVPlanner, "lookahead": LookaheadNBVPlanner,
               "randvorhersage": RandvorhersagePlanner, "unsicherheit": UnsicherheitPlanner,
               **_LIT_CLASS}.get(PLANNER, BEW_PLANNERS[BEWERTUNG] if BEWERTUNG else BlindNBVPlanner)(scene, scanner, tsdf, seed=SEED)
    if PLANNER in LIT_PLANNERS:
        planner.N_CANDS = LIT_KAND
    if LIT_NAME == "naazare":
        planner.W_F, planner.W_V, planner.ORIENT_TRIES = NZ_WF, NZ_WV, NZ_RICHT
    if LIT_NAME == "isler":
        planner.VARIANT, planner.COST = IS_VARIANTE, bool(IS_KOSTEN)
    if LIT_NAME == "vasquez":
        planner.SUR_MIN = VG_SCHWELLE
    if PLANNER == "unsicherheit":
        planner.UNC_WEIGHT, planner.UNC_CANDS = UN_GEWICHT, UN_KAND
    if PLANNER == "randvorhersage":
        planner.PRED_FRAC, planner.PRED_TILT_DEG, planner.PRED_TILT_MODE = PV_ANTEIL, PV_KIPP, PV_RICHTUNG
    if PLANNER == "lookahead":
        planner.LOOKAHEAD_GAMMA, planner.LOOKAHEAD_TOP, planner.LOOKAHEAD_POOL = LA_GAMMA, LA_TOP, LA_POOL
    planner.MAX_SCANS = MAX_SCANS
    if PLANNER in LIT_PLANNERS and not any(a.startswith("--fahrkosten=") for a in sys.argv[1:]):
        MOTION_PENALTY = type(planner).MOTION_PENALTY       # Literatur-Verfahren: ohne Fahrkosten (siehe nbv_literatur.py)
    planner.MOTION_PENALTY = MOTION_PENALTY
    planner.FRONTIER_MIN_CLUSTER = MIN_RANDSTUECK
    planner.FRONTIER_CLUSTER_MM = RAND_RADIUS
    planner.GROWTH_MIN = WACHSTUM_MIN
    planner.GROWTH_WINDOW = WACHSTUM_FENSTER
    planner.DENSIFY_MIN_COS = float(np.cos(np.radians(VERDICHTUNG_WINKEL))) if VERDICHTUNG_WINKEL else 0.0
    planner.DENSIFY_MAX = VERDICHTUNG_MAX
    if UEBERLAPPUNG:
        planner.MIN_OVERLAP_MM2 = UEBERLAPPUNG / 100.0 * scanner.FIELD_MM[0] * scanner.FIELD_MM[1]
    robot = None
    if USE_ROBOT:
        from ur5e_robot import UR5e
        robot = UR5e()

        def drive(cam, tgt, name):
            print("    " + robot.format_move(robot.execute(cam, tgt, name)))
        planner.motion_validator = robot.motion_ok      # nur Kandidaten, deren Fahrt die Prüfung besteht
        planner.motion_executor = drive
    if not USE_ICP:
        planner.MIN_OVERLAP_MM2 = 0.0      # ohne ICP braucht es keine Überlappung

    planner.run_start()
    planner.run_nbv(min_gain=1e-4)
    n_regular = len(planner.scan_positions)
    if VERDICHTUNG_WINKEL:
        planner.run_densify()
    n_gap, gap_why, gap_hist = 0, "", []
    if LUECKEN_MAX:
        import luecken_phase
        luecken_phase.LUECKEN_MIN_PUNKTE = LUECKEN_MIN
        _gv = max(END_VOXEL_MM, 0.4)                     # Zwischennetz höchstens so fein wie 0,4 mm (Rechenzeit)
        _gt = ENDTRUNC_MM if ENDTRUNC_MM else 4 * _gv

        def _gap_mesh():
            return tsdf.reconstruct(voxel_size=_gv * 1e-3, sdf_trunc=_gt * 1e-3, method=REKONSTRUKTION, min_obs=MIN_BEOB,
                                    weight_pow=FUSION_GEWICHT, min_weight=FUSION_MINGEW, bilinear=FUSION_BILINEAR)
        n_gap, gap_why, gap_hist = luecken_phase.run_gap_phase(planner, _gap_mesh, LUECKEN_MAX)
    t_scan = time.time() - t_start

    if not tsdf._frames:
        print("Keine Scandaten – Abbruch.")
        return
    try:                                   # Endzustand des Planers (Randpunkte und warum sie nicht weiter verfolgt wurden)
        fs = planner.final_state_labels()
        if fs is not None:
            np.savez(os.path.join(OUT, "planer_zustand.npz"), pts_mm=fs[0] * 1e3, label=fs[1])
    except Exception as e:
        print(f"  (Planer-Endzustand nicht gespeichert: {e})")
    print("\nErstelle Endmodell aus allen Scans…")
    recon = tsdf.reconstruct(voxel_size=END_VOXEL_MM * 1e-3, sdf_trunc=(ENDTRUNC_MM if ENDTRUNC_MM else 4 * END_VOXEL_MM) * 1e-3,
                             method=REKONSTRUKTION, min_obs=MIN_BEOB,
                             weight_pow=FUSION_GEWICHT, min_weight=FUSION_MINGEW, bilinear=FUSION_BILINEAR)
    m_mm = o3d.geometry.TriangleMesh(recon)
    m_mm.scale(1000.0, center=[0, 0, 0])
    m_mm.compute_triangle_normals()
    o3d.io.write_triangle_mesh(os.path.join(OUT, "rekonstruktion.stl"), m_mm)

    ev_glatt = None
    if NETZ_GLAETTEN:
        sm = o3d.geometry.TriangleMesh(recon).filter_smooth_taubin(number_of_iterations=int(NETZ_GLAETTEN))
        sm.compute_vertex_normals()
        sm_mm = o3d.geometry.TriangleMesh(sm)
        sm_mm.scale(1000.0, center=[0, 0, 0])
        sm_mm.compute_triangle_normals()
        o3d.io.write_triangle_mesh(os.path.join(OUT, "rekonstruktion_geglaettet.stl"), sm_mm)
        ev_glatt = evaluate(sm, scene.mesh)

    print("Vergleiche mit der Ausgangs-STL…")
    ev = evaluate(recon, scene.mesh, frames=tsdf._frames, scanner=scanner)
    n_tri = len(scene.mesh.triangles)
    info = {
        "modus": "ideal" if IDEAL else ("Rauschen+ICP" if USE_ICP else "Rauschen ohne ICP"),
        "pose_rauschen": [NOISE_MM, NOISE_DEG],
        "stoppgrund": planner.stop_reason,
        "scans": len(planner.scan_positions),
        "scans_verworfen": tsdf.n_rejected,
        "laufzeit_s": round(t_scan, 1),
        "punktfehler_rms_mm": tsdf.mean_point_error_mm(),
        "punktfehler_nach_ausgleich_rms_mm": tsdf.current_point_error_mm(),
        "pose_ausgleich": tsdf.opt_log,
        "fahrkosten_gewicht": MOTION_PENALTY,
        "fahrkosten_geschaetzt_mittel": ([float(np.mean([m[i] for m in planner.motion_log])) for i in range(3)]
                                         if planner.motion_log else None),
        "punkte_zu_referenz_rms_mm": tsdf.model_error_mm(),
        "getroffene_dreiecke_%": len(tsdf.hit_triangles) / n_tri * 100,
        "planer": PLANNER,
        "blickwinkel_grad": VIEW_ANGLE,
        "seed": SEED,
        "mundmodell": MUND or "standard",
        "planungszeit_s_pro_scan": float(np.mean(planner.timing)) if planner.timing else 0.0,
        "kandidaten_wegen_fahrt_verworfen": planner.n_motion_rejected,
        "optionen": {"winkelfilter_grad": WINKELFILTER, "kantenfilter_mm": KANTENFILTER, "rekonstruktion": REKONSTRUKTION,
                     "min_beobachtungen": MIN_BEOB, "verdichtung_winkel_grad": VERDICHTUNG_WINKEL,
                     "min_randstueck": MIN_RANDSTUECK, "rand_radius_mm": RAND_RADIUS,
                     "wachstum_min": WACHSTUM_MIN, "wachstum_fenster": WACHSTUM_FENSTER,
                     "icp_verfahren": ICP_VERFAHREN, "icp_ziel": ICP_ZIEL, "icp_filter_winkel": ICP_FILTER_WINKEL,
                     "icp_filter_kante": ICP_FILTER_KANTE, "endvoxel_mm": END_VOXEL_MM,
                     "endtrunc_mm": ENDTRUNC_MM or 4 * END_VOXEL_MM},
        "scans_regulaer": n_regular,
        "scans_verdichtung": planner.n_densify,
        "scans_luecken": n_gap, "luecken_randpunkte_verlauf": gap_hist,
        **ev,
    }
    # Posen aller Scans (mm) für tools/coverage_analysis.py: wahre Pose + ob der Scan von der Registrierung angenommen wurde
    with open(os.path.join(OUT, "scan_posen.json"), "w", encoding="utf-8") as f:
        json.dump([{"cam_mm": [v * 1e3 for v in c], "tgt_mm": [v * 1e3 for v in t],
                    "angenommen": bool(r.get("accepted", True))}
                   for (c, t), r in zip(planner.scan_poses, tsdf.reg_log)], f)
    if robot is not None:
        info["roboter"] = robot.path_summary()
        info["fahrten"] = robot.log
    if PLANNER == "volumen":
        info["volumenkarte"] = planner.volume.stats()
    info["karte"] = "volumen" if PLANNER == "volumen" else KARTE
    if PLANNER not in LIT_PLANNERS and getattr(planner, "_kmap", None) is not None:
        info["belegungsgitter"] = planner._kmap.stats()
    if BEWERTUNG:
        info["bewertung"] = BEWERTUNG
        info["belegungsgitter"] = planner.occ.stats()
        info["bewertung_gewinn_mittel"] = float(np.mean(planner.gain_log)) if planner.gain_log else 0.0
    if PLANNER in LIT_PLANNERS:
        info["belegungsgitter"] = planner.occ.stats()
        info["literatur_parameter"] = {"kandidaten_pro_runde": LIT_KAND, "kipp_grad": planner.CAND_TILT_DEG,
                                       "gewinn_mittel": float(np.mean(planner.gain_log)) if planner.gain_log else 0.0}
    lines = [
        "Automatischer Scan – Bericht",
        f"Planer: {dict(voxel='Baseline (Voxelkarte)', volumen='Volumenkarte (TSDF + Freiraum)', lookahead=f'Lookahead (Voxelkarte, Gewicht {LA_GAMMA:g}, Top {LA_TOP}, Pool {LA_POOL})', randvorhersage=f'Randvorhersage (Voxelkarte, Anteil {PV_ANTEIL:g}, Kippen {PV_KIPP:g}° {PV_RICHTUNG})', unsicherheit=f'Unsicherheit (Voxelkarte, Gewicht {UN_GEWICHT:g}, {UN_KAND} Zusatzkandidaten)', naazare=f'Naazare 2022 (Belegungsgitter, regelbasiert, w_f {NZ_WF:g}, w_v {NZ_WV:g}, {NZ_RICHT} Richtungen, {LIT_KAND} Positionen)', isler=f'Isler 2016 (Belegungsgitter, Informationsgewinn, Variante {IS_VARIANTE}, {"mit" if IS_KOSTEN else "ohne"} Fahrkosten, {LIT_KAND} Kandidaten)', vasquez=f'Vasquez-Gomez 2013 (Belegungsgitter, Stichprobe + HRT, Schwelle {VG_SCHWELLE:g}, {LIT_KAND} Kandidaten)')[PLANNER].replace('Belegungsgitter' if PLANNER in LIT_PLANNERS else 'Voxelkarte', MAP_LABEL)}",
        f"Mundmodell: {MUND or 'Standard (Lippen/Wangen in Ruhe, Spalt 2 mm)'}",
        f"Modus: {info['modus']} (Pose-Rauschen σ {NOISE_MM} mm / {NOISE_DEG}°), Scanner: Omnicam-Modell, Winkel Blick/Schaft {VIEW_ANGLE:g}°",
        f"Stoppgrund: {info['stoppgrund']}",
        f"Scans: {info['scans']} (davon {info['scans_verworfen']} von ICP verworfen), Laufzeit {info['laufzeit_s']} s "
        f"(Planung Ø {info['planungszeit_s_pro_scan']:.1f} s pro Scan)",
        f"Registrierung: Punktfehler RMS beim Einfügen {info['punktfehler_rms_mm']:.3f} mm"
        + (f", nach Pose-Ausgleich {info['punktfehler_nach_ausgleich_rms_mm']:.3f} mm" if tsdf.opt_log else "")
        + f" (registrierte Messpunkte -> Referenzoberfläche RMS {info['punkte_zu_referenz_rms_mm']:.3f} mm)",
        (f"Pose-Ausgleich: {len(tsdf.opt_log)}× (alle {tsdf.OPT_EVERY} Scans + am Ende), zuletzt "
         f"{tsdf.opt_log[-1]['kanten']} Kanten zwischen überlappenden Scans" if tsdf.opt_log
         else "Pose-Ausgleich: aus" if not GLOBAL_OPT else "Pose-Ausgleich: nicht nötig (keine Kanten)"),
        f"Fahrkosten in der Reihenfolge: Gewicht {MOTION_PENALTY:g}"
        + (f", gewählte Kandidaten im Mittel {info['fahrkosten_geschaetzt_mittel'][0]:.0f} mm / "
           f"{info['fahrkosten_geschaetzt_mittel'][1]:.0f}° (geschätzt)" if planner.motion_log else ""),
        "",
        "Gegen die Ausgangs-STL (Ober- + Unterkiefer):",
        f"  Genauigkeit Endmodell (TSDF-Netz -> Referenz, inkl. Randartefakte des Netzes): mittel {ev['genauigkeit_mittel_mm']:.3f} mm, "
        f"RMS {ev['genauigkeit_rms_mm']:.3f} mm, 95 % < {ev['genauigkeit_p95_mm']:.3f} mm",
        f"  Vollständigkeit, frei liegende Kieferoberfläche ({ev['anteil_freiliegend']:.0f} % der STL): "
        f"{ev['vollst_freiliegend_0.5mm']:.1f} % (< 0,5 mm), {ev['vollst_freiliegend_1.0mm']:.1f} % (< 1 mm)",
        f"  Vollständigkeit, ganze STL: {ev['vollst_gesamt_0.5mm']:.1f} % (< 0,5 mm), "
        f"{ev['vollst_gesamt_1.0mm']:.1f} % (< 1 mm)",
        f"  Getroffene Dreiecke der STL: {info['getroffene_dreiecke_%']:.1f} %",
    ]
    if "nach_einfall" in ev:
        lines += ["", "Fehler der Netzpunkte nach bestem Einfallswinkel (aus der Referenz-Normalen, 0° = senkrecht):"]
        for k, st in ev["nach_einfall"].items():
            if st:
                lines.append(f"  {(k + ' °' if k[0].isdigit() else 'von keinem Scan gesehen'):>22}: {st['n']:>7} Punkte, "
                             f"mittel {st['mittel']:.3f} mm, Median {st['median']:.3f}, RMS {st['rms']:.3f}, p95 {st['p95']:.3f}")
    lines += ["", f"Optionen: Winkelfilter {WINKELFILTER:g}°, Kantenfilter {KANTENFILTER:g} mm, Rekonstruktion {REKONSTRUKTION}"
                  + (f" (min. {MIN_BEOB} Beobachtungen"
                     + (f", Gewicht cos^{FUSION_GEWICHT:g}" if FUSION_GEWICHT else "")
                     + (f", Mindestgewicht {FUSION_MINGEW:g}" if FUSION_MINGEW else "")
                     + (", bilinear" if FUSION_BILINEAR else "") + ")" if REKONSTRUKTION == "eigen" else ""),
              f"          Endmodell: Voxel {END_VOXEL_MM:g} mm, Trunkierung {info['optionen']['endtrunc_mm']:g} mm; "
              f"ICP: {ICP_VERFAHREN}, Ziel {ICP_ZIEL}, Filter Winkel {ICP_FILTER_WINKEL:g}° / Kante {ICP_FILTER_KANTE:g} mm",
              f"          Planer: Randstück min. {MIN_RANDSTUECK} Punkte, Randradius {RAND_RADIUS:g} mm, "
              f"Notbremse {'aus' if not WACHSTUM_MIN else f'< {WACHSTUM_MIN * 100:g} % in {WACHSTUM_FENSTER} Scans'}, "
              f"Mindestüberlappung {planner.MIN_OVERLAP_MM2:g} mm² "
              f"({planner.MIN_OVERLAP_MM2 / (scanner.FIELD_MM[0] * scanner.FIELD_MM[1]) * 100:.0f} % des Messfelds)"]
    if BEWERTUNG:
        _bn = {"naazare": "Naazare 2022 (G_f, unbekanntes Volumen)",
               "isler": f"Isler 2016 (Variante {IS_VARIANTE}, Informationsgewinn)",
               "vasquez": f"Vasquez-Gomez 2013 (sur(v), HRT, Schwelle {VG_SCHWELLE:g})"}[BEWERTUNG]
        lines[1] = f"Planer: Baseline-Ablauf mit Bewertung nach {_bn}"
        lines += [f"Karte: Voxelkarte (bekannte Fläche wie Baseline); Gewinn aus: {MAP_LABEL}",
                  "Bewertung: Kandidaten, Überlappungsfilter, Fahrkosten, Stopp-Regeln, Verdichtung und Lücken wie Baseline; "
                  "nur der Gewinn je Kandidat kommt aus dem Literatur-Verfahren (je Runde auf 0..1 normiert)"]
    elif PLANNER != "volumen":
        lines += [f"Karte: {MAP_LABEL}" + {"voxel": " (bekannte Fläche = Voxel mit Messpunkt)",
                                          "belegung": " (Log-Odds, OctoMap-Prinzip; bekannte Fläche = belegte Zellen)",
                                          "tsdf": " (TSDF-Zustände, tsdf_belegung.py; bekannte Fläche = Oberflächenzellen)"}[KARTE]]
    if PLANNER == "unsicherheit":
        lines += [f"Unsicherheit: {planner.n_unc_cands} Zusatzkandidaten auf unsichere Stellen; "
                  f"Verdichtungsphase nimmt hier Voxel mit Unsicherheit > {planner.UNC_WEAK_U:g} (statt Einfallswinkel)"]
    if PLANNER == "randvorhersage":
        lines += [f"Randvorhersage: {planner.n_pred} Kandidaten mit Vorhersage, {planner.n_pred_fallback} ohne (zu wenig Nachbarn)"]
    if PLANNER == "lookahead":
        lines += [f"Lookahead: änderte die erste Wahl in {planner.n_la_changed} von {planner.n_la_rounds} Runden"]
    if VERDICHTUNG_WINKEL:
        lines += [f"Verdichtung (Einfall flacher als {VERDICHTUNG_WINKEL:g}°): {planner.n_densify} Zusatzscans "
                  f"({getattr(planner, 'densify_stop', '')}); reguläre Scans: {n_regular}"]
    if LUECKEN_MAX:
        lines += [f"Lückenphase (Löcher im Netz): {n_gap} Zusatzscans ({gap_why}); Lochrandpunkte im Zwischennetz: "
                  + (" -> ".join(str(v) for v in gap_hist) if gap_hist else "-")]
    if robot is not None:
        lines += ["", f"Roboter: UR5e, Basis {[round(float(v), 3) for v in robot.base_pos]} m; "
                      f"{info['kandidaten_wegen_fahrt_verworfen']} bessere Kandidaten wegen der Fahrt verworfen"]
        lines += ["  " + l for l in robot.format_summary(info["roboter"])]
    else:
        lines += ["", "Roboter: nicht geprüft (--ohne-roboter)"]
    if PLANNER == "volumen":
        v = info["volumenkarte"]
        lines += [f"Volumenkarte am Ende: {v['oberflaeche']:,} Oberfläche, {v['frei']:,} frei, "
                  f"{v['belegt']:,} belegt (inkl. Weichgewebe), {v['unbekannt']:,} unbekannt (Zellen à 1 mm³)"]
    if ev_glatt:
        lines += ["", f"Geglättete Kopie (Taubin, {NETZ_GLAETTEN:g} Durchgänge, rekonstruktion_geglaettet.stl, nur zur Ansicht): "
                      f"mittel {ev_glatt['genauigkeit_mittel_mm']:.3f} mm, RMS {ev_glatt['genauigkeit_rms_mm']:.3f} mm, "
                      f"Vollständigkeit frei liegend {ev_glatt['vollst_freiliegend_0.5mm']:.1f} % (< 0,5 mm)"]
    lines += ["", "rekonstruktion.stl: Endmodell in mm (Koordinaten wie die Kiefer-STLs)."]
    txt = "\n".join(lines)
    print("\n" + txt)
    with open(os.path.join(OUT, "bericht.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    with open(os.path.join(OUT, "bericht.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    if robot is not None:
        robot.disconnect()


if __name__ == "__main__":
    main()