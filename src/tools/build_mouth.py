"""
build_mouth.py — erzeugt das Weichgewebe-Modell (Mundraum) passend zu den festen Kiefer-STLs

Fest:      models/_UpperJaw.stl, models/_LowerJaw.stl (Geometrie wird nie verändert)
Erzeugt:   models/LowerJaw_offen.stl            Unterkiefer in Öffnungsstellung (nur starr bewegt)
           models/Mundraum_offen.stl            Weichgewebe, Mund geöffnet
           models/Mundraum_Okklusion.stl        Weichgewebe, Zähne in Okklusion
           models/Mundraum_<variante>_meta.json Mundöffnung, Gelenkmodell, Regionen-Parameter

Aufbau (alles glatte implizite Flächen, Marching Cubes, wasserdicht):
  • Außenform: weich verschmolzene Ellipsoide (Ober-/Untergesicht), Kinn bewegt sich mit dem Unterkiefer
  • Mundinnenraum: konvexe Hülle beider Zahnbögen + Spalt (Wangen/Lippen liegen in Ruhe dicht an den Zähnen)
  • Gaumen: Gewölbe, das an den palatinalen Rändern des Oberkiefer-Scans ansetzt
  • Zunge/Mundboden: setzt an den lingualen Rändern des Unterkiefer-Scans an, Zungenrücken knapp unter der
    unteren Kauebene; bewegt sich mit dem Unterkiefer
  • Lippen: Mundspalte (Breite ~ Mundwinkelabstand), Höhe passend zur Öffnung
  • Die Ränder der Kiefer-Scans (Übergang Zahnfleisch -> Schleimhaut) liegen im Gewebe eingebettet,
    Zähne und sichtbares Zahnfleisch bleiben frei.

Unterkiefer-Öffnung (vereinfachtes Kiefergelenk, Annahmen):
  • Rotation um eine Scharnierachse ~25 mm hinter dem Bogenende und ~30 mm über der Kauebene
  • ab 20 mm Schneidekantenabstand gleitet der Kondylus nach vorne-unten (40°, 0,5 mm je mm Öffnung)
  • Standard 40 mm Schneidekantenabstand (gesunde Erwachsene schaffen maximal ~50–56 mm im Mittel,
    40 mm sind über einen Scan haltbar – Annahme)

Aufruf:  cd intraoral_nbv/src && poetry run python tools/build_mouth.py [--opening=40] [--res=0.7] [--only=offen]
         Variante mit abgehaltenen Lippen/Wangen (wie mit Lippen-/Wangenhalter), eigener Ordner:
         poetry run python tools/build_mouth.py --only=offen --gap=20 --out=../models/mund_spalt20
         (Nutzung: run_auto_scan.py / open3d_nbv_vis.py mit --mund=mund_spalt20)
         (braucht scikit-image: poetry add scikit-image; Laufzeit ~2 min je Variante)
Danach werden die Kollisions-Caches (results/sdf_*.npz, reachable_triangles_*.pkl) automatisch neu berechnet.
"""

import os
import sys
import json
import time
_T0 = time.time()
def _log(msg):
    print(f"  [{time.time()-_T0:5.0f}s] {msg}", flush=True)
import numpy as np
import trimesh
import open3d as o3d
from scipy import ndimage
from skimage import measure

_HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.abspath(os.path.join(_HERE, "..", "..", "models"))


def _opt(name, default):
    for a in sys.argv[1:]:
        if a.startswith(f"--{name}="):
            return type(default)(a.split("=", 1)[1])
    return default


# ── Parameter (mm) ────────────────────────────────────────────────────────────
OPENING_MM   = _opt("opening", 40.0)   # Schneidekantenabstand im offenen Zustand
RES          = _opt("res", 0.7)        # Voxelgröße
OUT_DIR      = _opt("out", MODELS)     # Zielordner (Standard: models/)
GAP_MM       = _opt("gap", 2.0)     # Spalt Wange/Lippe <-> äußerste Zahnflächen (2 = in Ruhe; größer = abgehalten)
WALL_MM      = 13.0    # Mindestdicke Wange/Lippe
COLLAR_MM    = 1.0     # um die Scan-Ränder herum liegt Gewebe (Einbettung, wie im alten Modell knapp)
GAP_RAMP_MM  = max(5.0, GAP_MM / 2)   # zum Rand hin läuft der Spalt Wange<->Zahnfleisch auf 0 aus (Umschlagfalte)
EXPOSE_MM    = 1.0     # um Zähne/Zahnfleisch bleibt mind. so viel Luft (außer am Rand)
PALATE_DEPTH = 18.0    # Gaumengewölbe: Scheitel so hoch über der oberen Kauebene
TONGUE_BELOW = 6.0     # Zungenrücken (vorne) so weit unter der unteren Kauebene
# Mundspalte (Abstand der Mundwinkel). Abgehaltene Wangen ziehen auch die Mundwinkel auseinander (Annahme:
# je mm zusätzlichem Spalt 2 mm breiter, also 50 / 66 / 86 mm bei 2 / 10 / 20 mm Spalt)
MOUTH_WIDTH  = _opt("mouth-width", 50.0 + 2.0 * max(0.0, GAP_MM - 2.0))
# Lippenöffnung so viel höher als der Schneidekantenabstand. Abgehalten (Lippenhalter): Lippen werden nach oben/unten
# und zur Seite gezogen, nicht nach vorn geschoben -> Öffnung wächst mit dem Spalt, die Lippe rückt höchstens
# LIP_PUSH_MAX_MM vor, das Gesicht wird nur so weit dicker, dass die Wange mindestens CHEEK_MIN_MM stark bleibt.
LIP_EXTRA    = 10.0 + 2.0 * max(0.0, GAP_MM - 2.0)
LIP_PUSH_MAX_MM = 6.0
CHEEK_MIN_MM = 5.0
LIP_RADIUS   = 7.0     # Lippenwulst (halbe Lippendicke)
ARCH_CENTER  = np.array([0.0, 35.0])   # Polarzentrum der Zahnbögen (x, y)
HINGE        = np.array([88.0, 25.0])  # Scharnierachse (y, z), Annahme
GLIDE_START  = 20.0    # ab dieser Öffnung gleitet der Kondylus
GLIDE_PER_MM = 0.5
GLIDE_DEG    = 40.0


def smin(a, b, k):
    h = np.clip(k - np.abs(a - b), 0, None) / k
    return np.minimum(a, b) - h * h * k * 0.25


def smax(a, b, k):
    return -smin(-a, -b, k)


def rot_x(deg):
    t = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])


# ── Unterkiefer-Stellung ──────────────────────────────────────────────────────

def lower_pose(theta_deg, opening_mm):
    """4x4: geschlossener Unterkiefer -> geöffnet. Rotation um die Scharnierachse (x-parallel) + Gleiten."""
    R = rot_x(theta_deg)                        # positiv: Schneidezähne gehen nach unten
    h = np.array([0.0, HINGE[0], HINGE[1]])
    s = GLIDE_PER_MM * max(0.0, opening_mm - GLIDE_START)
    b = np.radians(GLIDE_DEG)
    glide = s * np.array([0.0, -np.cos(b), -np.sin(b)])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = h - R @ h + glide
    return T


def incisal_tips(U, L):
    u = U[(U[:, 1] < 4) & (np.abs(U[:, 0]) < 10)]
    l = L[(L[:, 1] < 4) & (np.abs(L[:, 0]) < 10)]
    return u[np.argmin(u[:, 2])], l[np.argmax(l[:, 2])]


def solve_opening(U, L, target):
    tu, tl = incisal_tips(U, L)
    lo, hi = 0.0, 45.0
    for _ in range(60):
        th = 0.5 * (lo + hi)
        T = lower_pose(th, target)
        z = (T[:3, :3] @ tl + T[:3, 3])[2]
        if tu[2] - z < target:
            lo = th
        else:
            hi = th
    return th, lower_pose(th, target)


# ── Ränder der Scans, Polar-Tabellen ──────────────────────────────────────────

def boundary_points(mesh, step=0.5):
    e = mesh.edges_sorted
    u, c = np.unique(e, axis=0, return_counts=True)
    b = u[c == 1]
    P0, P1 = mesh.vertices[b[:, 0]], mesh.vertices[b[:, 1]]
    out = [P0]
    L = np.linalg.norm(P1 - P0, axis=1)
    for k in range(1, int(np.ceil(L.max() / step)) + 1):
        t = k * step / np.maximum(L, 1e-9)
        m = t < 1
        out.append(P0[m] + (P1[m] - P0[m]) * t[m, None])
    return np.vstack(out)


def polar(xy):
    d = xy - ARCH_CENTER
    phi = np.degrees(np.arctan2(d[:, 0], -d[:, 1]))     # 0 = vorne, ±90 = seitlich
    return np.hypot(d[:, 0], d[:, 1]), phi


def lingual_table(V, B, nb=120):
    """r und z des lingualen (inneren) Scan-Randes je Winkel; Lücke hinten wird überbrückt."""
    rV, pV = polar(V[:, :2])
    rB, pB = polar(B[:, :2])
    edges = np.linspace(-180, 180, nb + 1)
    centers = 0.5 * (edges[1:] + edges[:-1])
    r_l = np.full(nb, np.nan)
    z_l = np.full(nb, np.nan)
    for i in range(nb):
        mv = (pV >= edges[i]) & (pV < edges[i + 1])
        mb = (pB >= edges[i]) & (pB < edges[i + 1])
        if mv.sum() < 50 or mb.sum() < 3:
            continue
        mid = 0.5 * (rV[mv].min() + rV[mv].max())
        inner = mb & (rB < mid)
        if inner.sum() < 2:
            continue
        r_l[i] = np.median(rB[inner])
        z_l[i] = np.median(B[inner, 2])
    ok = ~np.isnan(r_l)
    c3 = np.concatenate([centers[ok] - 360, centers[ok], centers[ok] + 360])
    r_l = np.interp(centers, c3, np.tile(r_l[ok], 3))
    z_l = np.interp(centers, c3, np.tile(z_l[ok], 3))
    return centers, r_l, z_l


def buccal_table(V, B, nb=120):
    """r und z des äußeren (bukkalen/labialen) Scan-Randes je Winkel = Lage der Umschlagfalte."""
    rV, pV = polar(V[:, :2])
    rB, pB = polar(B[:, :2])
    edges = np.linspace(-180, 180, nb + 1)
    centers = 0.5 * (edges[1:] + edges[:-1])
    r_b = np.full(nb, np.nan)
    z_b = np.full(nb, np.nan)
    for i in range(nb):
        mv = (pV >= edges[i]) & (pV < edges[i + 1])
        mb = (pB >= edges[i]) & (pB < edges[i + 1])
        if mv.sum() < 50 or mb.sum() < 3:
            continue
        mid = 0.5 * (rV[mv].min() + rV[mv].max())
        outer = mb & (rB > mid)
        if outer.sum() < 2:
            continue
        r_b[i] = np.median(rB[outer])
        z_b[i] = np.median(B[outer, 2])
    ok = ~np.isnan(r_b)
    c3 = np.concatenate([centers[ok] - 360, centers[ok], centers[ok] + 360])
    r_b = np.interp(centers, c3, np.tile(r_b[ok], 3))
    z_b = np.interp(centers, c3, np.tile(z_b[ok], 3))
    return centers, r_b, z_b


def table_eval(table, phi):
    c, r, z = table
    c3 = np.concatenate([c - 360, c, c + 360])
    return np.interp(phi, c3, np.tile(r, 3)), np.interp(phi, c3, np.tile(z, 3))


# ── Hauptteil ─────────────────────────────────────────────────────────────────

def build(variant, Umesh, Lmesh_closed, T_low, opening_mm):
    print(f"\n=== {variant} (Spalt {GAP_MM:g} mm, Mundspalte {MOUTH_WIDTH:g} mm) ===")
    Lmesh = Lmesh_closed.copy()
    Lmesh.apply_transform(T_low)
    U, L = np.asarray(Umesh.vertices), np.asarray(Lmesh.vertices)
    Lc = np.asarray(Lmesh_closed.vertices)
    Tinv = np.linalg.inv(T_low)

    BU = boundary_points(Umesh)
    BLc = boundary_points(Lmesh_closed)
    BL = BLc @ T_low[:3, :3].T + T_low[:3, 3]
    tabU = lingual_table(U, BU)
    tabL = lingual_table(Lc, BLc)
    tabUb = buccal_table(U, BU)                   # Umschlagfalte oben (äußerer Scan-Rand)
    tabLb = buccal_table(Lc, BLc)                 # Umschlagfalte unten (im geschlossenen Unterkiefer-System)
    z_occU = np.percentile(U[(U[:, 1] > 15)][:, 2], 1)          # untere Zahnspitzen oben ≈ Kauebene
    z_occL = np.percentile(Lc[(Lc[:, 1] > 15)][:, 2], 99)       # obere Zahnspitzen unten (geschlossen)
    vault = max(3.0, (z_occU + PALATE_DEPTH) - np.median(tabU[2]))
    rise = max(3.0, (z_occL - TONGUE_BELOW) - np.median(tabL[2]))
    tu, tl0 = incisal_tips(U, Lc)
    tl = T_low[:3, :3] @ tl0 + T_low[:3, 3]
    print(f"  Schneidekantenabstand {tu[2]-tl[2]:.1f} mm, Gaumen +{vault:.1f} mm über Rand, Zunge +{rise:.1f} mm")

    # Raster
    allP = np.vstack([U, L])
    extra = max(0.0, GAP_MM - 2.0)
    lo = allP.min(0) - np.array([42 + extra, 45 + extra, 50])
    hi = allP.max(0) + np.array([42 + extra, 55, 50])
    shape = np.ceil((hi - lo) / RES).astype(int) + 1
    print(f"  Raster {shape.tolist()} ({np.prod(shape)/1e6:.1f} Mio. Voxel)")
    gx, gy, gz = [lo[i] + RES * np.arange(shape[i]) for i in range(3)]

    def rasterize(P):
        m = np.zeros(shape, bool)
        idx = np.round((P - lo) / RES).astype(int)
        ok = np.all((idx >= 0) & (idx < shape), axis=1)
        m[tuple(idx[ok].T)] = True
        return m

    def edt_to(mask):
        return ndimage.distance_transform_edt(~mask, sampling=RES).astype(np.float32)

    # Abstand zu Zahnflächen und Scan-Rändern
    SU, _ = trimesh.sample.sample_surface(Umesh, 2_500_000)
    SL, _ = trimesh.sample.sample_surface(Lmesh, 2_500_000)
    dJ = edt_to(rasterize(np.vstack([SU, SL])))
    dB = edt_to(rasterize(np.vstack([BU, BL])))

    # Konvexe Hülle beider Bögen (signed distance, exakt)
    hull = trimesh.convex.convex_hull(allP)
    sc = o3d.t.geometry.RaycastingScene()
    hm = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(hull.vertices, np.float64)),
                                   o3d.utility.Vector3iVector(np.asarray(hull.faces, np.int32)))
    sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(hm))
    X, Y, Z = np.meshgrid(gx, gy, gz, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1).astype(np.float32)
    del X, Y, Z
    sdH = np.empty(len(P), np.float32)
    for i in range(0, len(P), 2_000_000):
        sdH[i:i + 2_000_000] = sc.compute_signed_distance(o3d.core.Tensor(P[i:i + 2_000_000])).numpy()
    sdH = sdH.reshape(shape)

    # Gaumen (fest, oberer Bogen)
    r, phi = polar(P[:, :2].astype(np.float64))
    rl, zl = table_eval(tabU, phi)
    s = np.clip(r / rl, 0, 1.5)
    z_pal = zl + vault * np.clip(1 - s ** 2, 0, None) ** 0.6
    sd_pal = np.maximum(z_pal - P[:, 2], (r - rl)).reshape(shape)        # <0: Gaumengewebe

    # Zunge (im Unterkiefer-System)
    Pc = P.astype(np.float64) @ Tinv[:3, :3].T + Tinv[:3, 3]
    r2, phi2 = polar(Pc[:, :2])
    rl2, zl2 = table_eval(tabL, phi2)
    s2 = np.clip(r2 / rl2, 0, 1.5)
    z_tg = zl2 + rise * np.clip(1 - s2 ** 2, 0, None) ** 0.5
    sd_tg = np.maximum(Pc[:, 2] - z_tg, (r2 - rl2)).reshape(shape)       # <0: Zunge/Mundboden

    # Umschlagfalte: außerhalb des Zahnbogens endet der Mundvorhof in Höhe des äußeren Scan-Randes, auch wenn
    # Lippe und Wange weit abgehalten werden (sonst würde der Spalt über den Rand hinaus nach oben/unten wachsen
    # und die Ränder der Kiefer-Scans frei in der Luft hängen). >0 = muss Gewebe sein.
    # Gilt für alles außerhalb des Gaumens bzw. der Zunge (über dem Kieferkamm liegt Knochen, keine Luft).
    _, zbU = table_eval(tabUb, phi)
    _, zbL = table_eval(tabLb, phi2)
    fold = np.maximum(np.where(r > rl - 1.0, P[:, 2] - (np.maximum(zbU, zl) + 0.5), -1e3),
                      np.where(r2 > rl2 - 1.0, (np.minimum(zbL, zl2) - 0.5) - Pc[:, 2], -1e3)).astype(np.float32).reshape(shape)

    # Außenform: Ober- und Untergesicht (Kinn bewegt sich mit)
    def ell(Q, c, rad):
        q = (Q - c) / rad
        return ((np.linalg.norm(q, axis=1) - 1.0) * rad.min()).reshape(shape)
    cU = np.array([0.0, 48.0, z_occU + 12.0])
    cL = np.array([0.0, 45.0, z_occL - 22.0])
    e_up = ell(P.astype(np.float64), cU, np.array([62.0, 62.0, 42.0]))
    e_lo = ell(Pc, cL, np.array([55.0, 58.0, 38.0]))
    sd_outer = smin(smin(e_up, e_lo, 28.0), sdH - max(2.0 + WALL_MM, GAP_MM + CHEEK_MIN_MM), 12.0)

    # Mundspalte durch die Lippen
    zc = 0.5 * (tu[2] + tl[2])
    a, b = MOUTH_WIDTH / 2, max(6.0, 0.5 * (tu[2] - tl[2]) + LIP_EXTRA / 2)
    ex, ez = P[:, 0] / a, (P[:, 2] - zc) / b
    sd_ell = ((np.sqrt(ex ** 2 + ez ** 2) - 1) * min(a, b)).reshape(shape)
    # Ebene der Schneidezähne: oben bei tu, unten bei tl (Unterkiefer ist nach hinten gedreht)
    w = np.clip((P[:, 2] - tl[2]) / max(tu[2] - tl[2], 1.0), 0.0, 1.0)
    y_inc = (w * tu[1] + (1 - w) * tl[1])
    sd_ap = np.maximum(sd_ell, (P[:, 1] - (y_inc + 2.0)).reshape(shape))   # Spalt bis an die Zähne
    # Lippenwulst entlang des Mundspalt-Randes, folgt der Schneidezahn-Ebene
    y_lip = y_inc - min(GAP_MM, LIP_PUSH_MAX_MM) - LIP_RADIUS
    A2, B2 = a + 0.2 * LIP_RADIUS, b + 0.2 * LIP_RADIUS
    d_rim = ((np.sqrt((P[:, 0] / A2) ** 2 + ((P[:, 2] - zc) / B2) ** 2) - 1) * min(A2, B2))
    sd_lip = (np.sqrt(d_rim ** 2 + (P[:, 1] - y_lip) ** 2) - LIP_RADIUS).reshape(shape)
    sd_outer = smin(sd_outer, sd_lip, 10.0)
    del P, Pc, r, phi, r2, phi2

    # Luft im Mund
    gap = GAP_MM * np.clip((dB - COLLAR_MM) / GAP_RAMP_MM, 0.0, 1.0)
    air = sdH - gap                                    # Wangen/Lippen: Spalt, der zur Umschlagfalte ausläuft
    air = smax(air, -(dB - COLLAR_MM), 1.0)            # Scan-Ränder einbetten
    air = smax(air, -sd_pal, 3.0)                      # Gaumen
    air = smax(air, -sd_tg, 3.0)                       # Zunge
    if GAP_MM > 2.0:                                   # nur bei abgehaltenen Lippen/Wangen (Standardmodell unverändert)
        air = smax(air, fold, 2.0)                     # Umschlagfalte
    expose = np.where(dB > COLLAR_MM + 0.5, dJ - EXPOSE_MM, 1e3).astype(np.float32)
    air = np.minimum(air, expose)                       # Zähne frei
    air = smin(air, sd_ap, 6.0)                         # Mundspalte
    tissue = np.maximum(sd_outer, -air)
    tissue[0, :, :] = tissue[-1, :, :] = tissue[:, 0, :] = tissue[:, -1, :] = 1.0
    tissue[:, :, 0] = tissue[:, :, -1] = 1.0

    # Aufräumen: nur der größte Gewebekörper, eingeschlossene Luftblasen füllen (sonst falsches Vorzeichen)
    tmask = tissue < 0
    lab, n = ndimage.label(tmask)
    if n > 1:
        sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
        keep = lab == (1 + int(np.argmax(sizes)))
    else:
        keep = tmask
    keep = ndimage.binary_fill_holes(keep)
    tissue = np.where(keep == tmask, tissue, np.where(keep, -0.5 * RES, 0.5 * RES)).astype(np.float32)
    # leicht weichzeichnen: entfernt hauchdünne Stege/Spalte (< 1 Voxel), die sonst nicht-mannigfaltige
    # Stellen im Netz erzeugen
    tissue = ndimage.gaussian_filter(tissue, sigma=1.2)
    tissue[0, :, :] = tissue[-1, :, :] = tissue[:, 0, :] = tissue[:, -1, :] = 1.0
    tissue[:, :, 0] = tissue[:, :, -1] = 1.0
    print(f"  Aufräumen: {n} Gewebeteile -> 1, {int((keep & ~tmask).sum())} Luftvoxel gefüllt")

    _log("Feld fertig, Marching Cubes …")
    verts, faces, _, _ = measure.marching_cubes(tissue, level=0.0, spacing=(RES, RES, RES),
                                                allow_degenerate=False)
    verts += lo
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts), o3d.utility.Vector3iVector(faces[:, ::-1]))
    m.remove_duplicated_vertices()
    _log("Netz erzeugt")
    # (keine Netz-Glättung: sie lässt einzelne Vertices zusammenfallen -> nicht mannigfaltig nach STL-Export;
    #  geglättet wird schon das Feld)
    tm = trimesh.Trimesh(np.asarray(m.vertices), np.asarray(m.triangles), process=False)
    parts = tm.split(only_watertight=False)
    _log(f"{len(parts)} Teile")
    tm = max(parts, key=lambda p: len(p.faces))          # Hauptkörper (falls Splitter)
    if tm.volume < 0:
        tm.invert()
    tm.merge_vertices()
    e = tm.edges_sorted
    _, cnt = np.unique(e, axis=0, return_counts=True)
    print(f"  Topologie: Kanten mit !=2 Dreiecken: {(cnt != 2).sum()}")
    print(f"  Gewebe: {len(tm.faces)} Dreiecke, wasserdicht {tm.is_watertight}, Volumen {tm.volume/1e3:.0f} cm³")

    meta = dict(variant=variant, opening_mm=float(tu[2] - tl[2]), gap_mm=float(GAP_MM), mouth_width_mm=float(MOUTH_WIDTH),
                mouth_center_mm=[0.0, float(min(tu[1], tl[1]) - min(GAP_MM, LIP_PUSH_MAX_MM) - LIP_RADIUS), float(zc)],
                lower_pose=T_low.tolist(), hinge_yz=HINGE.tolist(),
                arch_center_xy=ARCH_CENTER.tolist(), z_occ_upper=float(z_occU), z_occ_lower_closed=float(z_occL),
                palate_table=[tabU[0].tolist(), tabU[1].tolist(), tabU[2].tolist()],
                tongue_table=[tabL[0].tolist(), tabL[1].tolist(), tabL[2].tolist()])
    return tm, Lmesh, meta


def main():
    Um = trimesh.load(os.path.join(MODELS, "_UpperJaw.stl"))
    Lm = trimesh.load(os.path.join(MODELS, "_LowerJaw.stl"))
    th, T_open = solve_opening(np.asarray(Um.vertices), np.asarray(Lm.vertices), OPENING_MM)
    print(f"Öffnung {OPENING_MM:.0f} mm: Rotation {th:.1f}° + Gleiten {GLIDE_PER_MM*max(0, OPENING_MM-GLIDE_START):.1f} mm")
    only = _opt("only", "")
    for variant, T, fn_t, fn_l in (("offen", T_open, "Mundraum_offen.stl", "LowerJaw_offen.stl"),
                                   ("okklusion", np.eye(4), "Mundraum_Okklusion.stl", None)):
        if only and variant != only:
            continue
        tm, Lmesh, meta = build(variant, Um, Lm, T, OPENING_MM if variant == "offen" else 0.0)
        os.makedirs(OUT_DIR, exist_ok=True)
        tm.export(os.path.join(OUT_DIR, fn_t))
        if fn_l:
            Lmesh.export(os.path.join(OUT_DIR, fn_l))
        with open(os.path.join(OUT_DIR, f"Mundraum_{variant}_meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        print(f"  gespeichert: {fn_t}" + (f", {fn_l}" if fn_l else ""))


if __name__ == "__main__":
    main()
