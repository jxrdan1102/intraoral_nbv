"""
oral_cavity.py — Mundraum-Kontext für Intraoral-NBV (mesh-basiert)

Ersetzt das alte Box-Modell durch ein echtes Weichgewebe-Mesh
(Lippen, Wangen/Vestibulum, harter + weicher Gaumen, Zunge, Mundboden,
Rachenwand), das passgenau an _UpperJaw.stl / _LowerJaw.stl anschließt.

Dateien (im Ordner models/, Koordinaten = CEREC-Originalkoordinaten in mm):
  offen:      Mundraum_offen.stl      + LowerJaw_offen.stl   (Mund 35 mm geöffnet)
  okklusion:  Mundraum_Okklusion.stl  + _LowerJaw.stl        (Original-Bisslage)
Der Oberkiefer (_UpperJaw.stl) ist in beiden Varianten unverändert.

Wichtigste Funktionen:
  is_reachable(cam, tgt) / find_reachable_view(cam, tgt)  -> Darf der Scanner hier hin? (Kollision + Sicht)
  scanner_pose(cam, tgt)            -> kollisionsfreie Orientierung des Omnicam-Handstücks
  retract_point(cam, tgt)           -> Rückzugspunkt vor dem Mund (für die Fahrt)
  pose_penetration(cam, R)          -> Eindringtiefe ins Gewebe (Diagnose)
  inside_mouth(points)              -> liegt ein Punkt im Mundinnenraum?
  scanner_meshes_local()            -> Handstück-Geometrie für Anzeige
  get_o3d_meshes() / get_occluder_meshes_t()  -> Gewebe für Anzeige / Raycasting

Koordinatensystem: wie die Jaw-STLs, Positionen im restlichen Code in Metern.
  x: links(-)/rechts(+), y: vorne(klein)..hinten(groß), z: unten(-)/oben(+)
"""

import os
import numpy as np
import open3d as o3d

# ── Konfiguration ─────────────────────────────────────────────────────────────
CONFIG = "offen"            # "offen" oder "okklusion"

# Weichgewebe ist elastisch: der Scannerkopf darf Wange/Lippe/Zunge so weit
# eindrücken (mm). 0 = Gewebe ist starr. (Annahme; in der Praxis werden Wangen mit Spiegel/Halter
# deutlich weiter abgehalten – eine belastbare Zahl dafür habe ich nicht gefunden.)
TISSUE_TOLERANCE_MM = 3.0
# Harter Gaumen: dünne Schleimhaut direkt auf Knochen – praktisch nicht eindrückbar.
# Wird nur genutzt, wenn models/Mundraum_<CONFIG>_meta.json existiert (vom Generator build_mouth.py).
PALATE_TOLERANCE_MM = 0.5

# Sollen Gewebe (+ Unterkiefer, falls nicht mitgescannt) die Scanstrahlen verdecken?
OCCLUDE_SCANS = True

# Ober- UND Unterkiefer scannen (Scene hängt den Unterkiefer an scene.mesh an).
# False = nur Oberkiefer wird gescannt, Unterkiefer ist nur Hindernis.
SCAN_BOTH_JAWS = True

# Kollisionsprüfung des Scanners: Die Oberfläche des Omnicam-Handstücks (OMNI_*) wird abgetastet
# und gegen Gewebe und Zähne geprüft.
JAW_CLEARANCE_MM     = 1.0     # Mindestabstand Handstück <-> Zähne
SCANNER_MESH_SAMPLES = 2000    # Oberflächenpunkte fürs Kollisions-Sampling (mm-genau genug, schnell)
SCANNER_MESH_COARSE  = 120     # davon zuerst geprüft (schneller Vorab-Reject)

# CEREC Omnicam (Handstück), nachgemessen an Fotos mit Maßband (ohne Kabel):
#   gesamt ca. 218 mm = Metallhülse ca. 102 mm + schwarzer Übergang ca. 40 mm + weißer Körper ca. 76 mm
#   Spitze 16 x 16 mm (Kappe ca. 25 mm lang), Hülse am Körperende ca. 18-19 mm, Körper ca. 32 x 44 mm
#   (die Seite mit dem Schriftzug ist 32 mm breit).
# Geschätzt: Lage des Fensters in der Spitze (OMNI_TIP_OVERHANG_MM) und welche Körperseite zum Fenster zeigt
# (hier: Schriftzug oben, d. h. 32 mm quer, 44 mm in Blickrichtung).
OMNI_TOTAL_LEN_MM    = 218.0
OMNI_SLEEVE_LEN_MM   = 102.0          # Metallhülse inkl. Spitze
OMNI_TRANSITION_MM   = 40.0           # schwarzer Übergang Hülse -> Körper
OMNI_TIP_MM          = (16.0, 16.0)   # Höhe (Blickrichtung) x Breite
OMNI_TIP_CAP_MM      = 25.0           # so lang bleibt die Spitze 16 x 16 mm
OMNI_SLEEVE_END_MM   = (18.5, 18.5)   # Hülse am Übergang
OMNI_BODY_MM         = (44.0, 32.0)   # Höhe (Blickrichtung) x Breite
OMNI_TIP_OVERHANG_MM = 9.0            # Spitze ragt so weit über die Fenstermitte hinaus (geschätzt)
# Winkel zwischen Blickrichtung und Schaftachse (Richtung Spitze). 90 = Blick senkrecht zum Schaft.
# Aus Fotos des Handstücks: die Hülsenspitze ist etwa 33° zur Schaftachse abgeschrägt, der Spiegel dahinter
# lenkt den Strahl dann um etwa 2 x 33° = 66° ab -> der echte Omnicam blickt schräg nach vorn (~55-70°).
OMNI_VIEW_ANGLE_DEG  = 60.0

# Weichgewebe: der dünne Kopf (Spitze) darf es eindrücken (Lippe/Wange geben nach),
# der dickere Körper/Griff dahinter soll Abstand halten.
HEAD_LEN_MM          = 55.0    # Länge ab Fenstermitte (Richtung Griff), die als "Kopf" gilt (Omnicam: 16x16-Teil)
BODY_CLEARANCE_MM    = 2.0     # Mindestabstand Gewebe <-> Griff/Körper (0 = Berührung erlaubt)

# Zugangspfad: der Scanner muss sich geradlinig entlang seiner Achse aus dem Mund ziehen lassen
# (genau diese Bewegung fährt die Vis beim Umsetzen) – geprüft mit dem echten Mesh.
ACCESS_PATH_CHECK    = True

# Kippwinkel: Zahnärzte setzen den Scanner nicht exakt entlang der Flächennormalen an, sondern
# kippen ihn bis ~30° ab. Ist die Normalen-Pose nicht erreichbar, werden um das Ziel gekippte
# Varianten (gleiche Entfernung) probiert, zuerst in Richtung Mundöffnung.
# 0 = aus (altes Verhalten).
MAX_TILT_DEG         = 30.0

# Schnelle Kollisionsprüfung über vorberechnete Distanzfelder (Gewebe signed, Kiefer unsigned).
# Open3D-Einzelaufrufe kosten je ~7-40 ms Overhead; das Feld macht Abfragen ~100x schneller.
# Posen, die das Feld passieren, werden zusätzlich exakt gegen das Mesh geprüft.
USE_SDF_GRID         = True
SDF_RES_MM           = 1.5
JAW_SDF_RES_MM       = 1.0
TILT_TRIES           = ((15.0, 0.0), (30.0, 0.0), (30.0, 60.0), (30.0, -60.0))   # (Kippwinkel°, Azimut° rel. zur Mundöffnung)
ACCESS_PATH_LEN_MM   = 220.0
ACCESS_PATH_STEP_MM  = 5.0

_SRC_DIR     = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.abspath(os.path.join(_SRC_DIR, ".."))
MODELS_DIR   = os.path.join(_PROJECT_DIR, "models")
MOUTH_DIR    = MODELS_DIR     # Ordner mit Mundraum + geöffnetem Unterkiefer (Standard: models/), siehe set_mouth()
MOUTH_NAME   = ""

_UPPER_FILE = "_UpperJaw.stl"

_FILES = {
    "offen":     {"tissue": "Mundraum_offen.stl",     "lower": "LowerJaw_offen.stl"},
    "okklusion": {"tissue": "Mundraum_Okklusion.stl", "lower": "_LowerJaw.stl"},
}

# Mundöffnung (mm, aus dem Mesh bestimmt; Mittelpunkt zwischen den Lippen)
_MOUTH_CENTER_MM = {"offen": np.array([0.0, -14.0, -18.0]),
                    "okklusion": np.array([0.0, -14.0, 1.5])}

_cache = {}


def _view_angle_deg():
    """Winkel Blickrichtung <-> Schaft (Grad)."""
    return float(OMNI_VIEW_ANGLE_DEG)


def _meta():
    """Metadaten des Mundraum-Modells (vom Generator tools/build_mouth.py), sonst None."""
    key = ("meta", CONFIG)
    if key not in _cache:
        import json
        p = os.path.join(MOUTH_DIR, f"Mundraum_{CONFIG}_meta.json")
        _cache[key] = json.load(open(p)) if os.path.exists(p) else None
    return _cache[key]


def model_signature():
    """Kurzer Hash über Variante + Dateistand der Modelle (für Caches)."""
    import hashlib
    files = [_path("tissue"), _path("lower"), os.path.join(MODELS_DIR, _UPPER_FILE)]
    txt = CONFIG + ("" if abs(_view_angle_deg() - 90.0) < 1e-9 else f"|va{_view_angle_deg():g}") + "|" + "|".join(f"{os.path.getsize(f)}:{int(os.path.getmtime(f))}" for f in files if os.path.exists(f))
    return hashlib.md5(txt.encode()).hexdigest()[:8]


def _path(kind):
    return os.path.join(MOUTH_DIR, _FILES[CONFIG][kind])


def set_mouth(name):
    """Anderes Mundmodell benutzen, z. B. "mund_spalt20" = models/mund_spalt20/ (erzeugt mit
    tools/build_mouth.py --gap=20 --out=...). Leer = Standardmodell in models/. Vor allem anderen aufrufen."""
    global MOUTH_DIR, MOUTH_NAME
    MOUTH_NAME = name or ""
    MOUTH_DIR = os.path.join(MODELS_DIR, name) if name else MODELS_DIR
    if not os.path.isdir(MOUTH_DIR):
        raise FileNotFoundError(f"Mundmodell-Ordner {MOUTH_DIR} fehlt (erst tools/build_mouth.py --out=... laufen lassen)")
    _cache.clear()
    _pose_cache.clear()


def _load_legacy(kind, scale=0.001):
    """STL laden (mm) und auf Meter skalieren (Ursprung bleibt wie bei Scene)."""
    key = ("legacy", CONFIG, kind, scale)
    if key not in _cache:
        p = _path(kind)
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"{p} fehlt – Mundraum-STLs in den models/-Ordner kopieren.")
        m = o3d.io.read_triangle_mesh(p)
        m.scale(scale, center=[0, 0, 0])
        m.compute_vertex_normals()
        _cache[key] = m
    return _cache[key]


def _collision_scenes():
    """Distanz-Szenen (Meter): Gewebe (signed) und beide Kiefer (unsigned)."""
    key = ("col", CONFIG)
    if key not in _cache:
        tis = o3d.t.geometry.RaycastingScene()
        tis.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(_load_legacy("tissue")))
        jaws = o3d.t.geometry.RaycastingScene()
        up = o3d.io.read_triangle_mesh(os.path.join(MODELS_DIR, _UPPER_FILE))
        up.scale(0.001, center=[0, 0, 0])
        jaws.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(up))
        jaws.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(_load_legacy("lower")))
        _cache[key] = (tis, jaws)
    return _cache[key]


def _load_upper():
    if "upper" not in _cache:
        up = o3d.io.read_triangle_mesh(os.path.join(MODELS_DIR, _UPPER_FILE))
        up.scale(0.001, center=[0, 0, 0])
        _cache["upper"] = up
    return _cache["upper"]


def _build_grid(scene, lo, hi, h, signed):
    xs = [np.arange(lo[i], hi[i] + h, h) for i in range(3)]
    X, Y, Z = np.meshgrid(*xs, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1).astype(np.float32)
    out = np.empty(len(P), np.float32)
    for i in range(0, len(P), 200000):
        q = o3d.core.Tensor(np.ascontiguousarray(P[i:i + 200000]))
        out[i:i + 200000] = (scene.compute_signed_distance(q) if signed
                             else scene.compute_distance(q)).numpy()
    return dict(o=np.asarray(lo, float), h=float(h), v=out.reshape(X.shape))


def _sdf_grids():
    """(Gewebe-SDF signed, Kiefer-Distanz unsigned) als Raster in Metern; einmal berechnet
    und in results/sdf_<CONFIG>.npz zwischengespeichert."""
    key = ("sdf", CONFIG, SDF_RES_MM, JAW_SDF_RES_MM)
    if key in _cache:
        return _cache[key]
    files = [_path("tissue"), _path("lower"), os.path.join(MODELS_DIR, _UPPER_FILE)]
    sig = np.array([os.path.getsize(f) for f in files] + [int(os.path.getmtime(f)) for f in files]
                   + [int(SDF_RES_MM * 1000), int(JAW_SDF_RES_MM * 1000)])
    cpath = os.path.join(_SRC_DIR, "results", f"sdf_{CONFIG}{'_' + MOUTH_NAME if MOUTH_NAME else ''}.npz")
    try:
        z = np.load(cpath)
        if np.array_equal(z["sig"], sig):
            _cache[key] = (dict(o=z["t_o"], h=float(z["t_h"]), v=z["t_v"]),
                           dict(o=z["j_o"], h=float(z["j_h"]), v=z["j_v"]))
            return _cache[key]
    except Exception:
        pass
    print("Berechne Distanzfelder für die Kollisionsprüfung (einmalig, wird gecacht)…")
    tis, jaws = _collision_scenes()
    tm = _load_legacy("tissue")
    pad = 0.010
    tg = _build_grid(tis, tm.get_min_bound() - pad, tm.get_max_bound() + pad, SDF_RES_MM * 1e-3, True)
    jb = [m.get_min_bound() for m in (_load_upper(), _load_legacy("lower"))]
    jB = [m.get_max_bound() for m in (_load_upper(), _load_legacy("lower"))]
    jg = _build_grid(jaws, np.minimum(*jb) - 0.012, np.maximum(*jB) + 0.012, JAW_SDF_RES_MM * 1e-3, False)
    _cache[key] = (tg, jg)
    try:
        os.makedirs(os.path.dirname(cpath), exist_ok=True)
        np.savez(cpath, sig=sig, t_o=tg["o"], t_h=tg["h"], t_v=tg["v"],
                 j_o=jg["o"], j_h=jg["h"], j_v=jg["v"])
    except Exception:
        pass
    return _cache[key]


def _interp(g, pts):
    """Trilineare Interpolation eines Rasters an Punkten (N,3) in Metern; außerhalb: Randwert."""
    v = g["v"]
    f = (np.asarray(pts, float) - g["o"]) / g["h"]
    mx = np.array(v.shape) - 2
    i0 = np.clip(np.floor(f).astype(np.int64), 0, mx)
    t = np.clip(f - i0, 0.0, 1.0)
    i, j, k = i0[:, 0], i0[:, 1], i0[:, 2]
    tx, ty, tz = t[:, 0], t[:, 1], t[:, 2]
    c00 = v[i, j, k] * (1 - tx) + v[i + 1, j, k] * tx
    c10 = v[i, j + 1, k] * (1 - tx) + v[i + 1, j + 1, k] * tx
    c01 = v[i, j, k + 1] * (1 - tx) + v[i + 1, j, k + 1] * tx
    c11 = v[i, j + 1, k + 1] * (1 - tx) + v[i + 1, j + 1, k + 1] * tx
    return (c00 * (1 - ty) + c10 * ty) * (1 - tz) + (c01 * (1 - ty) + c11 * ty) * tz


def _tissue_sd(W, exact=False):
    """Signed Distance zum Gewebe (m); <0 = im Gewebe."""
    if USE_SDF_GRID and not exact:
        return _interp(_sdf_grids()[0], W)
    tis, _ = _collision_scenes()
    return tis.compute_signed_distance(
        o3d.core.Tensor(np.ascontiguousarray(np.asarray(W).astype(np.float32)))).numpy()


def _jaw_dist(W, exact=False):
    """Abstand zu Ober-/Unterkiefer (m)."""
    if USE_SDF_GRID and not exact:
        return _interp(_sdf_grids()[1], W)
    _, jaws = _collision_scenes()
    return jaws.compute_distance(
        o3d.core.Tensor(np.ascontiguousarray(np.asarray(W).astype(np.float32)))).numpy()


_scanner_samples_cache = {}


def _loft(stations, n=40):
    """Geschlossenes Rohr aus Superellipsen-Querschnitten (x, y_mitte, halbe Höhe, halbe Breite, Exponent)."""
    import trimesh
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s_ = np.cos(th), np.sin(th)
    rings = []
    for x, yc, a, b, p in stations:
        e = 2.0 / p
        y = yc + a * np.sign(c) * np.abs(c) ** e
        z = b * np.sign(s_) * np.abs(s_) ** e
        rings.append(np.column_stack([np.full(n, x), y, z]))
    V = np.vstack(rings + [np.array([[stations[0][0], stations[0][1], 0.0]]),
                           np.array([[stations[-1][0], stations[-1][1], 0.0]])])
    F = []
    for i in range(len(rings) - 1):
        for j in range(n):
            a0, a1 = i * n + j, i * n + (j + 1) % n
            b0, b1 = a0 + n, a1 + n
            F += [[a0, b0, b1], [a0, b1, a1]]
    c0, c1 = len(V) - 2, len(V) - 1
    last = (len(rings) - 1) * n
    for j in range(n):
        F.append([c0, (j + 1) % n, j])
        F.append([c1, last + j, last + (j + 1) % n])
    return trimesh.Trimesh(V * 1e-3, np.array(F), process=False)


def _omnicam_parts():
    """Vereinfachtes Omnicam-Handstück im Scanner-Frame (Meter): [(trimesh, rgb)] für Hülse, Übergang, Körper.
    Fensterunterseite (y = 0) bleibt an Spitze und Hülse flach, Übergang und Körper koaxial zum Hülsenende."""
    ov = OMNI_TIP_OVERHANG_MM
    th, tw = OMNI_TIP_MM[0] / 2, OMNI_TIP_MM[1] / 2
    sh, sw = OMNI_SLEEVE_END_MM[0] / 2, OMNI_SLEEVE_END_MM[1] / 2
    bh, bw = OMNI_BODY_MM[0] / 2, OMNI_BODY_MM[1] / 2
    x_sl = ov - OMNI_SLEEVE_LEN_MM              # Ende der Hülse
    x_bd = x_sl - OMNI_TRANSITION_MM            # Beginn des weißen Körpers
    x_end = ov - OMNI_TOTAL_LEN_MM              # Ende des Körpers (= Flansch)
    sleeve = _loft([(ov,                   -th, th * 0.55, tw * 0.6, 4),
                    (ov - 2.0,             -th, th * 0.95, tw * 0.97, 4),
                    (ov - 4.0,             -th, th, tw, 4),
                    (ov - OMNI_TIP_CAP_MM, -th, th, tw, 4),
                    (x_sl,                 -sh, sh, sw, 3)])
    transition = _loft([(x_sl,        -sh, sh, sw, 3),
                        (x_sl - 12.0, -sh, sh * 1.08, sw * 1.08, 3),
                        (x_bd,        -sh, bh * 0.92, bw * 0.92, 2.5)])
    body = _loft([(x_bd,         -sh, bh * 0.92, bw * 0.92, 2.5),
                  (x_bd - 8.0,   -sh, bh, bw, 2.5),
                  (x_end + 12.0, -sh, bh, bw, 2.5),
                  (x_end,        -sh, bh * 0.75, bw * 0.75, 2.5)])
    return [(sleeve, np.array([0.62, 0.63, 0.66])), (transition, np.array([0.12, 0.12, 0.13])),
            (body, np.array([0.90, 0.91, 0.93]))]


def scanner_meshes_local():
    """Handstück im Scanner-Frame (Meter) als [(vertices (N,3), faces (M,3), rgb)] –
    dieselbe Geometrie für Kollisionsprüfung und Anzeige. Ursprung = Fenstermitte (= cam)."""
    if "parts_local" not in _scanner_samples_cache:
        _scanner_samples_cache["parts_local"] = [
            (np.asarray(m.vertices, float), np.asarray(m.faces, np.int32), c) for m, c in _omnicam_parts()]
    return _scanner_samples_cache["parts_local"]


def scanner_flange_offset_m():
    """Abstand Fenstermitte (cam) -> Flansch (Griffende) entlang des Schafts in Metern."""
    return (OMNI_TOTAL_LEN_MM - OMNI_TIP_OVERHANG_MM) * 1e-3


def scanner_world(local, cam, R):
    """Scanner-Frame -> Welt. R wie scanner_pose: R[:,2] = Schaft (Flansch->Spitze),
    R[:,0] = Blickrichtung, R[:,1] = quer."""
    loc = np.asarray(local, float)
    return (np.asarray(cam, float)[None] + loc[:, 0:1] * R[:, 2][None]
            + loc[:, 1:2] * R[:, 0][None] + loc[:, 2:3] * R[:, 1][None])


def _scanner_samples():
    """Oberflächenpunkte des Handstück-Modells im Scanner-Frame (Meter). Der vordere Teil (Kopf/Hülse,
    der in den Mund kommt) wird dichter abgetastet als der Griff."""
    if "pts" not in _scanner_samples_cache:
        import trimesh
        parts = scanner_meshes_local()
        share = [0.6, 0.2, 0.2]                        # Hülse, Übergang, Körper
        pts = []
        for (v, f, _), sh in zip(parts, share):
            m = trimesh.Trimesh(v, f, process=False)
            n = max(50, int(SCANNER_MESH_SAMPLES * sh))
            try:
                surf, _ = trimesh.sample.sample_surface(m, n, seed=0)
            except TypeError:
                surf, _ = trimesh.sample.sample_surface(m, n)
            pts += [np.asarray(surf, float), v[::max(1, len(v) // 150)]]
        pts = np.vstack(pts)
        pts = pts[np.random.default_rng(0).permutation(len(pts))]   # gemischt: erste N = grobe Stichprobe
        _scanner_samples_cache["pts"] = pts
    return _scanner_samples_cache["pts"]


def _tolerance_mm_at(W):
    """Erlaubte Eindrücktiefe (mm) an Weltpunkten W (N,3, Meter): harter Gaumen PALATE_TOLERANCE_MM,
    sonst (Wange, Lippe, Zunge, Mundboden, weicher Gaumen) TISSUE_TOLERANCE_MM."""
    W = np.asarray(W, dtype=np.float64).reshape(-1, 3)
    tol = np.full(len(W), float(TISSUE_TOLERANCE_MM))
    m = _meta()
    if not m or "palate_table" not in m:
        return tol
    key = ("palate_y_max", CONFIG)
    if key not in _cache:
        _cache[key] = float(np.asarray(_load_upper().vertices)[:, 1].max()) * 1e3 - 5.0
    P = W * 1e3
    c = np.asarray(m["arch_center_xy"])
    d = P[:, :2] - c
    r = np.hypot(d[:, 0], d[:, 1])
    phi = np.degrees(np.arctan2(d[:, 0], -d[:, 1]))
    tc, tr, _ = (np.asarray(v) for v in m["palate_table"])
    r_l = np.interp(phi, np.concatenate([tc - 360, tc, tc + 360]), np.tile(tr, 3))
    hard = (r < r_l) & (P[:, 2] > m["z_occ_upper"] + 4.0) & (P[:, 1] < _cache[key])
    tol[hard] = PALATE_TOLERANCE_MM
    return tol


def _tissue_thresholds(loc, W=None):
    """Mindest-Signed-Distance je Scanner-Punkt: Kopf darf eindringen (Toleranz der Gewebeart am Ort W),
    Körper nicht."""
    # Sicherheitsabzug: die Stichprobe kann scharfe Kanten knapp verfehlen (~1.5 mm)
    tol = _tolerance_mm_at(W) if W is not None else np.full(len(loc), float(TISSUE_TOLERANCE_MM))
    head_tol = np.maximum(0.0, tol - 1.5) * 1e-3
    return np.where(loc[:, 0] > -HEAD_LEN_MM * 1e-3, -head_tol, BODY_CLEARANCE_MM * 1e-3)


def _mesh_collision(cam, R, exact=True):
    """Echtes Scanner-Modell in Pose (cam = Spitze, R wie scanner_pose) gegen Gewebe/Zähne.
    Kopf: Gewebe darf bis TISSUE_TOLERANCE_MM eingedrückt werden; Körper: BODY_CLEARANCE_MM Abstand.
    exact=False: nur die schnelle Prüfung über die Distanzfelder (für viele Zwischenposen einer Fahrt).
    None = frei."""
    loc = _scanner_samples()
    W = scanner_world(loc, cam, R)
    thr = _tissue_thresholds(loc, W)
    cl = JAW_CLEARANCE_MM * 1e-3

    def reason(sd, k):
        part = "head" if loc[k, 0] > -HEAD_LEN_MM * 1e-3 else "body"
        return f"scanner_{part}_hits_tissue@{(thr[k] - sd[k]) * 1000:.0f}mm"

    if USE_SDF_GRID:                                   # schnelle Vorprüfung (Raster)
        sd = _tissue_sd(W)
        bad = sd < thr
        if bad.any():
            return reason(sd, int(np.argmax(bad)))
        if np.any(_jaw_dist(W) < cl):
            return "scanner_mesh_hits_teeth"
        if not exact:
            return None
    # exakte Prüfung gegen das Mesh, grob -> fein
    for sl in (slice(0, SCANNER_MESH_COARSE), slice(SCANNER_MESH_COARSE, None)):
        sd = _tissue_sd(W[sl], exact=True)
        bad = sd < thr[sl]
        if np.any(bad):
            k = int(np.argmax(bad)) + (sl.start or 0)
            return reason(np.r_[np.zeros(sl.start or 0), sd], k)
        if np.any(_jaw_dist(W[sl], exact=True) < cl):
            return "scanner_mesh_hits_teeth"
    return None


def pose_collision(cam, R):
    """Schnelle Kollisionsprüfung einer Zwischenpose während einer Fahrt (gleiche Regeln wie für Scanposen:
    Kopf darf Gewebe leicht eindrücken, Körper hält Abstand, Abstand zu den Zähnen). None = frei."""
    return _mesh_collision(np.asarray(cam, float), np.asarray(R, float), exact=False)


def mouth_center_m():
    """Mitte der Mundöffnung zwischen den Lippen (m) – Drehpunkt für Kippbewegungen."""
    return _mouth_center_mm() * 1e-3


def _path_collision(cam, R):
    """Scanner geradlinig entlang seiner Achse herausziehen (Spitze -> Griff-Richtung) und
    unterwegs gegen Gewebe/Zähne prüfen. None = Weg frei."""
    loc = _scanner_samples()[:SCANNER_MESH_COARSE * 2]
    s = np.arange(ACCESS_PATH_STEP_MM, ACCESS_PATH_LEN_MM + 1e-9, ACCESS_PATH_STEP_MM) * 1e-3
    u = -R[:, 2]
    base = scanner_world(loc, cam, R)
    W = (base[None] + s[:, None, None] * u[None, None]).reshape(-1, 3)
    thr = _tissue_thresholds(np.tile(loc, (len(s), 1)), W).reshape(len(s), -1)
    sd = _tissue_sd(W).reshape(len(s), -1)
    bad = (sd < thr).any(axis=1)
    if bad.any():
        return f"path_blocked@{s[int(np.argmax(bad))] * 1000:.0f}mm"
    dj = _jaw_dist(W).reshape(len(s), -1)
    badj = (dj < JAW_CLEARANCE_MM * 1e-3).any(axis=1)
    if badj.any():
        return f"path_hits_teeth@{s[int(np.argmax(badj))] * 1000:.0f}mm"
    return None


def pose_penetration(cam, R, k=3):
    """Eindringtiefe des echten Scanner-Meshes ins Gewebe in mm: (Kopf, Körper). 0 = frei.
    Zur Diagnose der tatsächlich gerenderten/erreichten Pose. Robust gegen einzelne
    Vorzeichen-Ausreißer der Signed-Distance-Berechnung: es zählt der k-tiefste Punkt, nicht der tiefste."""
    loc = _scanner_samples()
    W = scanner_world(loc, np.asarray(cam, dtype=np.float64), R).astype(np.float32)
    sd = _tissue_sd(W, exact=True)
    head = loc[:, 0] > -HEAD_LEN_MM * 1e-3

    def pen(m):
        if not m.any():
            return 0.0
        v = np.sort(sd[m])[:k]
        return float(max(0.0, -v[-1]) * 1e3)
    return pen(head), pen(~head)


def _exit_point():
    """Punkt vor der Mundöffnung (m), zu dem der Schaft möglichst zeigen soll."""
    return (_mouth_center_mm() + np.array([0.0, -60.0, 0.0])) * 1e-3


_pose_cache = {}


def scanner_pose(cam_pos_m, target_pos_m):
    """
    Kollisionsfreie Scanner-Pose für Kamera -> Ziel.
    Rückgabe: (R, reason). R = 3x3-Rotationsmatrix (Spalten in Weltkoordinaten):
        R[:,0] = senkrecht zum Schaft auf der Blickseite (bei 90° Blickwinkel = Blickrichtung)
        R[:,2] = Schaftrichtung vom Flansch zur Spitze (= Werkzeug-z des Roboters)
    oder (None, Grund), wenn keine Pose ohne Kollision existiert.
    """
    cam = np.asarray(cam_pos_m, dtype=np.float64)
    fwd = np.asarray(target_pos_m, dtype=np.float64) - cam
    n = np.linalg.norm(fwd)
    if n < 1e-9:
        return None, "zero_direction"
    fwd /= n
    key = (CONFIG, _view_angle_deg(), BODY_CLEARANCE_MM, ACCESS_PATH_CHECK,
           TISSUE_TOLERANCE_MM, PALATE_TOLERANCE_MM, tuple(np.round(cam, 5)), tuple(np.round(fwd, 4)))
    if key in _pose_cache:
        return _pose_cache[key]

    va = np.radians(_view_angle_deg())

    def make_R(view, u):                 # u = Richtung Spitze -> Griff (senkrecht zur Blickrichtung)
        # Schaft (Flansch -> Spitze) bildet mit der Blickrichtung den Winkel va; bei 90° ist z = -u
        z = np.cos(va) * view - np.sin(va) * u
        z /= np.linalg.norm(z)
        y = np.cross(z, view); y /= np.linalg.norm(y)
        x = np.cross(y, z)               # senkrecht zum Schaft, auf der Blickseite (bei 90° = Blickrichtung)
        return np.column_stack([x, y, z])

    # Schaft bevorzugt Richtung Mundöffnung; sonst um die Blickachse gedrehte Varianten probieren
    e = _exit_point() - cam
    e0 = e - np.dot(e, fwd) * fwd
    if np.linalg.norm(e0) < 1e-6:
        a = np.array([0, -1.0, 0]) if abs(fwd[1]) < 0.9 else np.array([1.0, 0, 0])
        e0 = a - np.dot(a, fwd) * fwd
    e0 /= np.linalg.norm(e0)
    e1 = np.cross(fwd, e0)
    result, last = None, "scanner_hits_tissue"
    for ang in [0, 20, -20, 40, -40, 60, -60, 90, -90]:
        a = np.radians(ang)
        u = np.cos(a) * e0 + np.sin(a) * e1
        Rk = make_R(fwd, u)
        hit = _mesh_collision(cam, Rk)
        if hit is None and ACCESS_PATH_CHECK:
            hit = _path_collision(cam, Rk)
        if hit is None:
            result = (Rk, "ok")
            break
        last = hit
    if result is None:
        result = (None, last)
    if len(_pose_cache) > 20000:
        _pose_cache.clear()
    _pose_cache[key] = result
    return result


def rot_to_quat(R):
    """3x3-Rotationsmatrix -> Quaternion [x, y, z, w] (PyBullet-Konvention)."""
    m = np.asarray(R, dtype=np.float64)
    tr = np.trace(m)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w = 0.25 * s; x = (m[2, 1] - m[1, 2]) / s; y = (m[0, 2] - m[2, 0]) / s; z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w = (m[2, 1] - m[1, 2]) / s; x = 0.25 * s; y = (m[0, 1] + m[1, 0]) / s; z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w = (m[0, 2] - m[2, 0]) / s; x = (m[0, 1] + m[1, 0]) / s; y = 0.25 * s; z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w = (m[1, 0] - m[0, 1]) / s; x = (m[0, 2] + m[2, 0]) / s; y = (m[1, 2] + m[2, 1]) / s; z = 0.25 * s
    q = np.array([x, y, z, w]); return (q / np.linalg.norm(q)).tolist()


def _retract_mesh(cam, R, margin_m):
    """Rückzugspunkt: Kopf des Scanners (erste HEAD_LEN_MM) vollständig >5 mm vom Gewebe entfernt
    UND Spitze vor der Gesichtsfront."""
    loc = _scanner_samples()
    head = loc[loc[:, 0] > -HEAD_LEN_MM * 1e-3][:400]
    u = -R[:, 2]
    s = np.arange(0.0, 0.30, 0.003)
    base = scanner_world(head, cam, R)
    W = (base[None] + s[:, None, None] * u[None, None]).reshape(-1, 3)
    sd = _tissue_sd(W).reshape(len(s), -1)
    near = (sd < 0.005).any(axis=1)
    k = (int(np.where(near)[0].max()) + 1) if near.any() else 0
    k = min(k, len(s) - 1)
    # Spitze muss auch vor der Lippenebene liegen
    while k < len(s) - 1 and (cam + s[k] * u)[1] > -0.03:
        k += 1
    return cam + (s[k] + margin_m) * u


def retract_point(cam_pos_m, target_pos_m, margin_m=0.015, R=None):
    """Kamerapunkt nach Herausziehen des Scanners entlang seines Schafts,
    bis die Spitze vor dem Gesicht liegt (für kollisionsfreies Aus-/Einfahren)."""
    cam = np.asarray(cam_pos_m, dtype=np.float64)
    if R is None:
        R, _ = scanner_pose(cam_pos_m, target_pos_m)
    if R is None:                                   # keine gültige Pose: entlang der Blickachse zurück
        u = -(np.asarray(target_pos_m) - cam); u /= np.linalg.norm(u) + 1e-12
        return cam + 0.06 * u
    return _retract_mesh(cam, R, margin_m)

def lower_jaw_path():
    """Pfad zur Unterkiefer-STL passend zur Variante (mm)."""
    return _path("lower")


def _raycast_scene():
    """RaycastingScene mit Gewebe (geschlossener Körper) + ggf. Unterkiefer, in Metern.
    Ist der Unterkiefer Scan-Ziel, zählt er (wie der Oberkiefer) nicht als Hindernis."""
    key = ("rc", CONFIG, SCAN_BOTH_JAWS)
    if key not in _cache:
        tissue = o3d.t.geometry.TriangleMesh.from_legacy(_load_legacy("tissue"))
        sc_all = o3d.t.geometry.RaycastingScene()
        sc_all.add_triangles(tissue)
        if not SCAN_BOTH_JAWS:
            sc_all.add_triangles(
                o3d.t.geometry.TriangleMesh.from_legacy(_load_legacy("lower")))
        sc_tis = o3d.t.geometry.RaycastingScene()   # nur Gewebe (für Inside-Test)
        sc_tis.add_triangles(tissue)
        _cache[key] = (sc_all, sc_tis)
    return _cache[key]


# ── Reachability Check ────────────────────────────────────────────────────────

def is_reachable(cam_pos_m, target_pos_m):
    """
    Prüft ob eine Scan-Position physikalisch erreichbar ist.
    Beide Positionen in Metern (wie im restlichen Code).

    1. Die Kamera darf nicht tiefer als TISSUE_TOLERANCE_MM im Weichgewebe
       stecken (und nicht im Unterkiefer).
    2. Die Sichtlinie Kamera → Ziel darf weder Gewebe noch Unterkiefer
       durchqueren (die ersten TISSUE_TOLERANCE_MM ab Kamera sind erlaubt).
    """
    cam = np.asarray(cam_pos_m, dtype=np.float64)
    tgt = np.asarray(target_pos_m, dtype=np.float64)
    fwd = tgt - cam
    dist = np.linalg.norm(fwd)
    if dist < 1e-8:
        return False, "zero_direction"
    fwd /= dist

    sc_all, sc_tis = _raycast_scene()
    tol = float(_tolerance_mm_at(cam[None])[0]) * 1e-3
    q = o3d.core.Tensor(cam[None].astype(np.float32))

    # Scannerkörper (Kopf + Schaft) kollidiert mit Gewebe oder Zähnen?
    R, hit = scanner_pose(cam, tgt)
    if R is None:
        return False, hit

    # Kamera im Gewebe?
    if USE_SDF_GRID:
        sdc = float(_tissue_sd(cam[None])[0])
        if sdc < 0 and (tol <= 0 or -sdc > tol):
            return False, "cam_in_tissue"
    elif sc_tis.compute_occupancy(q).numpy()[0] > 0.5:
        if tol <= 0:
            return False, "cam_in_tissue"
        d = abs(sc_tis.compute_signed_distance(q).numpy()[0])
        if d > tol:
            return False, "cam_in_tissue"

    # Sichtlinie (Start nach der Toleranzzone, Ende 0.5 mm vor dem Ziel)
    start = cam + fwd * min(tol, dist * 0.5)
    seg = dist - min(tol, dist * 0.5) - 0.0005
    if seg > 0 and USE_SDF_GRID and SCAN_BOTH_JAWS:
        ts = np.linspace(0.0, seg, int(seg / 0.001) + 2)
        if np.any(_tissue_sd(start[None] + ts[:, None] * fwd[None]) < 0):
            return False, "line_of_sight_blocked"
    elif seg > 0:
        ray = o3d.core.Tensor(np.r_[start, fwd][None].astype(np.float32))
        t_hit = sc_all.cast_rays(ray)["t_hit"].numpy()[0]
        if np.isfinite(t_hit) and t_hit < seg:
            return False, "line_of_sight_blocked"

    return True, "ok"


def find_reachable_view(cam_pos_m, target_pos_m):
    """Wie is_reachable, probiert aber bei Misserfolg gekippte Ansichten (siehe MAX_TILT_DEG).
    Rückgabe: (ok, cam_pos, reason). cam_pos ist bei Erfolg ggf. die gekippte Kamera-Position
    (Ziel und Abstand bleiben gleich), sonst die Eingabe."""
    ok, why = is_reachable(cam_pos_m, target_pos_m)
    if ok or MAX_TILT_DEG <= 0:
        return ok, cam_pos_m, why
    cam = np.asarray(cam_pos_m, dtype=np.float64)
    tgt = np.asarray(target_pos_m, dtype=np.float64)
    v = cam - tgt
    d = np.linalg.norm(v)
    if d < 1e-8:
        return False, cam_pos_m, why
    n = v / d
    e = _exit_point() - tgt
    t = e - np.dot(e, n) * n                      # Richtung zur Mundöffnung, senkrecht zur Normalen
    if np.linalg.norm(t) < 1e-6:
        t = np.cross(n, [0.0, 0.0, 1.0])
        if np.linalg.norm(t) < 1e-6:
            t = np.cross(n, [1.0, 0.0, 0.0])
    a = t / np.linalg.norm(t)
    b = np.cross(n, a)
    for ang, az in TILT_TRIES:
        if ang > MAX_TILT_DEG + 1e-9:
            continue
        th, ph = np.radians(ang), np.radians(az)
        dirv = np.cos(th) * n + np.sin(th) * (np.cos(ph) * a + np.sin(ph) * b)
        cam2 = tgt + d * dirv
        ok2, _ = is_reachable(cam2.tolist(), tgt.tolist())
        if ok2:
            return True, cam2.tolist(), f"ok_tilt{ang:.0f}"
    return False, cam_pos_m, why


# ── Meshes ────────────────────────────────────────────────────────────────────

def get_o3d_meshes(scale=0.001, include_lower=None):
    """
    Open3D-Meshes des Mundraums (Kopien, dürfen verändert werden).
    scale=0.001 → mm → Meter (default).
    include_lower: Unterkiefer mitliefern. None = nur wenn er nicht ohnehin
                   Teil von scene.mesh ist (SCAN_BOTH_JAWS=False).
    Rückgabe: [(mesh, label)]
    """
    if include_lower is None:
        include_lower = not SCAN_BOTH_JAWS
    parts = [("tissue", "soft_tissue", [0.85, 0.52, 0.50])]
    if include_lower:
        parts.append(("lower", "lower_jaw", [0.90, 0.87, 0.80]))
    out = []
    for kind, label, color in parts:
        m = o3d.geometry.TriangleMesh(_load_legacy(kind, scale))
        m.paint_uniform_color(color)
        out.append((m, label))
    return out


def get_occluder_meshes_t():
    """Tensor-Meshes (Meter) für Verdeckung im VirtualScanner
    (Unterkiefer nur, wenn er nicht selbst gescannt wird)."""
    kinds = ("tissue",) if SCAN_BOTH_JAWS else ("tissue", "lower")
    return [o3d.t.geometry.TriangleMesh.from_legacy(_load_legacy(k)) for k in kinds]


def _sphere_dirs(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.column_stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)])


def inside_mouth(points_m, n_dirs=26, max_dist_m=0.08, min_hit_frac=0.8, behind_lips_frac=0.4):
    """Automatische Region of Interest aus dem Anatomiemodell (das für die Kollisionsprüfung ohnehin
    bekannt sein muss): True für Punkte im Mundinnenraum, d. h. nicht im Gewebe und von (fast) allen
    Seiten innerhalb max_dist_m von Weichgewebe umschlossen. Punkte vor dem Gesicht oder außerhalb
    des Kopfes -> False.
    Bei weit abgehaltenen Lippen (große Mundöffnung) sehen Punkte an den Frontzähnen durch die Öffnung nach
    draußen; deshalb gilt ein Punkt HINTER der Lippenebene schon ab behind_lips_frac umschlossen als innen."""
    P = np.asarray(points_m, dtype=np.float64).reshape(-1, 3)
    if len(P) == 0:
        return np.zeros(0, bool)
    out = _tissue_sd(P) > 0
    idx = np.where(out)[0]
    res = np.zeros(len(P), bool)
    if len(idx):
        tis, _ = _collision_scenes()
        D = _sphere_dirs(n_dirs)
        O = np.repeat(P[idx], len(D), axis=0)
        R = np.tile(D, (len(idx), 1))
        t = tis.cast_rays(o3d.core.Tensor(np.hstack([O, R]).astype(np.float32)))["t_hit"].numpy()
        frac = (t.reshape(len(idx), len(D)) < max_dist_m).mean(axis=1)
        behind = P[idx, 1] > mouth_center_m()[1]          # y wächst nach hinten; Lippenebene = Mundmitte
        res[idx] = (frac >= min_hit_frac) | (behind & (frac >= behind_lips_frac))
    return res


def _mouth_center_mm():
    m = _meta()
    if m and "mouth_center_mm" in m:
        return np.asarray(m["mouth_center_mm"], dtype=np.float64)
    return _MOUTH_CENTER_MM[CONFIG]


