"""
coverage_analysis.py — Warum fehlt Fläche im Endmodell?  (Erreichbarkeits-Maximum + Ursachen der Lücken)

Teil A  Erreichbares Maximum (unabhängig vom Planer)
    Auf der Referenz (frei liegende Kieferoberfläche, also nicht im Weichgewebe versteckt) liegen viele Punkte.
    Für zufällig gewählte, noch nicht gesehene Punkte werden Scannerposen ausprobiert (Kamera im Abstand
    DIST_MM, Blickrichtung bis TILT_MAX_DEG von der Flächennormalen weg). Eine Pose zählt, wenn sie
      • geometrisch erreichbar ist (oral_cavity.find_reachable_view: Handstück gegen Gewebe/Zähne, Sichtlinie), und
      • mit --mit-roboter zusätzlich vom UR5e angefahren werden kann (Anfahrt von außen, volle Fahrtprüfung).
    Gesehen ist ein Punkt, wenn sein Strahl im Tiefenbild der Pose (mit Gewebe-Verdeckung) ankommt.
    Die Vereinigung über alle Posen = Maximum, das irgendein Planer erreichen könnte. Das ist eine zufällige
    Suche, also eine UNTERE Schranke des echten Maximums (mehr Versuche -> höher).

Teil B  Ursachen der Lücken eines Laufs (--lauf=<Ordner in results/>)
    Jeder frei liegende Referenzpunkt, der im Endmodell fehlt (Abstand > Schwelle), landet in genau einer Gruppe:
      unerreichbar     im Maximum nie gesehen (bei --mit-roboter getrennt: geometrisch / nur der Roboter nicht)
      Planer           im Maximum sichtbar, aber kein Scan des Laufs hat ihn gesehen
      Rekonstruktion   mindestens ein (angenommener) Scan hat ihn gesehen, trotzdem fehlt er im Modell
                       (Registrierung, TSDF, Marching Cubes)
    Schwellen (Abstand Referenzpunkt -> Endmodell, mm) standardmäßig 0.2 und 0.5.

Teil C  Warum hat der Planer die ausgelassenen Stellen nicht gescannt? (braucht planer_zustand.npz aus dem Lauf)
    Für jeden Punkt der Gruppe "Planer" wird das Etikett des nächsten Randpunkts der Planerkarte (innerhalb
    RAND_RADIUS_MM) nachgeschlagen: Rand am Gewebe / außerhalb der Mundregion / aufgegeben / als unerreichbar
    gewertet / Randstück zu klein / kein Randpunkt in der Nähe (Rand nie erkannt). Dazu die größten
    zusammenhängenden Flecken mit Ort. Ergebnis auch als coverage_ursache_<Schwelle>mm.ply.

Aufruf (im Ordner src):
    poetry run python tools/coverage_analysis.py --mund=mund_spalt20                         nur Teil A
    poetry run python tools/coverage_analysis.py --mund=mund_spalt20 --mit-roboter           Teil A mit Roboter (langsam)
    poetry run python tools/coverage_analysis.py --mund=mund_spalt20 --lauf=auto_scan_mund_spalt20_ideal
Optionen:
    --mund=              Mundmodell wie im Lauf (bei --lauf aus bericht.json, sonst Standard)
    --view-angle=60      Winkel Blick/Schaft wie im Lauf (bei --lauf aus bericht.json)
    --punkte=100000      Referenzpunkte zum Auswerten
    --schwellen=0.2,0.5  Abdeckungsschwellen in mm
    --mit-roboter        zusätzlich Roboter-Erreichbarkeit
    --versuche=3         so viele Runden (je --pro-runde Posen) pro Zielpunkt, bevor er als unerreichbar gilt
    --pro-runde=10       Posen pro Runde
    --tilt=70            größter Winkel zwischen Blickrichtung und Flächennormale (Grad)
    --max-posen=4000     Obergrenze für angenommene Posen
    --max-min=0          Zeitlimit in Minuten (0 = keins); danach wird mit dem bisherigen Stand ausgewertet
    --weiter             vorherigen Stand (coverage_max_*.npz) fortsetzen
    --seed=0
Ausgabe: results/coverage_<Name>/  coverage_bericht.txt/.json, coverage_<schwelle>mm.ply (Punktwolke,
    grün abgedeckt, gelb Planer, blau Rekonstruktion, rot unerreichbar, orange nur Roboter nicht), coverage_max_*.npz
"""

import os
import sys
import time
import json
import numpy as np
import open3d as o3d

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC)
sys.path.insert(0, os.path.join(SRC, "tools"))

import oral_cavity


def _opt(name, default):
    for a in sys.argv[1:]:
        if a.startswith(f"--{name}="):
            v = a.split("=", 1)[1]
            return v if isinstance(default, str) else type(default)(v)
    return default


LAUF = _opt("lauf", "")
RUN_DIR = os.path.join(SRC, "results", LAUF) if LAUF else ""
_binfo = {}
if RUN_DIR and os.path.exists(os.path.join(RUN_DIR, "bericht.json")):
    with open(os.path.join(RUN_DIR, "bericht.json"), encoding="utf-8") as f:
        _binfo = json.load(f)
MUND = _opt("mund", "" if not _binfo else ("" if _binfo.get("mundmodell", "standard") == "standard" else _binfo["mundmodell"]))
VIEW_ANGLE = _opt("view-angle", float(_binfo.get("blickwinkel_grad", oral_cavity.OMNI_VIEW_ANGLE_DEG)))
oral_cavity.OMNI_VIEW_ANGLE_DEG = VIEW_ANGLE
oral_cavity.set_mouth(MUND)

from scene import Scene
from scanner import VirtualScanner

N_POINTS = _opt("punkte", 100000)
THRESH = [float(x) for x in _opt("schwellen", "0.2,0.5").split(",")]
WITH_ROBOT = "--mit-roboter" in sys.argv
ROUNDS = _opt("versuche", 3)
PER_ROUND = _opt("pro-runde", 10)
TILT_MAX = _opt("tilt", 70.0)
MAX_VIEWS = _opt("max-posen", 4000)
MAX_MIN = _opt("max-min", 0.0)
RESUME = "--weiter" in sys.argv
SEED = _opt("seed", 0)
DIST_MM = (4.0, 12.0)            # Fenster <-> Oberfläche, wie BlindNBVPlanner.DIST_RANGE
RAND_RADIUS_MM = 4.0             # Teil C: Randpunkt der Planerkarte gilt als zugehörig, wenn er so nah liegt
DEPTH_TOL = 0.0003               # m: so nah muss die gemessene Tiefe an der Tiefe des Referenzpunkts liegen
STL = os.path.join(SRC, "..", "models", "_UpperJaw.stl")
NAME = (LAUF or ("max" + ("_" + MUND if MUND else ""))) + ("_roboter" if WITH_ROBOT and not LAUF else "")
OUT = os.path.join(SRC, "results", "coverage_" + NAME)


def sample_surface(mesh, n, rng):
    """n gleichmäßig verteilte Punkte mit Dreiecks-ID und Normale (m)."""
    V = np.asarray(mesh.vertices)
    T = np.asarray(mesh.triangles)
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    tri = rng.choice(len(T), size=n, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
    P = ((1 - r1)[:, None] * a[tri] + (r1 * (1 - r2))[:, None] * b[tri] + (r1 * r2)[:, None] * c[tri])
    mesh.compute_triangle_normals()
    N = np.asarray(mesh.triangle_normals)[tri]
    return P, tri, N


class Visibility:
    """Welche Referenzpunkte sieht eine Scannerpose (mit Verdeckung durch Kiefer und Gewebe)?"""

    def __init__(self, scanner, pts):
        self.sc = scanner
        self.S = pts

    def __call__(self, cam, tgt):
        sc = self.sc
        _, depth, E, _ = sc.scan(cam, tgt)
        out = np.zeros(len(self.S), bool)
        if not (depth > 0).any():
            return out
        P = self.S @ E[:3, :3].T + E[:3, 3]
        z = P[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = sc.fx * P[:, 0] / z + sc.cx
            v = sc.fy * P[:, 1] / z + sc.cy
        ok = ((z > sc.z_near) & (z < sc.z_far) & (u >= -0.5) & (u < sc.img_width - 0.5)
              & (v >= -0.5) & (v < sc.img_height - 0.5))
        idx = np.where(ok)[0]
        ui = np.clip(np.rint(u[idx]).astype(int), 0, sc.img_width - 1)
        vi = np.clip(np.rint(v[idx]).astype(int), 0, sc.img_height - 1)
        d = depth[vi, ui]
        out[idx[(d > 0) & (np.abs(d - z[idx]) < DEPTH_TOL)]] = True
        return out


def random_view(tgt, n, rng):
    """Kamera im Abstand vor dem Ziel; Richtung zufällig in einer Kappe von TILT_MAX Grad um +-Normale."""
    s = 1.0 if rng.random() < 0.5 else -1.0
    ax = s * n / (np.linalg.norm(n) + 1e-12)
    cmax = np.cos(np.radians(TILT_MAX))
    th = np.arccos(1 - rng.random() * (1 - cmax))
    ph = 2 * np.pi * rng.random()
    a = np.cross(ax, [0.0, 0.0, 1.0])
    if np.linalg.norm(a) < 1e-6:
        a = np.cross(ax, [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(ax, a)
    d = np.cos(th) * ax + np.sin(th) * (np.cos(ph) * a + np.sin(ph) * b)
    return tgt + d * rng.uniform(*DIST_MM) * 1e-3


def blocked_by_jaw(scanner, cam, tgt):
    """Billige Vorprüfung: liegt Kiefer zwischen Kamera und Ziel? (Kamera dann auf der falschen Seite)"""
    d = np.asarray(cam) - np.asarray(tgt)
    L = np.linalg.norm(d)
    o = np.asarray(tgt) + d / L * 0.0003
    ray = o3d.core.Tensor(np.r_[o, d / L][None].astype(np.float32))
    r = scanner.o3d_scene.cast_rays(ray)
    return bool(np.isfinite(r["t_hit"].numpy()[0]) and r["t_hit"].numpy()[0] < L - 0.0006
                and int(r["geometry_ids"].numpy()[0]) == scanner.jaw_geom_id)


def max_sweep(scanner, vis, P, N, free, rng, robot):
    """Teil A. Rückgabe: seen_geo, seen_rob (bool je Punkt), Zähler."""
    n = len(P)
    ckpt = os.path.join(OUT, f"coverage_max_{N_POINTS}_{SEED}{'_r' if robot else ''}.npz")
    seen_geo = np.zeros(n, bool)
    seen_rob = np.zeros(n, bool)
    tries = np.zeros(n, int)
    stats = {"posen_geo": 0, "posen_rob": 0, "versuche": 0}
    if RESUME and os.path.exists(ckpt):
        z = np.load(ckpt)
        seen_geo, seen_rob, tries = z["seen_geo"], z["seen_rob"], z["tries"]
        stats = json.loads(str(z["stats"]))
        print(f"Stand fortgesetzt: {stats}")
    done = seen_rob if robot else seen_geo
    t0, last_print = time.time(), time.time()
    last_ck = time.time()
    while True:
        todo = np.where(free & ~done & (tries < ROUNDS))[0]
        if len(todo) == 0:
            print("Alle Zielpunkte gesehen oder aufgegeben.")
            break
        if stats["posen_geo"] >= MAX_VIEWS:
            print(f"Obergrenze {MAX_VIEWS} Posen erreicht.")
            break
        if MAX_MIN and (time.time() - t0) / 60 > MAX_MIN:
            print(f"Zeitlimit {MAX_MIN:g} min erreicht.")
            break
        i = int(rng.choice(todo))
        found = False
        for _ in range(PER_ROUND):
            stats["versuche"] += 1
            cam = random_view(P[i], N[i], rng)
            if blocked_by_jaw(scanner, cam, P[i]):
                continue
            ok, cam2, _ = oral_cavity.find_reachable_view(cam.tolist(), P[i].tolist())
            if not ok:
                continue
            v = vis(cam2, P[i].tolist())
            if not v[i]:
                continue
            seen_geo |= v
            stats["posen_geo"] += 1
            if robot is not None:
                if not robot.motion_ok(cam2, P[i].tolist(), verbose=False):
                    continue
                seen_rob |= v
                stats["posen_rob"] += 1
            found = True
            break
        tries[i] += 1
        if time.time() - last_print > 20:
            last_print = time.time()
            nf = max(int(free.sum()), 1)
            print(f"  {stats['posen_geo']} Posen, gesehen {100 * (seen_geo & free).sum() / nf:.1f} % (geometrisch)"
                  + (f", {100 * (seen_rob & free).sum() / nf:.1f} % (Roboter)" if robot is not None else "")
                  + f", offen {len(todo)} Zielpunkte, {(time.time() - t0) / 60:.1f} min", flush=True)
        if time.time() - last_ck > 300:
            last_ck = time.time()
            np.savez(ckpt, seen_geo=seen_geo, seen_rob=seen_rob, tries=tries, stats=json.dumps(stats))
    np.savez(ckpt, seen_geo=seen_geo, seen_rob=seen_rob, tries=tries, stats=json.dumps(stats))
    return seen_geo, seen_rob, stats, tries


def run_seen(vis, poses_file, n):
    """Teil B: welche Punkte haben die angenommenen Scans des Laufs gesehen (wahre Posen)."""
    with open(poses_file, encoding="utf-8") as f:
        poses = json.load(f)
    seen = np.zeros(n, bool)
    used = 0
    for p in poses:
        if not p.get("angenommen", True):
            continue
        seen |= vis(np.array(p["cam_mm"]) * 1e-3, np.array(p["tgt_mm"]) * 1e-3)
        used += 1
    return seen, used, len(poses)


CAUSE_NAMES = {0: "Karte grenzt an, aber Rand nie erkannt", 1: "Rand am Gewebe (Planer hielt es für Gewebe)",
               2: "Rand außerhalb der Mundregion", 3: "aufgegeben (mehrfach gezielt gescannt, Rand blieb)",
               4: "als unerreichbar gewertet (Planer fand keine Pose)", 5: "Randstück zu klein (ignoriert)",
               6: "noch offener Rand (Lauf endete vorher)", 7: "Gegend weit weg von der bekannten Karte (nie erreicht)"}
CAUSE_COLORS = {0: (0.6, 0.2, 0.8), 1: (0.9, 0.5, 0.1), 2: (0.2, 0.8, 0.8), 3: (0.95, 0.85, 0.1),
                4: (0.85, 0.1, 0.1), 5: (0.5, 0.3, 0.1), 6: (0.2, 0.4, 0.9), 7: (0.9, 0.2, 0.7)}


def planner_causes(P, mask, state_file):
    """Ursache je Punkt in mask (Teil C). Rückgabe: Array (len(P),) mit Etiketten, -1 = nicht in mask."""
    from scipy.spatial import cKDTree
    z = np.load(state_file)
    K, lab = z["pts_mm"] * 1e-3, z["label"]
    F, FL = K[lab > 0], lab[lab > 0]
    cause = np.full(len(P), -1, int)
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return cause
    cause[idx] = 0
    if len(F):
        dist, nn = cKDTree(F).query(P[idx])
        near = dist < RAND_RADIUS_MM * 1e-3
        cause[idx[near]] = FL[nn[near]]
    far = cKDTree(K).query(P[idx])[0] > RAND_RADIUS_MM * 1e-3
    cause[idx[(cause[idx] == 0) & far]] = 7         # kein Rand in der Nähe UND keine bekannte Fläche in der Nähe
    return cause


def patches(Q, radius_mm=0.8):
    """Zusammenhängende Flecken (Punktwolke Q in m): Etikett je Punkt und Größen."""
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    pr = cKDTree(Q).query_pairs(radius_mm * 1e-3, output_type="ndarray")
    A = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(Q), len(Q)))
    n, lab = connected_components(A, directed=False)
    return lab, np.bincount(lab, minlength=n)


def pct(m, base):
    return 100.0 * float(np.count_nonzero(m & base)) / max(int(base.sum()), 1)


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    scene = Scene(STL, gui=False)
    scanner = VirtualScanner(scene, seed=SEED)
    P, tri, N = sample_surface(scene.mesh, N_POINTS, rng)
    free = oral_cavity._tissue_sd(P, exact=True) > 0.0005          # nicht im Weichgewebe versteckt
    upper = tri < scene.n_upper_triangles
    print(f"\n{len(P):,} Referenzpunkte, davon frei liegend {100 * free.mean():.0f} % "
          f"(Oberkiefer {int((free & upper).sum()):,}, Unterkiefer {int((free & ~upper).sum()):,})")
    vis = Visibility(scanner, P)
    robot = None
    if WITH_ROBOT:
        from ur5e_robot import UR5e
        robot = UR5e()

    print("\n=== Teil A: erreichbares Maximum ===")
    t0 = time.time()
    seen_geo, seen_rob, st, tries = max_sweep(scanner, vis, P, N, free, rng, robot)
    t_a = time.time() - t0
    seen_max = seen_rob if robot is not None else seen_geo
    undecided = free & ~seen_max & (tries < ROUNDS)         # Suche vorzeitig beendet: noch nicht entschieden
    if undecided.any():
        print(f"ACHTUNG: {pct(undecided, free):.1f} % der Fläche sind noch nicht entschieden (Suche vorzeitig beendet, "
              f"mit --weiter fortsetzen) – die 'unerreichbar'-Werte sind dann zu hoch.")

    L = ["Abdeckungsanalyse", f"Mundmodell: {MUND or 'Standard'}, Winkel Blick/Schaft {VIEW_ANGLE:g}°, Seed {SEED}",
         f"{len(P):,} Referenzpunkte, frei liegend {100 * free.mean():.1f} % (der Rest steckt im Weichgewebe und zählt nicht)",
         "", "Teil A – erreichbares Maximum (zufällige Suche = untere Schranke des echten Maximums)",
         f"  {st['posen_geo']} geometrisch erreichbare Posen" + (f", davon {st['posen_rob']} vom Roboter anfahrbar" if robot is not None else "")
         + f", {st['versuche']} Versuche, {t_a / 60:.1f} min",
         f"  gesehen, geometrisch erreichbar: {pct(seen_geo, free):.1f} % der frei liegenden Fläche "
         f"(Oberkiefer {pct(seen_geo, free & upper):.1f} %, Unterkiefer {pct(seen_geo, free & ~upper):.1f} %)"]
    if robot is not None:
        L.append(f"  gesehen, mit Roboter:            {pct(seen_rob, free):.1f} % "
                 f"(Oberkiefer {pct(seen_rob, free & upper):.1f} %, Unterkiefer {pct(seen_rob, free & ~upper):.1f} %)")
    if undecided.any():
        L.append(f"  ACHTUNG: {pct(undecided, free):.1f} % noch nicht entschieden (Suche vorzeitig beendet, --weiter nutzen); "
                 f"'unerreichbar' unten ist dann zu hoch und enthält diese Stellen")
    info = {"mund": MUND or "standard", "blickwinkel": VIEW_ANGLE, "punkte": len(P), "frei_prozent": float(free.mean() * 100),
            "maximum_geometrisch_prozent": pct(seen_geo, free),
            "maximum_roboter_prozent": pct(seen_rob, free) if robot is not None else None, "sweep": st}

    colors = {}
    if LAUF:
        print("\n=== Teil B: Ursachen der Lücken im Lauf ===")
        stl = os.path.join(RUN_DIR, "rekonstruktion.stl")
        poses = os.path.join(RUN_DIR, "scan_posen.json")
        if not os.path.exists(stl):
            sys.exit(f"{stl} fehlt")
        rec = o3d.io.read_triangle_mesh(stl)
        rec.scale(0.001, center=[0, 0, 0])
        rs = o3d.t.geometry.RaycastingScene()
        rs.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(rec))
        d = rs.compute_distance(o3d.core.Tensor(P.astype(np.float32))).numpy() * 1e3
        have_poses = os.path.exists(poses)
        if have_poses:
            seen_run, n_used, n_all = run_seen(vis, poses, len(P))
        else:
            seen_run = None
            L += ["", f"  (scan_posen.json fehlt – Lauf mit der neuen run_auto_scan.py wiederholen, dann kann zwischen "
                      f"Planer und Rekonstruktion unterschieden werden)"]
        L += ["", f"Teil B – Lauf {LAUF}"]
        if have_poses:
            L.append(f"  {n_used} von {n_all} Scans angenommen; sie haben {pct(seen_run, free):.1f} % der frei liegenden "
                     f"Fläche gesehen (Maximum: {pct(seen_max, free):.1f} %, der Lauf nutzt davon "
                     f"{100 * pct(seen_run & seen_max, free) / max(pct(seen_max, free), 1e-9):.1f} %)")
        info["lauf"] = {"ordner": LAUF, "scans_angenommen": n_used if have_poses else None,
                        "gesehen_prozent": pct(seen_run, free) if have_poses else None, "schwellen": {}}
        for th in THRESH:
            cov = d < th
            nc = free & ~cov
            if robot is not None:
                g_un = nc & ~seen_geo
                g_rob = nc & seen_geo & ~seen_rob
                g_unreach = g_un | g_rob
            else:
                g_un = nc & ~seen_geo
                g_rob = np.zeros(len(P), bool)
                g_unreach = g_un
            if have_poses:
                g_plan = nc & ~g_unreach & ~seen_run
                g_rek = nc & ~g_unreach & seen_run
            else:
                g_plan = nc & ~g_unreach
                g_rek = np.zeros(len(P), bool)
            r = {"abdeckung": pct(cov, free), "unerreichbar_geometrisch": pct(g_un, free),
                 "unerreichbar_nur_roboter": pct(g_rob, free), "planer": pct(g_plan, free), "rekonstruktion": pct(g_rek, free),
                 "oberkiefer_abdeckung": pct(cov, free & upper), "unterkiefer_abdeckung": pct(cov, free & ~upper)}
            info["lauf"]["schwellen"][f"{th:g}"] = r
            L += ["", f"  Schwelle {th:g} mm  (Referenzpunkt gilt als abgedeckt, wenn das Endmodell näher als {th:g} mm liegt)",
                  f"    abgedeckt:                       {r['abdeckung']:5.1f} %   (Oberkiefer {r['oberkiefer_abdeckung']:.1f} %, Unterkiefer {r['unterkiefer_abdeckung']:.1f} %)",
                  f"    fehlt, unerreichbar (geometr.):  {r['unerreichbar_geometrisch']:5.1f} %",
                  *([f"    fehlt, nur Roboter kommt nicht:  {r['unerreichbar_nur_roboter']:5.1f} %"] if robot is not None else []),
                  f"    fehlt, Planer hat es ausgelassen:{r['planer']:5.1f} %" if have_poses else
                  f"    fehlt, erreichbar (Planer/Rek.): {r['planer']:5.1f} %",
                  *([f"    fehlt, trotz Scan (Rekonstr.):   {r['rekonstruktion']:5.1f} %"] if have_poses else [])]
            col = np.zeros((len(P), 3))
            col[:] = (0.7, 0.7, 0.7)
            col[free & cov] = (0.2, 0.7, 0.2)
            col[g_rek] = (0.2, 0.4, 0.9)
            col[g_plan] = (0.95, 0.85, 0.1)
            col[g_un] = (0.85, 0.1, 0.1)
            col[g_rob] = (0.95, 0.5, 0.1)
            colors[th] = col
            state = os.path.join(RUN_DIR, "planer_zustand.npz")
            if g_plan.any() and os.path.exists(state):
                cause = planner_causes(P, g_plan, state)
                L += ["", f"    Teil C – warum hat der Planer die {r['planer']:.1f} % (Schwelle {th:g} mm) ausgelassen?"]
                r["ursachen"] = {}
                for k in sorted(CAUSE_NAMES):
                    m_k = cause == k
                    if m_k.any():
                        r["ursachen"][CAUSE_NAMES[k]] = pct(m_k, free)
                        L.append(f"      {pct(m_k, free):5.2f} %  {CAUSE_NAMES[k]}")
                lab_p, sz = patches(P[g_plan])
                big = np.argsort(-sz)[:10]
                L.append("      größte Flecken (Mitte in mm, Punkte, Ursache, Kiefer):")
                Qp, Qi = P[g_plan], np.where(g_plan)[0]
                for b in big:
                    if sz[b] < 30:
                        break
                    sel = lab_p == b
                    ck = np.bincount(cause[Qi[sel]], minlength=8).argmax()
                    ctr = Qp[sel].mean(0) * 1e3
                    L.append(f"        ({ctr[0]:5.0f},{ctr[1]:4.0f},{ctr[2]:5.0f})  {int(sz[b]):5d}  {CAUSE_NAMES[ck].split(' (')[0]:<34s} "
                             f"{'Oberkiefer' if upper[Qi[sel]].mean() > 0.5 else 'Unterkiefer'}")
                cc = np.full((len(P), 3), 0.7)
                cc[free & cov] = (0.2, 0.7, 0.2)
                for k, c in CAUSE_COLORS.items():
                    cc[cause == k] = c
                cc[g_un | g_rob] = (0.25, 0.25, 0.25)
                cc[g_rek] = (0.2, 0.4, 0.9)
                pcu = o3d.geometry.PointCloud()
                pcu.points = o3d.utility.Vector3dVector(P * 1e3)
                pcu.colors = o3d.utility.Vector3dVector(cc)
                o3d.io.write_point_cloud(os.path.join(OUT, f"coverage_ursache_{th:g}mm.ply"), pcu)
            elif g_plan.any():
                L += ["", "    (Teil C nicht möglich: planer_zustand.npz fehlt im Lauf-Ordner – Lauf mit der neuen run_auto_scan.py wiederholen)"]
    L += ["", "Dateien: coverage_<Schwelle>mm.ply (Punktwolke in mm; grün abgedeckt, gelb Planer, blau Rekonstruktion, "
              "rot unerreichbar, orange nur Roboter nicht, grau im Gewebe); coverage_ursache_<Schwelle>mm.ply färbt die "
              "Planer-Lücken nach Ursache (Teil C: violett Rand nie erkannt, magenta Gegend nie erreicht, orange Rand am Gewebe, gelb aufgegeben, "
              "rot als unerreichbar gewertet, cyan außerhalb Mundregion, braun zu kleines Randstück, blau trotz Scan im Modell fehlend, dunkelgrau unerreichbar, grün abgedeckt)" if LAUF else ""]
    txt = "\n".join(L)
    print("\n" + txt)
    with open(os.path.join(OUT, "coverage_bericht.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    with open(os.path.join(OUT, "coverage_bericht.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    for th, col in colors.items():
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(P * 1e3)
        pc.colors = o3d.utility.Vector3dVector(col)
        o3d.io.write_point_cloud(os.path.join(OUT, f"coverage_{th:g}mm.ply"), pc)
    if not LAUF:
        col = np.full((len(P), 3), 0.7)
        col[free & seen_geo] = (0.2, 0.7, 0.2)
        col[free & ~seen_geo] = (0.85, 0.1, 0.1)
        if robot is not None:
            col[free & seen_geo & ~seen_rob] = (0.95, 0.5, 0.1)
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(P * 1e3)
        pc.colors = o3d.utility.Vector3dVector(col)
        o3d.io.write_point_cloud(os.path.join(OUT, "coverage_maximum.ply"), pc)
    print(f"\nErgebnis in {OUT}")
    if robot is not None:
        robot.disconnect()


if __name__ == "__main__":
    main()
