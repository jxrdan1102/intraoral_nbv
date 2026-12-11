"""
luecken_phase.py — Phase 3: Löcher im Endmodell gezielt nachscannen (nach normalem Ende und Verdichtung)

Idee: Der Planer sucht Lücken nur in seiner Karte (offener Rand). Was dort nicht auffällt (winziges Randstück,
aufgegeben, von Filtern/Mindestgewicht aus dem Netz gefallen), fehlt trotzdem im Endmodell. Diese Phase sucht die
Löcher im NETZ selbst und scannt sie an. Sie braucht keine Referenz, nur das Netz aus den bisherigen Scans:

    1. Zwischennetz aus allen bisherigen Scans (gleiche Rekonstruktionseinstellungen wie das Endmodell)
    2. Randkanten des Netzes = Kanten, die nur zu EINEM Dreieck gehören (Lochränder und natürliche Ränder)
    3. Natürliche Ränder raus: Punkte am Weichgewebe und außerhalb des Mundraums (wie im Planer, oral_cavity)
    4. Zu kleine Randketten raus (LUECKEN_MIN_PUNKTE), Stellen, die schon LUECKEN_VERSUCHE-mal angescannt wurden, raus
    5. Kandidatenposen wie in der Verdichtung: Blick auf einen Randpunkt, Kameranormale aus der Karte (zeigt zur Luft),
       um höchstens DENSIFY_TILT_DEG gekippt; erst Fahrbarkeit + Überlappung (wie überall), dann Wahl nach Zahl der
       Lochrandpunkte im Messfeld minus Fahrkosten
    6. Scannen, Netz neu rechnen, wiederholen, bis nichts mehr geht (siehe Abbruchgründe)

Eingebunden ist die Phase in run_auto_scan.py (Option --luecken-max=N, 0 = aus = wie bisher). Die Logik steht nur hier.
Eigenes Verfahren (Lochsuche an Netzrändern + Blick senkrecht auf die Umgebung), keine Quelle; die Idee, nach
dem normalen Ende Restlücken gezielt zu schließen, ist üblich in der NBV-Literatur ("Hole filling"/Restlücken).
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import oral_cavity
from nbv_blind import _ckey

LUECKEN_MIN_PUNKTE = 8        # eine Randkette braucht so viele Netzpunkte (bei 0,4 mm Voxel ca. 3 mm Länge)
LUECKEN_VERSUCHE = 2          # so oft darf dieselbe Stelle (1-mm-Zelle) angescannt werden
LUECKEN_KANDIDATEN = 60       # so viele Zufallskandidaten pro Runde
LUECKEN_NORM = 40.0           # Randpunkte im Messfeld, ab denen die Wahl voll zählt


def _randpunkte(mesh):
    """Punkte (m) auf den Randkanten des Netzes + Kettennummer je Punkt (zusammenhängende Randkante = eine Kette)."""
    V = np.asarray(mesh.vertices)
    T = np.asarray(mesh.triangles)
    if len(T) == 0:
        return np.zeros((0, 3)), np.zeros(0, int)
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    E.sort(axis=1)
    uniq, cnt = np.unique(E, axis=0, return_counts=True)
    B = uniq[cnt == 1]                                  # Randkanten
    if len(B) == 0:
        return np.zeros((0, 3)), np.zeros(0, int)
    ids = np.unique(B)
    remap = -np.ones(len(V), np.int64)
    remap[ids] = np.arange(len(ids))
    g = coo_matrix((np.ones(len(B)), (remap[B[:, 0]], remap[B[:, 1]])), shape=(len(ids), len(ids)))
    _, lab = connected_components(g, directed=False)
    return V[ids], lab


def _luecken(planner, mesh):
    """Lochrandpunkte (m), ihre Normalen (zur Luft) und 1-mm-Zellschlüssel; natürliche Ränder und Winziges raus."""
    P, lab = _randpunkte(mesh)
    if len(P) == 0:
        return P, P, []
    kc = planner._known_cloud()
    if kc is None:
        return np.zeros((0, 3)), np.zeros((0, 3)), []
    keep = oral_cavity._tissue_sd(P) >= planner.TISSUE_BORDER_MM * 1e-3          # nicht am Weichgewebe
    if planner.USE_MOUTH_ROI:
        keep &= oral_cavity.inside_mouth(P)                                     # nicht außerhalb des Mundraums
    sizes = np.bincount(lab[keep], minlength=lab.max() + 1) if keep.any() else np.zeros(1, int)
    keep &= sizes[lab] >= LUECKEN_MIN_PUNKTE
    P = P[keep]
    if len(P) == 0:
        return P, P, []
    _, ni = cKDTree(kc[0]).query(P)                                              # Normale der nächsten Kartenpunkte
    N = kc[1][ni]
    vs = planner.tsdf_map.voxel_size
    keys = [tuple(v) for v in np.floor(P / vs).astype(np.int64).tolist()]
    ok = np.array([planner._gap_tries.get(k, 0) < LUECKEN_VERSUCHE for k in keys], bool)
    return P[ok], N[ok], [k for k, o in zip(keys, ok) if o]


def run_gap_phase(planner, make_mesh, max_scans):
    """Phase 3. make_mesh() -> Zwischennetz (Dreiecksnetz in m) mit den Einstellungen des Endmodells.
    Rückgabe: (Anzahl Zusatzscans, Begründung fürs Ende, Verlauf der Lochrandpunkte [vor, nach jedem Scan])."""
    from oral_cavity import find_reachable_view
    planner._gap_tries = {}
    if max_scans <= 0:
        return 0, "aus", []
    print(f"\n=== Lückenphase (Löcher im Netz nachscannen, höchstens {max_scans} Zusatzscans) ===")
    n_done, no_gain, why, hist = 0, 0, "", []
    P = N = K = None
    while n_done < max_scans:
        if P is None:
            P, N, K = _luecken(planner, make_mesh())
            hist.append(len(P))
        if len(P) == 0:
            why = "keine Löcher im Netz mehr (außer natürlichen Rändern und winzigen Stücken)"
            break
        n_before = len(P)
        scored = []
        for i in planner.rng.choice(len(P), size=min(LUECKEN_KANDIDATEN, len(P) * 4), replace=True):
            a = np.radians(planner.rng.uniform(0.0, planner.DENSIFY_TILT_DEG))
            t = np.cross(N[i], planner.rng.normal(size=3))
            t /= np.linalg.norm(t) + 1e-12
            view_n = np.cos(a) * N[i] + np.sin(a) * t
            cam = P[i] + view_n * planner.rng.uniform(*planner.DIST_RANGE)
            ok, cam, _ = find_reachable_view(cam.tolist(), P[i].tolist())
            if not ok:
                continue
            if any(np.linalg.norm(np.array(cam) - np.array(v)) < 0.003 for v in planner.scan_positions):
                continue
            tgt = P[i].tolist()
            overlap = float(planner._covered_grid(cam, tgt).mean())
            if planner.MIN_OVERLAP_MM2 and overlap * planner.scanner.FIELD_MM[0] * planner.scanner.FIELD_MM[1] < planner.MIN_OVERLAP_MM2:
                continue
            _, _, inv = planner.scanner.project(P, cam, tgt)
            n_in = int(inv.sum())
            if n_in == 0:
                continue
            pen, d_mm, ang = planner.motion_penalty(cam, tgt)
            scored.append((min(1.0, n_in / LUECKEN_NORM) - pen, cam, tgt, inv, (d_mm, ang, pen)))
        scored.sort(key=lambda x: -x[0])
        chosen = None
        for sc_, cam, tgt, inv, mot in scored[:planner.MAX_MOTION_CHECKS]:
            if planner.motion_validator is None or planner.motion_validator(cam, tgt):
                chosen = (cam, tgt, inv, mot)
                break
            planner.n_motion_rejected += 1
        if chosen is None:
            why = "kein fahrbarer Kandidat mit genug Überlappung für die verbleibenden Löcher"
            break
        cam, tgt, inv, mot = chosen
        for j in np.where(inv)[0]:
            planner._gap_tries[K[j]] = planner._gap_tries.get(K[j], 0) + 1
        planner._views[_ckey(cam)] = list(tgt)
        planner.last_motion = mot
        planner.motion_log.append(mot)
        planner._scan(cam, tgt, f"Lücke {n_done + 1}")
        n_done += 1
        P, N, K = _luecken(planner, make_mesh())
        hist.append(len(P))
        print(f"Lücke {n_done}: {int(inv.sum())} Lochrandpunkte im Messfeld, Lochrandpunkte insgesamt {n_before} -> {len(P)}")
        print("  " + planner.tsdf_map.last_report())
        no_gain = no_gain + 1 if len(P) >= n_before else 0
        if no_gain >= 3:
            why = "drei Zusatzscans hintereinander ohne weniger Lochrandpunkte"
            break
    else:
        why = f"Höchstzahl {max_scans} Zusatzscans erreicht"
    print(f"Lückenphase fertig: {n_done} Zusatzscans ({why})")
    return n_done, why, hist