"""
nbv_blind.py — Baseline-NBV ohne Ground-Truth-Wissen über den Kiefer, vollautomatisch bis zum Ende

Vorgehen:
  • Startroute:   kalibrierte Startpose(n) aus einer groben Region (kein Mesh-Wissen)
  • Kandidaten:   nur aus der BISHER REKONSTRUIERTEN Oberfläche, bevorzugt an deren offenem Rand
                  (Frontier), Normalen aus der Punktwolke geschätzt
  • Bewertung:    Vorhersage am aktuellen Modell (Projektion der bekannten Punkte ins Messfeld des
                  Scanners: wie viel ist noch unbekannt?) – es wird NICHT am echten Mesh simuliert
  • ICP-Betrieb:  Kandidaten brauchen Mindestüberlappung mit der Karte (MIN_OVERLAP_MM2)
  • Ende:         check_complete() entscheidet automatisch, wann fertig gescannt ist:
        1. kein offener Rand mehr im Mundinnenraum. Ein Rand zählt NICHT als offen, wenn
             – dahinter Weichgewebe beginnt (Zahnfleisch läuft ins Gewebe aus),
             – er außerhalb des Mundinnenraums liegt (automatische ROI aus dem Anatomiemodell),
             – er schon FAIL_LIMIT-mal gezielt gescannt wurde, ohne sich zu schließen (verdeckt),
             – für ihn in UNREACH_LIMIT Runden keine einzige kollisionsfreie Pose gefunden wurde,
             – das Randstück winzig ist (< FRONTIER_MIN_CLUSTER Punkte);
        2. oder: weniger als GROWTH_MIN neue Fläche pro Scan in GROWTH_WINDOW Scans hintereinander;
        3. oder: offener Rand ist noch da, aber keine gültige Pose (erreichbar + Überlappung) sieht ihn,
           bzw. kein fahrbarer Kandidat mit Informationsgewinn mehr;  4. oder: Budget MAX_SCANS.
Ground Truth wird nur für die Scan-Ausführung (= der echte Scanner) benutzt; das Anatomiemodell
(oral_cavity) für Kollisionsprüfung, Mundinnenraum und Ränder am Gewebe.

Quellen (Details und Literaturverzeichnis: QUELLEN.md):
  • Offener Rand (Frontier) als Ziel:  angelehnt an Yamauchi 1997 (frontier-based exploration)
  • Gewichteter Score, Fahrkosten:     angelehnt an Naazare et al. 2022
  • Mindestüberlappung:                angelehnt an Pito 1999 (Überlappung für die Registrierung)
  • Verdichtungsphase:                 angelehnt an Khalfaoui et al. 2013 (gut/kaum sichtbar), Pito 1999
  • Der Basisplaner als Ganzes ist eine eigene Kombination dieser Bausteine, kein Nachbau eines Papers.
"""

import time
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.ndimage import binary_dilation
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components



def _vkey(vox):
    """Voxel-Indizes (N,3) int -> eindeutige int64-Schlüssel."""
    v = np.asarray(vox, dtype=np.int64) + (1 << 20)
    return (v[:, 0] << 42) | (v[:, 1] << 21) | v[:, 2]


def _ckey(cam):
    return tuple(np.round(np.asarray(cam, dtype=np.float64), 6))


class BlindNBVPlanner:
    # ── Kandidaten / Bewertung ────────────────────────────────────────────────
    GRID            = (32, 32)     # Zellen des Vorhersage-Bilds (Omnicam: quadratisches Messfeld)
    GRID_DILATE     = 1            # bekannte Zellen um n Zellen aufweiten (Punktwolke ist lückig)
    FRONTIER_FRAC   = 0.7          # Anteil der Kandidaten vom offenen Rand
    FRONTIER_SHIFT  = (-0.006, 0.003)  # Ziel relativ zum Rand verschieben: bis 6 mm ins Bekannte, 3 mm ins Unbekannte
    RIM_VIEW_TILT_DEG = 75.0       # Randkandidaten: Blick bis so weit von der Normalen Richtung Unbekanntes gedreht
    DIST_RANGE      = (0.004, 0.012)   # Fenster <-> Oberfläche (Omnicam misst 0–15 mm vor dem Fenster)
    NORMAL_RADIUS   = 0.004
    KNN             = 12

    # ── ICP-Betrieb ───────────────────────────────────────────────────────────
    MIN_OVERLAP_MM2 = 40.0         # so viel schon bekannte Fläche (mm²) muss im Messfeld liegen, damit ICP anlegen kann
                                   # (Anteil am ganzen 16x16-mm-Feld wäre irreführend: ein Großteil des Felds ist Luft)
    START_SCANS     = 2            # feste, kalibrierte Startposen (je Kiefer eine); danach nur überlappende Scans
    START_POSES     = None         # optional [(cam, tgt), ...] in Metern; None = automatisch aus der ROI
    START_MIN_POINTS = 3000        # Startpose gilt erst, wenn die Probe-Aufnahme so viele Punkte liefert

    RIM_WEIGHT      = 0.7          # Score = RIM_WEIGHT * (offener Rand im Messfeld) + Rest * (unbekannter Anteil)
    RIM_NORM        = 40           # so viele offene Randpunkte (~mm Rand) im Messfeld gelten als "voll"
    REQUIRE_RIM_VIEW = True        # fertig, wenn keine gültige Pose mehr offenen Rand im Messfeld hat
    RETRY_CANDIDATES = 300         # vorher noch einmal mit so vielen zusätzlichen Kandidaten suchen

    MAX_MOTION_CHECKS = 25         # so viele beste Kandidaten werden höchstens auf Fahrbarkeit geprüft

    # ── Fahrkosten in der Reihenfolge ─────────────────────────────────────────
    # Abzug vom Score für lange Fahrten ab der aktuellen Scannerpose (geschätzt, ohne Roboter-Planung):
    #   Abzug = MOTION_PENALTY * (Weg der Fenstermitte / MOTION_REF_MM + Drehung des Handstücks / MOTION_REF_DEG)
    # z. B. 0,1: 50 mm Weg kosten 0,1, eine Drehung um 180° kostet 0,2. 0 = aus.
    # Wirkt nur auf die REIHENFOLGE der Kandidaten; Stopp-Regeln und Mindest-Gewinn nutzen den Score ohne Abzug.
    MOTION_PENALTY  = 0.1
    MOTION_REF_MM   = 50.0
    MOTION_REF_DEG  = 90.0

    # ── Automatisches Ende ────────────────────────────────────────────────────
    FRONTIER_MIN_SCORE   = 0.35    # ab hier gilt ein Punkt als Rand (einseitige Nachbarschaft, 0..~0.65)
    FRONTIER_CLUSTER_MM  = 2.5     # Randpunkte näher als das gehören zum selben Randstück
    # Mindestgröße eines Randstücks (Randpunkte à 1 mm). Kleinere Stücke werden ignoriert (Rauschen, winzige Lücken).
    # Früher 12. Auf 6 gesenkt, weil im Coverage-Lauf (Maximum-Suche gegen den Planer) etwa 4 % der Fläche durch
    # "Randstück zu klein" liegen blieben. Gemessen wurde 4 (Abdeckung 87,4 -> 89,1 %, aber Modellfehler 0,10 -> 0,14 mm:
    # winzige Randstücke kosten Scans an schrägen Stellen). 6 ist ein NICHT gemessener Kompromiss dazwischen.
    # Einstellbar: run_auto_scan.py --min-randstueck=N
    FRONTIER_MIN_CLUSTER = 6
    PROBE_MM             = 2.0     # so weit hinter dem Rand wird nachgesehen, was dort liegt
    TISSUE_BORDER_MM     = -0.3    # Probe mindestens 0,3 mm IM Gewebe -> Rand endet am Gewebe (Zahnfleisch läuft dort hinein)
    FAIL_LIMIT           = 3       # Randstellen, die so oft gezielt gescannt wurden ohne sich zu schließen -> aufgeben
    FAIL_RADIUS_MM       = 5.0     # als "gezielt" gilt eine Randstelle so nah am Ziel des Scans
    FAIL_MERGE_MM        = 2.0     # Fehlschläge in diesem Umkreis zählen für dieselbe Randstelle
    STILL_RIM_MM         = 1.5     # Rand gilt als "noch da", wenn nach dem Scan im Umkreis noch Randpunkte liegen
    UNREACH_MIN_TRIES    = 5       # Randstück: so viele Kandidaten in einer Runde und KEINER erreichbar ...
    UNREACH_LIMIT        = 3       # ... in so vielen Runden -> Randstück gilt als unerreichbar
    # Zusatzversuche, bevor ein Randstück als unerreichbar zählt. 150 statt 40 hat im Test nichts verändert: das
    # Problem liegt bei Zielpunkt und Blickrichtung der Kandidaten, nicht an der Zahl der Versuche.
    UNREACH_EXTRA        = 40
    GROWTH_MIN           = 0.002   # < 0,2 % neue Fläche pro Scan ...
    GROWTH_WINDOW        = 10      # ... so viele Scans hintereinander -> fertig (Notbremse, nur wenn noch Rand offen)
    MAX_SCANS            = 150     # Budget (Sicherung); ein Omnicam-Messfeld ist nur ~16 x 16 mm
    USE_MOUTH_ROI        = True    # Rand nur im Mundinnenraum zählen (aus dem Anatomiemodell)

    # ── Verdichtungsphase (optional, Standard aus) ────────────────────────────
    # Nach dem normalen Ende: Stellen nachscannen, die bisher nur schräg gesehen wurden (flacher Einfall -> ungenau,
    # dort sind die Fransen im Endmodell am wahrscheinlichsten). Die Karte merkt sich je Voxel den BESTEN Einfallswinkel.
    DENSIFY_MIN_COS  = 0.0         # > 0: Voxel, deren bester Einfallswinkel flacher ist (cos kleiner), gelten als "dünn" (0 = Phase aus)
    DENSIFY_MAX      = 40          # höchstens so viele Zusatzscans
    DENSIFY_CANDS    = 80          # Kandidaten pro Runde
    DENSIFY_TILT_DEG = 20.0        # Blick höchstens so weit von der Flächennormalen weg (steiler = besserer Einfall)
    DENSIFY_TRIES    = 2           # so oft wird eine dünne Stelle höchstens gezielt angefahren
    DENSIFY_NORM     = 200         # so viele dünne Punkte im Messfeld gelten als "voll" (Score 1)

    KARTE = "voxel"     # Quelle der bekannten Fläche: voxel (Messpunkte, Standard) | belegung | tsdf (belegte Zellen der Karte,
                        # Logik des Planers bleibt gleich; Karten siehe occupancy_map.py / tsdf_belegung.py)

    def __init__(self, scene, scanner, tsdf_map, seed=None):
        self.scene = scene              # nur bbox_min/max werden benutzt (grobe Region für die Startposen)
        self.scanner = scanner
        self.tsdf_map = tsdf_map
        self.bbox_min, self.bbox_max = scene.bbox_min, scene.bbox_max
        self._kmap = None
        if self.KARTE in ("belegung", "tsdf"):
            from occupancy_map import OccupancyMap
            from tsdf_belegung import TSDFBelegung
            self._kmap = (TSDFBelegung if self.KARTE == "tsdf" else OccupancyMap)(scanner, scene.bbox_min, scene.bbox_max)
            tsdf_map.volume = self._kmap              # die Registrierung trägt jeden angenommenen Scan auch hier ein
        self.scan_positions = []        # ausgeführte Scans (Fenstermitte, m)
        self.scan_poses = []            # (Fenstermitte, Ziel) in m je ausgeführtem Scan (für tools/coverage_analysis.py)
        self.timing = []
        self.rng = np.random.default_rng(seed)   # Zufall der Kandidaten; mit seed reproduzierbar (Auto-Run --seed)
        self._kc_key = None
        self._kc = None
        # optional (Roboter, ur5e_robot.py): motion_validator(cam, tgt) -> bool prüft die komplette Fahrt zur
        # Pose (Handstück gegen Gewebe/Zähne, IK des UR5e); motion_executor(cam, tgt, name) fährt sie.
        # Gesetzt von run_auto_scan.py und open3d_nbv_vis.py.
        self.motion_validator = None
        self.motion_executor = None
        self.n_motion_rejected = 0     # gute Kandidaten, die wegen der Fahrt verworfen wurden
        self.last_overlap = 0.0
        self.last_rim = 0.0
        self.last_motion = (0.0, 0.0, 0.0)    # gewählter Kandidat: geschätzter Weg (mm), Drehung (°), Abzug
        self.motion_log = []
        self._views = {}               # ausgegebene Posen: cam -> tgt (um ausgeführte Scans zuzuordnen)
        # Fehlschläge als Orte (nicht als einzelne Voxel – der Rand verschiebt sich durch Registrierrauschen
        # um ein Voxel hin und her): Position + Nummer des Scans bzw. der Kandidatenrunde
        self._fail_pts, self._fail_ids = [], []          # gezielt gescannt, Rand blieb offen
        self._unr_pts, self._unr_ids = [], []            # kein einziger erreichbarer Kandidat
        self._round = 0
        self._prev_open = None         # (Schlüssel, Proben) der offenen Randpunkte beim letzten Stand
        self._nv_count = 0             # bis hierhin sind ausgeführte Scans ausgewertet
        self._n_seen_scans = 0
        self._known_hist = []          # bekannte Voxel nach jedem ausgeführten Scan
        self.frontier_stats = {}
        self.stop_reason = ""
        self.n_densify = 0              # Zusatzscans der Verdichtungsphase
        self._dens_tries = {}           # Voxelschlüssel -> Versuche

    # ── Startroute: nur Region-of-Interest, kein Mesh ─────────────────────────

    def get_fixed_route(self):
        from oral_cavity import is_reachable
        lo, hi = np.asarray(self.bbox_min), np.asarray(self.bbox_max)
        c = (lo + hi) / 2
        ext = hi - lo
        if self.START_POSES:
            route = [(list(cm), list(t), f"Start-{i+1}") for i, (cm, t) in enumerate(self.START_POSES)]
        else:
            # xy-Positionen über der ROI: Mitte-vorne, links, rechts, hinten-links, hinten-rechts
            xy = [("vorne",         c[0],                 lo[1] + 0.25 * ext[1]),
                  ("links",         lo[0] + 0.2 * ext[0], c[1]),
                  ("rechts",        hi[0] - 0.2 * ext[0], c[1]),
                  ("hinten-links",  lo[0] + 0.3 * ext[0], hi[1] - 0.15 * ext[1]),
                  ("hinten-rechts", hi[0] - 0.3 * ext[0], hi[1] - 0.15 * ext[1])]
            # wie beim Einrichten: Pose so lange in der Höhe verschieben, bis der Scanner Zähne sieht
            # (Probe-Aufnahme, wird nicht ins Modell übernommen)
            # Je Kiefer werden mehrere mögliche Startposen gesammelt (verschiedene Stellen über der ROI).
            # In die Route kommt die erste; die anderen sind Ersatz, falls der Roboter sie nicht anfahren
            # kann (start_alternatives()).
            route = []
            self._start_alts = {}
            import oral_cavity
            dirs = (("oben", +1.0), ("unten", -1.0)) if oral_cavity.SCAN_BOTH_JAWS else (("oben", +1.0),)
            for dirname, dz in dirs:
                found = []
                for name, x, y in xy:
                    for off in np.arange(0.0, 0.0245, 0.002):
                        cam = np.array([x, y, c[2] + dz * off])
                        tgt = cam + np.array([0.0, 0.0, dz * 0.008])
                        if not is_reachable(cam.tolist(), tgt.tolist())[0]:
                            continue
                        pts, _, _, _ = self.scanner.scan(cam.tolist(), tgt.tolist())
                        if len(pts) >= self.START_MIN_POINTS:
                            found.append((cam.tolist(), tgt.tolist(), f"{name}-{dirname}"))
                            break                    # pro xy-Stelle eine Höhe reicht
                if found:
                    route.append(found[0])
                    self._start_alts[found[0][2]] = found[1:]
                else:
                    print(f"  WARNUNG: keine erreichbare Startpose für den Kiefer '{dirname}' – dieser Kiefer kann "
                          f"nur über Überlappung vom anderen aus erreicht werden")
            if not route:
                print("  Startroute: keine erreichbare Übersichtspose")
            if self.START_SCANS:
                route = route[:self.START_SCANS]
        alts = [a for v in getattr(self, "_start_alts", {}).values() for a in v]
        for cm, t, _ in route + alts:
            self._views[_ckey(cm)] = list(t)
        if hasattr(self.tsdf_map, "calibrated_centers"):   # Startposen gelten als kalibriert (exakt)
            self.tsdf_map.calibrated_centers = [self.scanner.center_pos(cm, t) for cm, t, _ in route + alts]
        return route

    def start_alternatives(self, name):
        """Ersatz-Startposen für dieselbe Kieferhälfte (falls die Route-Pose nicht anfahrbar ist)."""
        return list(getattr(self, "_start_alts", {}).get(name, []))

    # ── Bekannte Oberfläche + Frontier ────────────────────────────────────────

    def _known_cloud(self):
        """(pts, normals, frontier_score, away_dir, open_mask) der bisher rekonstruierten Oberfläche."""
        key = (self.tsdf_map.scan_count, len(self.scan_positions), getattr(self.tsdf_map, "map_version", 0))
        if self._kc_key == key:
            return self._kc

        vs = self.tsdf_map.voxel_size
        vox = self._known_voxels()
        self._record_growth(len(vox))
        if len(vox) < 30:
            self._kc_key, self._kc = key, None
            return None
        pts = (vox + 0.5) * vs

        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=self.NORMAL_RADIUS, max_nn=30))
        nrm = np.asarray(pcd.normals).copy()

        # Normalen zum Scanner hin ausrichten (nächste bisherige Kameraposition)
        if self.scan_positions:
            cams = np.asarray(self.scan_positions, dtype=np.float64)
            _, ci = cKDTree(cams).query(pts)
            flip = np.einsum("ij,ij->i", nrm, cams[ci] - pts) < 0
            nrm[flip] *= -1

        # Frontier: Nachbarschaft ist einseitig -> Punkt liegt am Rand des bekannten Bereichs
        tree = cKDTree(pts)
        k = min(self.KNN, len(pts))
        dist, idx = tree.query(pts, k=k)
        off = pts[idx[:, 1:]] - pts[:, None, :]
        mean_off = off.mean(axis=1)
        tang = mean_off - np.einsum("ij,ij->i", mean_off, nrm)[:, None] * nrm
        tn = np.linalg.norm(tang, axis=1)
        fscore = tn / (dist[:, 1:].mean(axis=1) + 1e-9)
        away = -tang / (tn[:, None] + 1e-12)          # vom bekannten Bereich weg = Richtung Unbekanntes

        open_mask, keys, probes = self._classify_frontier(pts, vox, fscore, away)
        self._kc_key, self._kc = key, (pts, nrm, fscore, away, open_mask)
        self._prev_open = (keys[open_mask], probes[open_mask], pts[open_mask])
        self._open_probes = probes[open_mask]
        return self._kc

    def _known_voxels(self):
        """(N,3) ganzzahlige 1-mm-Voxel der bekannten Fläche: Messpunkte (Standard) oder belegte Zellen der Karte."""
        if self._kmap is None:
            return np.array(list(self.tsdf_map.known_voxels), dtype=np.int64).reshape(-1, 3)
        from occupancy_map import OCCUPIED
        cells = np.where(self._kmap.codes() == OCCUPIED)[0]
        ijk = np.column_stack(np.unravel_index(cells, self._kmap.shape))
        return (ijk + np.round(self._kmap.origin / self._kmap.VOXEL).astype(np.int64)).astype(np.int64)

    def _record_growth(self, n_known):
        n = len(self.scan_positions)
        while self._n_seen_scans < n:              # pro neu ausgeführtem Scan einen Eintrag
            self._known_hist.append(n_known)
            self._n_seen_scans += 1

    def _pop_new_views(self):
        """Seit dem letzten Aufruf ausgeführte Scans als [(cam, tgt)]."""
        out = []
        while self._nv_count < len(self.scan_positions):
            cam = self.scan_positions[self._nv_count]
            tgt = self._views.get(_ckey(cam))
            if tgt is not None:
                out.append((cam, tgt))
            self._nv_count += 1
        return out

    def _event_count(self, P, ev_pts, ev_ids):
        """Für jeden Punkt: Anzahl verschiedener Ereignisse (Scans/Runden) im Umkreis FAIL_MERGE_MM."""
        out = np.zeros(len(P), int)
        if not ev_pts or len(P) == 0:
            return out
        E = np.vstack(ev_pts)
        I = np.concatenate(ev_ids)
        for j, nb in enumerate(cKDTree(E).query_ball_point(P, self.FAIL_MERGE_MM * 1e-3)):
            if nb:
                out[j] = len(set(I[nb].tolist()))
        return out

    def _classify_frontier(self, pts, vox, fscore, away):
        """Offene Randpunkte bestimmen (siehe Modul-Doku) und gescheiterte Stellen zählen."""
        import oral_cavity
        front = fscore >= self.FRONTIER_MIN_SCORE
        keys = _vkey(vox)
        probes = pts + away * (self.PROBE_MM * 1e-3)

        # gescheiterte Stellen: offene Randpunkte des letzten Stands, die im Messfeld der seitdem
        # ausgeführten Scans lagen und immer noch Rand sind
        new_views = self._pop_new_views()
        if self._prev_open is not None and new_views:
            prev_keys, prev_probes, prev_pts = self._prev_open
            in_view = np.zeros(len(prev_keys), bool)
            for cam, tgt in new_views:
                # nur Randstellen, auf die der Scan auch gezielt hat (nah am Ziel) und die im Messfeld lagen
                near = np.linalg.norm(prev_probes - np.asarray(tgt), axis=1) < self.FAIL_RADIUS_MM * 1e-3
                if near.any():
                    _, _, ok = self.scanner.project(prev_probes[near], cam, tgt)
                    in_view[np.where(near)[0][ok]] = True
            # Randstellen, die nach dem gezielten Scan immer noch Rand sind -> Fehlschlag an diesem Ort
            # (räumlich: der Rand verschiebt sich durch Registrierrauschen um ~1 Voxel)
            if front.any():
                dmin, _ = cKDTree(pts[front]).query(prev_pts)
                still = dmin < self.STILL_RIM_MM * 1e-3
            else:
                still = np.zeros(len(prev_pts), bool)
            sel = in_view & still
            if sel.any():
                self._fail_pts.append(prev_probes[sel])
                self._fail_ids.append(np.full(int(sel.sum()), len(self.scan_positions)))

        idx = np.where(front)[0]
        n_failed = n_unreach = 0
        tissue = np.zeros(len(pts), bool)
        outside = np.zeros(len(pts), bool)
        exhausted = np.zeros(len(pts), bool)
        f_arr = np.zeros(len(pts), bool)
        u_arr = np.zeros(len(pts), bool)
        if len(idx):
            sd = oral_cavity._tissue_sd(probes[idx])
            tissue[idx] = sd < self.TISSUE_BORDER_MM * 1e-3
            rest = idx[~tissue[idx]]
            if self.USE_MOUTH_ROI and len(rest):
                outside[rest] = ~oral_cavity.inside_mouth(probes[rest])
            f_ex = self._event_count(probes[idx], self._fail_pts, self._fail_ids) >= self.FAIL_LIMIT
            u_ex = self._event_count(probes[idx], self._unr_pts, self._unr_ids) >= self.UNREACH_LIMIT
            exhausted[idx] = f_ex | u_ex
            f_arr[idx], u_arr[idx] = f_ex, u_ex
            n_failed, n_unreach = int((f_ex & ~tissue[idx]).sum()), int((u_ex & ~f_ex & ~tissue[idx]).sum())
        open_ = front & ~tissue & ~outside & ~exhausted

        # winzige Randstücke ignorieren
        sig = np.zeros(len(pts), bool)
        n_clusters = 0
        oi = np.where(open_)[0]
        if len(oi):
            pairs = cKDTree(pts[oi]).query_pairs(self.FRONTIER_CLUSTER_MM * 1e-3, output_type="ndarray")
            g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(oi), len(oi)))
            nc, lab = connected_components(g, directed=False)
            sizes = np.bincount(lab, minlength=nc)
            sig[oi[sizes[lab] >= self.FRONTIER_MIN_CLUSTER]] = True
            self._cluster_of = dict(zip(keys[oi].tolist(), lab.tolist()))
            self._cluster_keys = {}
            for kk, lb in self._cluster_of.items():
                self._cluster_keys.setdefault(lb, []).append(kk)
            n_clusters = int((sizes >= self.FRONTIER_MIN_CLUSTER).sum())

        self._last_class = dict(pts=pts, front=front, tissue=tissue, outside=outside, f_ex=f_arr, u_ex=u_arr, sig=sig)
        self._keys_now = keys
        self.frontier_stats = dict(
            known=len(pts), frontier=int(front.sum()), open=int(sig.sum()), clusters=n_clusters,
            tissue=int((front & tissue).sum()), outside=int((front & outside).sum()),
            exhausted=int((front & exhausted & ~tissue).sum()), failed=n_failed, unreachable=n_unreach)
        return sig, keys, probes

    # ── Automatisches Ende ────────────────────────────────────────────────────

    def check_complete(self):
        """(fertig?, Begründung). Nutzt nur die eigene Karte, keine Ground Truth."""
        n = len(self.scan_positions)
        if n >= self.MAX_SCANS:
            return True, f"Budget erreicht ({n} Scans)"
        kc = self._known_cloud()
        if kc is None:
            return False, "noch keine Karte"
        st = self.frontier_stats
        if st["clusters"] == 0:
            return True, (f"kein offener Rand mehr im Mundinnenraum (Randpunkte: {st['tissue']} am Gewebe, "
                          f"{st['outside']} außerhalb, {st['failed']} aufgegeben, {st['unreachable']} unerreichbar)")
        h = self._known_hist
        if self.GROWTH_MIN > 0 and len(h) > self.GROWTH_WINDOW:
            rel = [(h[i] - h[i - 1]) / max(h[i - 1], 1) for i in range(len(h) - self.GROWTH_WINDOW, len(h))]
            if all(r < self.GROWTH_MIN for r in rel):
                return True, (f"weniger als {self.GROWTH_MIN*100:.1f} % neue Fläche in den letzten "
                              f"{self.GROWTH_WINDOW} Scans (noch {st['clusters']} offene Randstücke)")
        return False, ""

    FINAL_LABELS = {0: "kein Randpunkt", 1: "Rand am Gewebe", 2: "Rand außerhalb Mund-ROI", 3: "aufgegeben",
                    4: "als unerreichbar gewertet", 5: "Randstück zu klein", 6: "noch offener Rand"}

    def final_state_labels(self):
        """(Punkte der bekannten Karte in m, Etikett je Punkt) im aktuellen Stand – für tools/coverage_analysis.py.
        Etiketten siehe FINAL_LABELS; Vorrang wie in _classify_frontier (Gewebe > außerhalb > aufgegeben > unerreichbar)."""
        if self._known_cloud() is None or not hasattr(self, "_last_class"):
            return None
        c = self._last_class
        lab = np.zeros(len(c["pts"]), np.int8)
        lab[c["front"]] = 5
        lab[c["front"] & c["sig"]] = 6
        lab[c["front"] & c["u_ex"]] = 4
        lab[c["front"] & c["f_ex"]] = 3
        lab[c["front"] & c["outside"]] = 2
        lab[c["front"] & c["tissue"]] = 1
        return c["pts"], lab

    # ── Kandidaten ────────────────────────────────────────────────────────────

    def _front_target(self, p, n, away, pts):
        """Ziel und Blickrichtung (Richtung Kamera) für einen Kandidaten am offenen Rand.
        Basisplaner: Ziel zufällig um FRONTIER_SHIFT verschoben, Blick zufällig von der Normalen Richtung
        Unbekanntes gedreht. Unterklassen (nbv_randvorhersage.py) überschreiben das."""
        rng = self.rng
        p = p + away * rng.uniform(*self.FRONTIER_SHIFT)
        # "um die Ecke schauen": hinter einem Rand knickt die Oberfläche oft ab (Kante eines
        # Zahns) -> Blickrichtung zufällig von der Normalen Richtung Unbekanntes drehen
        a = np.radians(rng.uniform(0.0, self.RIM_VIEW_TILT_DEG))
        view_n = np.cos(a) * n + np.sin(a) * away
        view_n /= np.linalg.norm(view_n) + 1e-12
        return p, view_n

    def generate_candidates(self, n=100):
        from oral_cavity import find_reachable_view
        kc = self._known_cloud()
        if kc is None:
            print("  [Blind] noch keine Karte -> Kandidaten aus Startroute")
            return [(c, t) for c, t, _ in self.get_fixed_route()]
        pts, nrm, fscore, away, open_ = kc
        rng = self.rng

        front_idx = np.where(open_)[0]
        if len(front_idx) == 0:                       # kein offener Rand: stärkste Randpunkte
            front_idx = np.argsort(-fscore)[:max(50, len(pts) // 10)]
        n_front = int(n * self.FRONTIER_FRAC)
        f_idx = rng.choice(front_idx, size=n_front, replace=True)
        r_idx = rng.choice(len(pts), size=n - n_front, replace=True)

        cands, blocked = [], 0
        tries, okc = {}, {}                           # je Randstück: Versuche / erreichbare Kandidaten
        cl_of = getattr(self, "_cluster_of", {})

        def make(i, kind):
            p = pts[i].copy()
            view_n = nrm[i]
            if kind == "front":
                p, view_n = self._front_target(p, nrm[i], away[i], pts)
            tgt = p
            cam = p + view_n * rng.uniform(*self.DIST_RANGE)
            ok, cam, _ = find_reachable_view(cam.tolist(), tgt.tolist())
            return ok, cam, tgt

        for kind, idxs in (("front", f_idx), ("rand", r_idx)):
            for i in idxs:
                ok, cam, tgt = make(i, kind)
                if kind == "front" and open_[i]:
                    lb = cl_of.get(int(self._keys_now[i]))
                    if lb is not None:
                        tries[lb] = tries.get(lb, 0) + 1
                        okc[lb] = okc.get(lb, 0) + int(ok)
                if ok:
                    cands.append((cam, tgt.tolist()))
                else:
                    blocked += 1
        self._round += 1
        for lb, nt in tries.items():                  # Randstück ohne einen einzigen erreichbaren Kandidaten
            if nt >= self.UNREACH_MIN_TRIES and okc.get(lb, 0) == 0:
                ks = set(self._cluster_keys.get(lb, []))
                m = np.array([k in ks for k in self._keys_now.tolist()], bool) & open_
                if m.any():
                    # letzte Chance: gezielt viele Versuche genau an diesem Randstück. Nur wenn auch
                    # die scheitern, gilt es als unerreichbar (5 Zufallsversuche reichen dafür nicht).
                    found = False
                    for i in rng.choice(np.where(m)[0], size=self.UNREACH_EXTRA, replace=True):
                        ok, cam, tgt = make(int(i), "front")
                        if ok:
                            cands.append((cam, tgt.tolist()))
                            found = True
                            break
                    if found:
                        continue
                    self._unr_pts.append(pts[m] + away[m] * (self.PROBE_MM * 1e-3))
                    self._unr_ids.append(np.full(int(m.sum()), self._round))
        if blocked:
            print(f"  [{blocked}/{n} Kandidaten durch Mundraum-Constraints gefiltert]")
        return cands

    # ── Auswahl: beste Kandidaten, die auch wirklich fahrbar sind ─────────────

    def motion_estimate(self, cam_pos, target_pos):
        """Geschätzte Fahrt von der letzten Scanpose zur Kandidatenpose: (Weg der Fenstermitte in mm,
        Drehung des Handstücks in °). Billig – ohne Roboter-Planung; die Ausrichtung kommt wie beim Roboter
        aus oral_cavity.scanner_pose."""
        if not self.scan_positions:
            return 0.0, 0.0
        from oral_cavity import scanner_pose
        c0 = np.asarray(self.scan_positions[-1], dtype=np.float64)
        d_mm = float(np.linalg.norm(np.asarray(cam_pos, dtype=np.float64) - c0) * 1e3)
        t0 = self._views.get(_ckey(c0))
        if t0 is None:
            return d_mm, 0.0
        R0, _ = scanner_pose(c0.tolist(), list(t0))
        R1, _ = scanner_pose(list(cam_pos), list(target_pos))
        if R0 is None or R1 is None:
            return d_mm, 0.0
        ang = float(np.degrees(np.arccos(np.clip((np.trace(R0.T @ R1) - 1.0) / 2.0, -1.0, 1.0))))
        return d_mm, ang

    def motion_penalty(self, cam_pos, target_pos):
        """(Abzug, Weg mm, Drehung °) für die Reihenfolge der Kandidaten."""
        if not self.MOTION_PENALTY:
            return 0.0, 0.0, 0.0
        d_mm, ang = self.motion_estimate(cam_pos, target_pos)
        return self.MOTION_PENALTY * (d_mm / self.MOTION_REF_MM + ang / self.MOTION_REF_DEG), d_mm, ang

    def _rank(self, scored):
        """Reihenfolge der bewerteten Kandidaten (Eintrag: Score, cam, tgt, Rand, Score-Fahrkosten, Fahrt).
        Basisplaner: nach Score minus Fahrkosten. Unterklassen (nbv_lookahead.py) überschreiben das."""
        scored.sort(key=lambda x: -x[4])
        return scored

    def select_nbv(self, candidates, _retry=False):
        from oral_cavity import find_reachable_view
        scored = []
        for cam_pos, target_pos in candidates:
            if any(np.linalg.norm(np.array(cam_pos) - np.array(v)) < 0.003 for v in self.scan_positions):
                continue
            ok, cam_pos, _ = find_reachable_view(cam_pos, target_pos)
            if not ok:
                continue
            s, _, _ = self.score_candidate(cam_pos, target_pos)
            if s > 0:
                pen, d_mm, ang = self.motion_penalty(cam_pos, target_pos)
                scored.append((s, cam_pos, target_pos, self.last_rim, s - pen, (d_mm, ang, pen)))
        scored = self._rank(scored)                          # Reihenfolge: Score minus Fahrkosten
        print(f"Bewerte {len(candidates)} Kandidaten, {len(scored)} gültig...")
        # Es gibt noch offenen Rand, aber keine gültige Pose sieht ihn -> der Rest ist von hier aus nicht scanbar
        if (self.REQUIRE_RIM_VIEW and self.frontier_stats.get("clusters", 0) > 0
                and scored and max(x[3] for x in scored) <= 0):
            if not _retry:                           # bevor aufgegeben wird: noch einmal mit mehr Kandidaten
                print(f"  keine gültige Pose sieht offenen Rand – zweiter Versuch mit {self.RETRY_CANDIDATES} Kandidaten")
                return self.select_nbv(candidates + self.generate_candidates(self.RETRY_CANDIDATES), _retry=True)
            self.stop_reason = (f"{self.frontier_stats['clusters']} offene Randstücke, aber keine gültige Pose "
                                f"(erreichbar + genug Überlappung) sieht sie")
            return None, None, -1, None

        rejected = 0
        for s, cam_pos, target_pos, _, _, mot in scored[:self.MAX_MOTION_CHECKS]:
            if self.motion_validator is None or self.motion_validator(cam_pos, target_pos):
                if rejected:
                    print(f"  [{rejected} bessere Kandidaten wegen Fahrweg/IK/Gewebe verworfen]")
                self.score_candidate(cam_pos, target_pos)      # setzt last_overlap für den gewählten Kandidaten
                self._views[_ckey(cam_pos)] = list(target_pos)
                self.last_motion = mot
                self.motion_log.append(mot)
                return cam_pos, target_pos, s, None
            rejected += 1
            self.n_motion_rejected += 1
        if rejected:
            print(f"  [alle {rejected} geprüften Kandidaten wegen Fahrweg/IK/Gewebe verworfen]")
        return None, None, -1, None

    # ── Bewertung am Modell (nicht am echten Mesh) ────────────────────────────

    def _covered_grid(self, cam_pos, target_pos):
        """Raster (GRID) über das Messfeld des Kandidaten: True = laut Karte bereits bekannte Oberfläche."""
        gx, gy = self.GRID
        covered = np.zeros((gy, gx), dtype=bool)
        kc = self._known_cloud()
        if kc is None:
            return covered
        sc = self.scanner
        u, v, ok = sc.project(kc[0], cam_pos, target_pos)
        if ok.any():
            cu = ((u[ok] + 0.5) / sc.img_width * gx).astype(int)
            cv = ((v[ok] + 0.5) / sc.img_height * gy).astype(int)
            covered[np.clip(cv, 0, gy - 1), np.clip(cu, 0, gx - 1)] = True
            if self.GRID_DILATE:
                covered = binary_dilation(covered, iterations=self.GRID_DILATE)
        return covered

    def predict_overlap(self, cam_pos, target_pos):
        """Anteil des Messfelds, der schon bekannte Oberfläche zeigt (0..1) = Überlappung mit der Karte."""
        return float(self._covered_grid(cam_pos, target_pos).mean())

    def score_candidate(self, cam_pos, target_pos):
        """Erwarteter Gewinn (0..1), nur aus der eigenen Karte:
          • wie viel OFFENER Rand (nicht am Gewebe, nicht aufgegeben, im Mundinnenraum) im Messfeld liegt –
            dort geht die Oberfläche weiter, das Scannen lohnt sich (klassisches Frontier-NBV);
          • wie viel vom Messfeld noch unbekannt ist (Nebenkriterium).
        Kandidaten mit zu wenig Überlappung (MIN_OVERLAP_MM2) bekommen 0: ICP könnte sie nicht anlegen."""
        empty = (np.zeros((0, 3), dtype=np.float32), np.zeros(0, dtype=np.int32))
        if self._known_cloud() is None:
            return 0.0, *empty
        overlap = float(self._covered_grid(cam_pos, target_pos).mean())
        self.last_overlap = overlap
        known_mm2 = overlap * self.scanner.FIELD_MM[0] * self.scanner.FIELD_MM[1]
        if self.MIN_OVERLAP_MM2 and self.scan_positions and known_mm2 < self.MIN_OVERLAP_MM2:
            return 0.0, *empty
        rim = 0.0
        op = getattr(self, "_open_probes", None)
        if op is not None and len(op):
            _, _, ok = self.scanner.project(op, cam_pos, target_pos)
            rim = min(1.0, ok.sum() / self.RIM_NORM)
        self.last_rim = rim
        return float(self.RIM_WEIGHT * rim + (1 - self.RIM_WEIGHT) * (1.0 - overlap)), *empty

    # ── Ablauf ohne Visualisierung (run_auto_scan.py) ─────────────────────────

    def _scan(self, cam, tgt, name=""):
        if self.motion_executor is not None:
            self.motion_executor(cam, tgt, name)
        pts, depth, E, tids = self.scanner.scan(cam, tgt)
        self.tsdf_map.integrate(pts, depth, E, tids, any_depth=self.scanner.last_any_depth)
        self.scan_positions.append(cam)
        self.scan_poses.append(([float(v) for v in cam], [float(v) for v in tgt]))

    def start_route(self):
        """Startposen, die der Roboter auch anfahren kann (sonst Ersatzpose für denselben Kiefer)."""
        for cam, tgt, name in self.get_fixed_route():
            if self.motion_validator is not None and not self.motion_validator(cam, tgt):
                for a_cam, a_tgt, a_name in self.start_alternatives(name):
                    if self.motion_validator(a_cam, a_tgt):
                        print(f"  Startpose '{name}' nicht anfahrbar, nehme Ersatz '{a_name}'")
                        cam, tgt, name = a_cam, a_tgt, a_name
                        break
                else:
                    print(f"  Startpose '{name}' und Ersatzposen nicht sicher anfahrbar, übersprungen")
                    continue
            yield cam, tgt, name

    def run_start(self):
        """Startposen scannen (exakt, legen das Koordinatensystem fest)."""
        print("\n=== Startposen ===")
        for cam, tgt, name in self.start_route():
            self._scan(cam, tgt, name)
            print(f"Scan {name}: {len(self.tsdf_map.known_voxels):,} bekannte Voxel")

    # ── Verdichtungsphase ─────────────────────────────────────────────────────

    def _weak_points(self):
        """(Punkte, Normalen, Voxelschlüssel) der Karte, die bisher nur schräg gesehen wurde.
        Randpunkte (offener Rand, Gewebe) zählen nicht – sie sind Sache der normalen Phase."""
        kc = self._known_cloud()
        if kc is None or not hasattr(self, "_last_class"):
            return None
        pts, nrm = kc[0], kc[1]
        vs = self.tsdf_map.voxel_size
        keys = [tuple(v) for v in np.floor(pts / vs).astype(np.int64).tolist()]
        cosv = np.array([self.tsdf_map.voxel_cos.get(k, 1.0) for k in keys])
        weak = cosv < self.DENSIFY_MIN_COS
        weak &= ~self._last_class["front"]
        weak &= np.array([self._dens_tries.get(k, 0) < self.DENSIFY_TRIES for k in keys], bool)
        idx = np.where(weak)[0]
        return pts[idx], nrm[idx], [keys[i] for i in idx]

    def run_densify(self):
        """Siehe DENSIFY_*. Rückgabe: Anzahl Zusatzscans."""
        from oral_cavity import find_reachable_view
        if self.DENSIFY_MIN_COS <= 0:
            return 0
        print(f"\n=== Verdichtung (Stellen, deren bester Einfall flacher als "
              f"{np.degrees(np.arccos(self.DENSIFY_MIN_COS)):.0f}° ist, höchstens {self.DENSIFY_MAX} Zusatzscans) ===")
        no_gain, why = 0, ""
        while self.n_densify < self.DENSIFY_MAX and len(self.scan_positions) < self.MAX_SCANS + self.DENSIFY_MAX:
            w = self._weak_points()
            if w is None or len(w[0]) == 0:
                why = "keine nur schräg gesehenen Stellen mehr"
                break
            wp, wn, wk = w
            n_before = len(wp)
            scored = []
            for i in self.rng.choice(len(wp), size=min(self.DENSIFY_CANDS, len(wp) * 4), replace=True):
                a = np.radians(self.rng.uniform(0.0, self.DENSIFY_TILT_DEG))
                t = np.cross(wn[i], self.rng.normal(size=3))
                t /= np.linalg.norm(t) + 1e-12
                view_n = np.cos(a) * wn[i] + np.sin(a) * t
                cam = wp[i] + view_n * self.rng.uniform(*self.DIST_RANGE)
                ok, cam, _ = find_reachable_view(cam.tolist(), wp[i].tolist())
                if not ok:
                    continue
                if any(np.linalg.norm(np.array(cam) - np.array(v)) < 0.003 for v in self.scan_positions):
                    continue
                tgt = wp[i].tolist()
                overlap = float(self._covered_grid(cam, tgt).mean())
                if self.MIN_OVERLAP_MM2 and overlap * self.scanner.FIELD_MM[0] * self.scanner.FIELD_MM[1] < self.MIN_OVERLAP_MM2:
                    continue
                _, _, inv = self.scanner.project(wp, cam, tgt)
                n_in = int(inv.sum())
                if n_in == 0:
                    continue
                pen, d_mm, ang = self.motion_penalty(cam, tgt)
                scored.append((min(1.0, n_in / self.DENSIFY_NORM) - pen, cam, tgt, inv, (d_mm, ang, pen)))
            scored.sort(key=lambda x: -x[0])
            chosen = None
            for sc_, cam, tgt, inv, mot in scored[:self.MAX_MOTION_CHECKS]:
                if self.motion_validator is None or self.motion_validator(cam, tgt):
                    chosen = (cam, tgt, inv, mot, sc_)
                    break
                self.n_motion_rejected += 1
            if chosen is None:
                why = "kein fahrbarer Kandidat für die dünnen Stellen"
                break
            cam, tgt, inv, mot, sc_ = chosen
            for j in np.where(inv)[0]:
                self._dens_tries[wk[j]] = self._dens_tries.get(wk[j], 0) + 1
            self._views[_ckey(cam)] = list(tgt)
            self.last_motion = mot
            self.motion_log.append(mot)
            self._scan(cam, tgt, f"Verdichtung {self.n_densify + 1}")
            self.n_densify += 1
            w2 = self._weak_points()
            n_after = 0 if w2 is None else len(w2[0])
            print(f"Verdichtung {self.n_densify}: {int(inv.sum())} dünne Punkte im Messfeld, dünne Stellen {n_before} -> {n_after}")
            print("  " + self.tsdf_map.last_report())
            no_gain = no_gain + 1 if n_after >= n_before else 0
            if no_gain >= 3:
                why = "drei Zusatzscans hintereinander ohne weniger dünne Stellen"
                break
        else:
            why = f"Höchstzahl {self.DENSIFY_MAX} Zusatzscans erreicht"
        print(f"Verdichtung fertig: {self.n_densify} Zusatzscans ({why})")
        self.densify_stop = why
        return self.n_densify

    def run_nbv(self, min_gain=1e-4):
        """Scannt, bis check_complete() fertig meldet oder kein Kandidat mehr möglich ist."""
        print(f"\n=== NBV automatisch (Budget {self.MAX_SCANS} Scans) ===\n")
        while True:
            done, why = self.check_complete()
            if done:
                self.stop_reason = why
                break
            t0 = time.time()
            cam, tgt, score, _ = self.select_nbv(self.generate_candidates())
            if cam is None or score < min_gain:
                if not self.stop_reason:
                    self.stop_reason = "kein fahrbarer Kandidat mit Informationsgewinn mehr"
                break
            self.timing.append(time.time() - t0)          # Planungszeit (ohne Fahren und Scannen)
            self._scan(cam, tgt, f"Scan {len(self.scan_positions) + 1}")
            print(f"Scan {len(self.scan_positions)}: Score {score:.2f} (Fahrkosten -{self.last_motion[2]:.2f}), "
                  f"offene Randstücke {self.frontier_stats.get('clusters', '-')}, "
                  f"{len(self.tsdf_map.known_voxels):,} bekannte Voxel")
            print("  " + self.tsdf_map.last_report())
        print(f"\nFertig: {self.stop_reason}")