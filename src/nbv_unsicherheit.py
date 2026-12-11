"""
Unsicherheits-Planer (ohne Lernen): wie der Basisplaner (nbv_blind.py), aber zusätzlich zum offenen Rand zählt, wie
UNSICHER die schon bekannte Fläche gemessen ist. Idee aus der Uncertainty-Familie der NBV-Literatur
(Alsadik et al. 2025, Abschnitt 2.2: Information gain / E-Kriterium), hier klassisch und geometrisch.

Unsicherheit je Voxel der Karte (aus den Scans, ohne Referenzwissen):
    Jeder Scan misst ein Voxel mit Fehler ~ 1/cos(Einfallswinkel) (flach getroffen = ungenau). Verschmolzen:
        Information I = Summe über die Scans von cos²   (registration.py: voxel_info)
        Unsicherheit  u = max(0, 1/sqrt(I) - 1/sqrt(I_ziel))          I_ziel = UNC_TARGET_INFO
    I_ziel = 1: ein senkrechter Scan genügt (u = 0); nur flach gesehen oder nur einmal schräg = unsicher.
Gewinn eines Kandidaten: wie viel Unsicherheit die Pose abbaut, Summe über alle bekannten Punkte im Messfeld
    gain = Σ ( u(I) - u(I + cos_Kandidat²) ),    cos_Kandidat = |Normale · Blickrichtung|
    Punkte, die der Kandidat zu flach träfe (cos < UNC_MIN_COS), bringen nichts (der Scanner würde sie verwerfen).
Score = Basis-Score (Rand/Überlappung) + UNC_WEIGHT * min(1, gain / UNC_NORM).
Zusätzlich UNC_CANDS Kandidaten, die gezielt auf unsichere Stellen schauen (senkrecht, bis UNC_TILT_DEG gekippt).
Verdichtungsphase (run_auto_scan.py --verdichtung-winkel=...): "dünne" Stellen sind hier die mit u > UNC_WEAK_U
(statt "bester Einfall flacher als X°").

Aufruf: run_auto_scan.py --planner=unsicherheit [--unsicherheit-gewicht=0.5 --unsicherheit-kandidaten=30]
Braucht die Winkelverfolgung der Karte (wird von run_auto_scan.py für diesen Planer eingeschaltet).
"""
import numpy as np

from nbv_blind import BlindNBVPlanner


class UnsicherheitPlanner(BlindNBVPlanner):
    UNC_WEIGHT      = 0.5     # Gewicht des Unsicherheits-Gewinns im Score (0 = wie Basisplaner, nur Zusatzkandidaten)
    UNC_NORM        = 100.0   # so viel Gewinn (Summe über Punkte) gilt als "voll" (Score 1)
    UNC_TARGET_INFO = 1.0     # Ziel-Information je Voxel: ein senkrechter Scan
    UNC_MIN_COS     = 0.3     # flacher getroffene Punkte bringen keinen Gewinn (Scanner-Filter verwirft sie)
    UNC_CANDS       = 30      # Zusatzkandidaten gezielt auf unsichere Stellen
    UNC_TILT_DEG    = 20.0    # Blick höchstens so weit von der Normalen gekippt
    UNC_WEAK_U      = 0.3     # Verdichtungsphase: Voxel mit u darüber gelten als dünn
    UNC_PT_CAP      = 2.0     # Gewinn je Punkt höchstens so viel

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._unc_key = None
        self._unc = None          # (Information I je Punkt der bekannten Wolke)
        self.n_unc_cands = 0      # Zusatzkandidaten, die erzeugt wurden
        self.last_unc = 0.0       # Unsicherheits-Anteil im Score des zuletzt bewerteten Kandidaten

    # ── Unsicherheit der bekannten Wolke ──────────────────────────────────────

    def _u(self, I):
        I = np.maximum(I, 1e-3)
        return np.maximum(0.0, 1.0 / np.sqrt(I) - 1.0 / np.sqrt(self.UNC_TARGET_INFO))

    def _info(self):
        """Information I je Punkt der bekannten Wolke (gleiche Reihenfolge wie _known_cloud)."""
        kc = self._known_cloud()
        if kc is None:
            return None
        if self._unc_key != self._kc_key:
            vs = self.tsdf_map.voxel_size
            keys = np.floor(kc[0] / vs).astype(np.int64)
            info = self.tsdf_map.voxel_info
            self._unc = np.array([info.get(tuple(k), 0.0) for k in keys.tolist()], dtype=np.float64)
            self._unc_key = self._kc_key
        return self._unc

    def unc_gain(self, cam_pos, target_pos):
        """Abgebaute Unsicherheit (Summe über die Punkte im Messfeld) – siehe Modul-Kopf."""
        I = self._info()
        if I is None:
            return 0.0
        pts, nrm = self._known_cloud()[:2]
        _, _, ok = self.scanner.project(pts, cam_pos, target_pos)
        if not ok.any():
            return 0.0
        d = np.asarray(cam_pos, np.float64) - pts[ok]
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
        c = np.abs(np.einsum("ij,ij->i", nrm[ok], d))
        Ik = I[ok]
        g = self._u(Ik) - self._u(Ik + c * c)
        g[c < self.UNC_MIN_COS] = 0.0
        return float(np.minimum(g, self.UNC_PT_CAP).sum())

    # ── Bewertung ─────────────────────────────────────────────────────────────

    def score_candidate(self, cam_pos, target_pos):
        s, a, b = super().score_candidate(cam_pos, target_pos)
        if s <= 0 or not self.UNC_WEIGHT:
            self.last_unc = 0.0
            return s, a, b
        self.last_unc = min(1.0, self.unc_gain(cam_pos, target_pos) / self.UNC_NORM)
        return float(s + self.UNC_WEIGHT * self.last_unc), a, b

    # ── Zusatzkandidaten auf unsichere Stellen ────────────────────────────────

    def generate_candidates(self, n=100):
        from oral_cavity import find_reachable_view
        cands = super().generate_candidates(n)
        kc = self._known_cloud()
        I = self._info() if kc is not None else None
        if I is None or self.UNC_CANDS <= 0:
            return cands
        pts, nrm = kc[0], kc[1]
        u = self._u(I)
        u = np.where(kc[4], 0.0, u)                     # offener Rand ist Sache der normalen Kandidaten
        if u.sum() <= 0:
            return cands
        rng = self.rng
        for i in rng.choice(len(pts), size=self.UNC_CANDS, replace=True, p=u / u.sum()):
            a = np.radians(rng.uniform(0.0, self.UNC_TILT_DEG))
            t = np.cross(nrm[i], rng.normal(size=3))
            t /= np.linalg.norm(t) + 1e-12
            v = np.cos(a) * nrm[i] + np.sin(a) * t
            cam = pts[i] + v * rng.uniform(*self.DIST_RANGE)
            ok, cam, _ = find_reachable_view(cam.tolist(), pts[i].tolist())
            if ok:
                cands.append((cam, pts[i].tolist()))
                self.n_unc_cands += 1
        return cands

    # ── Verdichtungsphase: dünn = unsicher ────────────────────────────────────

    def _weak_points(self):
        kc = self._known_cloud()
        if kc is None or not hasattr(self, "_last_class"):
            return None
        pts, nrm = kc[0], kc[1]
        vs = self.tsdf_map.voxel_size
        keys = [tuple(v) for v in np.floor(pts / vs).astype(np.int64).tolist()]
        weak = self._u(self._info()) > self.UNC_WEAK_U
        weak &= ~self._last_class["front"]
        weak &= np.array([self._dens_tries.get(k, 0) < self.DENSIFY_TRIES for k in keys], bool)
        idx = np.where(weak)[0]
        return pts[idx], nrm[idx], [keys[i] for i in idx]