"""
occupancy_map.py — probabilistisches Belegungsgitter (Occupancy Grid) für die Literatur-Planer (nbv_literatur.py)

Dritte Kartenart neben der Voxelkarte der Baseline (registration.known_voxels: "hier lag ein Messpunkt") und der
Volumenkarte (volume_map.py: TSDF + Zustand). Hier das klassische Modell der NBV-Literatur:

    jede Zelle (1 mm) speichert eine Belegungswahrscheinlichkeit P_o, als Log-Odds  l = ln(P_o / (1 - P_o)).
    nie von einem Strahl berührt:  P_o = 0,5  (l = 0, maximale Entropie)
    Messung je Strahl (Strahlverfolgung durch das Gitter, wie OctoMap):
        Zellen vor dem Treffer      "frei"      l += l_miss     (P_miss = 0,15)
        Zelle des Treffers          "belegt"    l += l_hit      (P_hit  = 0,85)
        begrenzt auf [l_min, l_max]                              (P = 0,12 ... 0,97)
    Je Scan wird jede Zelle höchstens einmal aktualisiert (belegt vor frei), wie bei OctoMap.
    Zustand aus der Wahrscheinlichkeit (Isler 2016, Abschnitt IV): belegt bei P >= 0,8, frei bei P <= 0,2, dazwischen
    unbekannt (auch nie berührte Zellen). Isler nennt P_hit/P_miss nicht; sie sind hier so gewählt, dass ein einzelner
    Scan des (genauen) Scanners eine Zelle schon über die Schwelle bringt. Widersprüchliche Messungen (Treffer und
    Durchgang) bringen eine Zelle zurück in "unbekannt". Die Mechanik (Log-Odds, Klemmung, ein Update je Scan und
    Zelle) ist OctoMap (Hornung et al. 2013), das Isler 2016 als Karte verwendet.

Strahlen ohne Treffer (nichts im Messbereich): void_free=True trägt den Messbereich als frei ein (OctoMap-Standard,
Vasquez-Gomez, Naazare); void_free=False lässt die Karte unverändert (Isler 2016: "void rays do not update").

Weichgewebe (Anatomiemodell, dasselbe wie für die Kollisionsprüfung und den Mundinnenraum der Baseline) gilt von Anfang an
als belegt (blockiert Strahlen, zählt aber weder als Kieferoberfläche noch als zu erkundender Raum).
Das Interesse-Quader (OBB) = Kieferquader + OBB_MARGIN; nur dort zählt unbekannter Raum als Gewinn.

Dieselbe Schnittstelle wie VolumeMap: integrate(depth_jaw, depth_any, E) und reset() – die Registrierung trägt jeden
angenommenen Scan mit seiner registrierten Pose ein (registration.py: tsdf_map.volume).
"""

import numpy as np

import oral_cavity

UNKNOWN, FREE, OCCUPIED, TISSUE = 0, 1, 2, 3


def _logit(p):
    return float(np.log(p / (1.0 - p)))


class OccupancyMap:
    VOXEL      = 0.001
    P_HIT      = 0.85
    P_MISS     = 0.15
    OCC_THRESH  = 0.8        # belegt ab dieser Wahrscheinlichkeit (Isler 2016)
    FREE_THRESH = 0.2        # frei bis zu dieser Wahrscheinlichkeit
    P_MIN      = 0.12
    P_MAX      = 0.97
    SAMPLE     = 0.0005      # Abtastschritt beim Eintragen und bei den Sichtstrahlen (halbe Zelle)
    PIX_STEP   = 4           # jeden n-ten Pixel als Strahl eintragen
    MARGIN     = 0.020       # Gitter = Kieferquader + so viel Rand
    OBB_MARGIN = 0.005       # Interesse-Quader = Kieferquader + so viel

    def __init__(self, scanner, bbox_min, bbox_max, void_free=True):
        self.scanner = scanner
        self.void_free = bool(void_free)
        self.l_hit, self.l_miss = _logit(self.P_HIT), _logit(self.P_MISS)
        self.l_min, self.l_max = _logit(self.P_MIN), _logit(self.P_MAX)
        lo = np.asarray(bbox_min, float) - self.MARGIN
        hi = np.asarray(bbox_max, float) + self.MARGIN
        self.origin = np.floor(lo / self.VOXEL) * self.VOXEL          # Ursprung auf dem 1-mm-Raster der Voxelkarte -> Zellen = deren Voxel
        self.shape = np.ceil((hi - self.origin) / self.VOXEL).astype(int)
        n = int(np.prod(self.shape))
        self.logodds = np.zeros(n, np.float32)
        self.seen = np.zeros(n, bool)
        self.version = 0
        self._cache = {}

        c = self.centers(np.arange(n))
        self.tissue = oral_cavity._tissue_sd(c) < 0
        obb_lo = np.asarray(bbox_min, float) - self.OBB_MARGIN
        obb_hi = np.asarray(bbox_max, float) + self.OBB_MARGIN
        self.roi = np.all((c >= obb_lo) & (c <= obb_hi), axis=1) & ~self.tissue     # zu erkundender Raum

        sc = scanner
        u = np.arange(0, sc.img_width, self.PIX_STEP) + self.PIX_STEP / 2 - 0.5
        v = np.arange(0, sc.img_height, self.PIX_STEP) + self.PIX_STEP / 2 - 0.5
        U, V = np.meshgrid(u, v)
        self._pix = (np.round(V).astype(int).ravel(), np.round(U).astype(int).ravel())
        self._xy = np.column_stack([((U - sc.cx) / sc.fx).ravel(), ((V - sc.cy) / sc.fy).ravel()])
        print(f"Belegungsgitter: {self.shape[0]} x {self.shape[1]} x {self.shape[2]} Zellen à {self.VOXEL * 1000:.0f} mm, "
              f"P_hit {self.P_HIT}, P_miss {self.P_MISS}, Klemmung {self.P_MIN}-{self.P_MAX}, "
              f"Strahlen ohne Treffer {'frei' if self.void_free else 'ohne Wirkung'}")

    def reset(self):
        """Alle Messungen löschen (Gewebe bleibt) – vor dem Neuaufbau nach einem Pose-Ausgleich."""
        self.logodds[:] = 0
        self.seen[:] = False
        self.version += 1
        self._cache = {}

    # ── Gitter-Helfer ─────────────────────────────────────────────────────────

    def centers(self, flat):
        ijk = np.column_stack(np.unravel_index(flat, self.shape))
        return self.origin + (ijk + 0.5) * self.VOXEL

    def index(self, P, f=1, shape=None):
        """Weltpunkte (N,3) -> flache Zellnummer im Gitter der Stufe f (Zellkante f mm), -1 = außerhalb."""
        shape = self.shape if shape is None else shape
        ijk = np.floor((np.asarray(P, float) - self.origin) / (self.VOXEL * f)).astype(np.int64)
        ok = np.all((ijk >= 0) & (ijk < shape), axis=1)
        out = np.full(len(ijk), -1, np.int64)
        out[ok] = np.ravel_multi_index(ijk[ok].T, shape)
        return out

    @staticmethod
    def _cam_to_world(E, Pc):
        R, t = E[:3, :3], E[:3, 3]
        return (Pc - t) @ R                                    # = R^T (Pc - t)

    # ── Scan eintragen ────────────────────────────────────────────────────────

    def integrate(self, depth_jaw, depth_any, E):
        """Einen Scan mit seiner (registrierten) Extrinsik E (Welt -> Kamera) eintragen."""
        sc = self.scanner
        D = np.asarray(depth_jaw, np.float32)[self._pix].astype(np.float64)
        A = np.asarray(depth_any, np.float32)[self._pix].astype(np.float64)
        jaw = D > 0
        tis = (~jaw) & (A > 0)                                  # Gewebe getroffen: davor frei, Gewebe selbst steht im Vorwissen
        void = ~(jaw | tis)
        z_end = np.where(jaw, D - 0.75 * self.VOXEL, np.where(tis, A - 0.75 * self.VOXEL, sc.z_far))
        use = jaw | tis | (void & self.void_free)
        zs = np.arange(sc.z_near, sc.z_far + 1e-9, self.SAMPLE)
        E = np.asarray(E, float)

        rows = np.where(use)[0]
        Z = np.broadcast_to(zs, (len(rows), len(zs)))
        m = Z <= z_end[rows][:, None]
        r, c = np.nonzero(m)
        rr = rows[r]
        z = Z[r, c]
        Pc = np.column_stack([self._xy[rr, 0] * z, self._xy[rr, 1] * z, z])
        free = np.unique(self.index(self._cam_to_world(E, Pc)))
        free = free[free >= 0]

        jr = np.where(jaw)[0]
        Pj = np.column_stack([self._xy[jr, 0] * D[jr], self._xy[jr, 1] * D[jr], D[jr]])
        occ = np.unique(self.index(self._cam_to_world(E, Pj)))
        occ = occ[occ >= 0]
        free = np.setdiff1d(free, occ, assume_unique=True)
        free, occ = free[~self.tissue[free]], occ[~self.tissue[occ]]

        for cells, dl in ((free, self.l_miss), (occ, self.l_hit)):
            self.logodds[cells] = np.clip(self.logodds[cells] + dl, self.l_min, self.l_max)
            self.seen[cells] = True
        self.version += 1
        self._cache = {}

    # ── Zustände ──────────────────────────────────────────────────────────────

    def codes(self):
        """Zustand je Zelle (UNKNOWN, FREE, OCCUPIED, TISSUE), uint8, flach."""
        if "codes" not in self._cache:
            p = self.prob()
            c = np.zeros(len(self.logodds), np.uint8)               # UNKNOWN: 0,2 < P < 0,8 und nie berührt
            c[self.seen & (p <= self.FREE_THRESH)] = FREE
            c[self.seen & (p >= self.OCC_THRESH)] = OCCUPIED
            c[self.tissue & (c != OCCUPIED)] = TISSUE
            self._cache["codes"] = c
        return self._cache["codes"]

    def prob(self):
        """Belegungswahrscheinlichkeit P_o je Zelle (unbekannt 0,5; Gewebe P_max), float64, flach."""
        if "prob" not in self._cache:
            p = np.full(len(self.logodds), 0.5)
            s = self.seen
            p[s] = 1.0 / (1.0 + np.exp(-self.logodds[s].astype(np.float64)))
            p[self.tissue & ~(self.seen & (self.logodds > 0) & (p >= self.OCC_THRESH))] = self.P_MAX
            self._cache["prob"] = p
        return self._cache["prob"]

    def entropy(self, p=None):
        p = self.prob() if p is None else p
        q = np.clip(p, 1e-6, 1 - 1e-6)
        return -q * np.log(q) - (1 - q) * np.log(1 - q)

    def stats(self):
        c = self.codes()
        return {"unbekannt": int((c == UNKNOWN).sum()), "frei": int((c == FREE).sum()),
                "belegt": int((c == OCCUPIED).sum()), "gewebe": int((c == TISSUE).sum()),
                "unbekannt_im_interessequader": int(((c == UNKNOWN) & self.roi).sum())}

    # ── Grobstufen für die hierarchische Strahlverfolgung ─────────────────────

    LEVELS = (1, 2, 4)      # Zellkante in mm: feinste Stufe = Blätter des Oktrees, gröbere = Elternknoten

    def pyramid(self):
        """Je Stufe (Kante f mm): blocked (belegt oder Gewebe), unknown (unbekannt im Interessequader, nicht blockiert),
        meas (gemessen belegt, nur Stufe 1), shape. Gröbere Stufen nehmen den Maximalwert der Kinder
        (Vasquez-Gomez 2013: 'maximum occupancy', konservativ)."""
        if "pyr" in self._cache:
            return self._cache["pyr"]
        c = self.codes().reshape(self.shape)
        blocked = (c == OCCUPIED) | (c == TISSUE)
        unknown = (c == UNKNOWN) & self.roi.reshape(self.shape)
        meas = c == OCCUPIED
        out = {1: {"blocked": blocked.ravel(), "unknown": unknown.ravel(), "meas": meas.ravel(),
                   "shape": tuple(self.shape)}}
        top = max(self.LEVELS)
        pad = [(0, (-s) % top) for s in self.shape]
        bp, up = np.pad(blocked, pad), np.pad(unknown, pad)
        for f in self.LEVELS:
            if f == 1:
                continue
            sh = tuple(np.array(bp.shape) // f)
            b = bp.reshape(sh[0], f, sh[1], f, sh[2], f).any(axis=(1, 3, 5))
            u = up.reshape(sh[0], f, sh[1], f, sh[2], f).any(axis=(1, 3, 5)) & ~b
            out[f] = {"blocked": b.ravel(), "unknown": u.ravel(), "meas": None, "shape": sh}
        self._cache["pyr"] = out
        return out

    # ── Strahlen ──────────────────────────────────────────────────────────────

    def image_rays(self, grid):
        """Strahlen eines gx x gy Rasters über das Bild als (x/z, y/z) im Kamerasystem."""
        sc = self.scanner
        gx, gy = grid
        u = (np.arange(gx) + 0.5) / gx * sc.img_width - 0.5
        v = (np.arange(gy) + 0.5) / gy * sc.img_height - 0.5
        U, V = np.meshgrid(u, v)
        return np.column_stack([((U - sc.cx) / sc.fx).ravel(), ((V - sc.cy) / sc.fy).ravel()])

    def cells_along(self, E, xy):
        """Zellen entlang der Strahlen xy (N,2) von z_near bis z_far, Schritt SAMPLE.
        Rückgabe: idx (N,S) flache Zellnummer (-1 außerhalb), new (N,S) True beim ersten Abtastwert einer Zelle
        auf diesem Strahl (Mehrfachtreffer derselben Zelle zählen einmal), zs (S,) z-Tiefen."""
        sc = self.scanner
        zs = np.arange(sc.z_near, sc.z_far + 1e-9, self.SAMPLE)
        Pc = np.concatenate([xy[:, None, :] * zs[None, :, None],
                             np.broadcast_to(zs[None, :, None], (len(xy), len(zs), 1))], axis=2)
        idx = self.index(self._cam_to_world(np.asarray(E, float), Pc.reshape(-1, 3))).reshape(len(xy), len(zs))
        new = np.ones_like(idx, bool)
        new[:, 1:] = idx[:, 1:] != idx[:, :-1]
        return idx, new, zs

    def first_nonfree(self, E, xy, f):
        """Erste nicht freie Zelle je Strahl im Gitter der Stufe f (Zellkante f mm).
        Rückgabe: state (N,) 0 = nichts im Messbereich, 1 = unbekannt, 2 = belegt/Gewebe; cell (N,) flache Zellnummer
        der Stufe f (-1 wenn nichts)."""
        sc = self.scanner
        lev = self.pyramid()[f]
        step = 0.5 * self.VOXEL * f
        zs = np.arange(sc.z_near, sc.z_far + 1e-9, step)
        Pc = np.concatenate([xy[:, None, :] * zs[None, :, None],
                             np.broadcast_to(zs[None, :, None], (len(xy), len(zs), 1))], axis=2)
        idx = self.index(self._cam_to_world(np.asarray(E, float), Pc.reshape(-1, 3)), f=f,
                         shape=lev["shape"]).reshape(len(xy), len(zs))
        ok = idx >= 0
        safe = np.where(ok, idx, 0)
        state = np.where(ok & lev["blocked"][safe], 2, np.where(ok & lev["unknown"][safe], 1, 0))
        nf = state > 0
        first = nf.argmax(axis=1)
        has = nf.any(axis=1)
        rows = np.arange(len(xy))
        st = np.where(has, state[rows, first], 0)
        cell = np.where(has, idx[rows, first], -1)
        return st, cell