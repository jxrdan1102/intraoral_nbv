"""
tsdf_belegung.py — Adapter: Belegungsgitter-Schnittstelle auf einer TSDF-Karte

Die drei Literatur-Planer (nbv_literatur.py) sprechen mit der Karte nur über die Schnittstelle von OccupancyMap
(codes, prob, entropy, pyramid, cells_along, first_nonfree, roi, integrate, reset, stats). Diese Klasse bietet
dieselbe Schnittstelle, speichert aber wie die Volumenkarte (volume_map.py) eine TSDF und bestimmt die Zustände aus ihr:

                    Belegungsgitter (OctoMap)                TSDF-Karte (diese Klasse)
    Speicher        Log-Odds je Zelle (Treffer/Fehlstrahl)   mittlerer Abstand sdf zur Oberfläche + Gewicht je Zelle
    belegt          P ≥ 0,8 (mehrere Treffer)                |sdf| ≤ SURF (Oberflächenband um die Messung)
    frei            P ≤ 0,2                                  sdf > SURF (Strahl lief davor durch)
    unbekannt       sonst / nie berührt                      Gewicht 0, oder hinter der Oberfläche (sdf < -SURF);
                                                              dahinter bleibt unbekannt wie bei OctoMap (nicht beobachtet)
    Wahrscheinlich- aus Log-Odds                             festgelegt je Zustand: frei P_MIN, belegt P_MAX, unbekannt 0,5
    keit/Entropie                                            (Entropie dadurch 0 bei bekannt, hoch bei unbekannt)

Unterschied also nur in der Zustandsbestimmung: Die TSDF mittelt Abstände und legt die Oberfläche an die Nullstelle
(rauschrobuster in der Lage der Fläche, braucht aber mehr Zellen als "belegt"); das Belegungsgitter zählt Treffer.
Einträge (Strahlen, Gewebe, Interessequader, Stufenpyramide) sind gleich -> Planer laufen unverändert auf beiden.
Eigene Umsetzung nach der Beschreibung der Volumenkarte; TSDF nach Curless & Levoy 1996.

Auswahl in run_auto_scan.py: --karte=belegung (Standard) | tsdf, nur für --planner=naazare|isler|vasquez.
"""

import numpy as np

from occupancy_map import OccupancyMap, UNKNOWN, FREE, OCCUPIED, TISSUE


class TSDFBelegung(OccupancyMap):
    TRUNC = 0.003            # TSDF-Band ±3 mm (wie volume_map.py)
    SURF  = 0.0008           # |sdf| darunter = Oberfläche

    def __init__(self, scanner, bbox_min, bbox_max, void_free=True):
        super().__init__(scanner, bbox_min, bbox_max, void_free)
        n = len(self.logodds)
        self.sdf = np.zeros(n, np.float32)
        self.weight = np.zeros(n, np.float32)
        print(f"  (Karte: TSDF-Zustände, Band ±{self.TRUNC * 1000:.0f} mm, Oberfläche |sdf| ≤ {self.SURF * 1000:.1f} mm)")

    def reset(self):
        super().reset()
        self.sdf[:] = 0
        self.weight[:] = 0

    def integrate(self, depth_jaw, depth_any, E):
        """Scan eintragen wie VolumeMap.integrate; Strahlen ohne Treffer nur bei void_free."""
        sc = self.scanner
        D = np.asarray(depth_jaw, np.float32)[self._pix].astype(np.float64)
        A = np.asarray(depth_any, np.float32)[self._pix].astype(np.float64)
        jaw = D > 0
        tis = (~jaw) & (A > 0)
        void = ~(jaw | tis)
        use = jaw | tis | (void & self.void_free)
        z_end = np.where(jaw, D + self.TRUNC, np.where(tis, A - 0.0005, sc.z_far))
        zs = sc.z_near + np.arange(0.0, sc.z_far + self.TRUNC - sc.z_near + 1e-9, self.SAMPLE)
        rows = np.where(use)[0]
        Z = np.broadcast_to(zs, (len(rows), len(zs)))
        m = Z <= z_end[rows][:, None]
        r, c = np.nonzero(m)
        rr = rows[r]
        z = Z[r, c]
        Pc = np.column_stack([self._xy[rr, 0] * z, self._xy[rr, 1] * z, z])
        obs = np.where(D[rr] > 0, np.clip(D[rr] - z, -self.TRUNC, self.TRUNC), self.TRUNC)
        idx = self.index(self._cam_to_world(np.asarray(E, float), Pc))
        ok = idx >= 0
        idx, obs = idx[ok], obs[ok]
        cells, inv = np.unique(idx, return_inverse=True)
        s = np.bincount(inv, weights=obs)
        cnt = np.bincount(inv).astype(np.float64)
        w0 = self.weight[cells].astype(np.float64)
        self.sdf[cells] = ((self.sdf[cells] * w0 + s) / (w0 + cnt)).astype(np.float32)
        self.weight[cells] = (w0 + cnt).astype(np.float32)
        self.version += 1
        self._cache = {}

    def codes(self):
        """Zustand je Zelle (UNKNOWN, FREE, OCCUPIED, TISSUE), uint8, flach – aus der TSDF."""
        if "codes" not in self._cache:
            seen = self.weight > 0
            c = np.zeros(len(self.sdf), np.uint8)
            c[seen & (self.sdf > self.SURF)] = FREE
            c[seen & (np.abs(self.sdf) <= self.SURF)] = OCCUPIED
            c[self.tissue & (c != OCCUPIED)] = TISSUE
            self._cache["codes"] = c
        return self._cache["codes"]

    def prob(self):
        """Belegungswahrscheinlichkeit je Zustand: frei P_MIN, belegt und Gewebe P_MAX, unbekannt 0,5."""
        if "prob" not in self._cache:
            c = self.codes()
            p = np.full(len(c), 0.5)
            p[c == FREE] = self.P_MIN
            p[(c == OCCUPIED) | (c == TISSUE)] = self.P_MAX
            self._cache["prob"] = p
        return self._cache["prob"]