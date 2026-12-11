"""
Lookahead-Planer: wie der Basisplaner (nbv_blind.py), aber die Reihenfolge der Kandidaten schaut
einen Scan weiter.

Basisplaner (greedy):   nimm die Pose A mit dem größten Gewinn jetzt.
Lookahead (2 Schritte): nimm die Pose A, bei der Gewinn(A) + GAMMA * (bester Gewinn danach) am größten ist.

Der Gewinn nach A wird ohne echten Scan geschätzt (billig, nur aus der eigenen Karte):
  • offener Rand, den A schon sieht, zählt für die Folgepose B nicht mehr (ist dann erledigt),
  • die Proben, die A sieht (2 mm hinter dem Rand), gelten als neu bekannte Fläche und erhöhen die Überlappung von B
    (so kann B auch direkt an A anschließen),
  • Fahrkosten A -> B werden wie im Basisplaner abgezogen (Weg + Drehung).
Es ist also eine Näherung: die Fläche, die A wirklich neu aufdeckt, kennt der Planer erst nach dem Scan.

Alles andere (Kandidaten, Fahrbarkeitsprüfung, Stopp-Regeln, Verdichtung) ist der Basisplaner. Die Stopp-Regeln
und der Mindest-Gewinn benutzen weiter den Ein-Schritt-Score, nur die Reihenfolge ändert sich.
Aufruf: run_auto_scan.py --planner=lookahead [--lookahead-gamma=0.5 --lookahead-top=12 --lookahead-pool=30]
"""
import numpy as np
from scipy.ndimage import binary_dilation

from nbv_blind import BlindNBVPlanner


class LookaheadNBVPlanner(BlindNBVPlanner):
    LOOKAHEAD_GAMMA = 0.5     # Gewicht des Folge-Gewinns (0 = Basisplaner)
    LOOKAHEAD_TOP   = 12      # so viele beste Kandidaten werden neu eingeordnet
    LOOKAHEAD_POOL  = 30      # so viele beste Kandidaten kommen als Folgepose B in Frage

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.n_la_changed = 0     # wie oft hat der Lookahead die erste Wahl gegenüber dem Basisplaner geändert
        self.n_la_rounds = 0

    # ── Hilfen ────────────────────────────────────────────────────────────────

    def _raw_grid(self, pts, cam, tgt):
        """Wie _covered_grid, aber für beliebige Punkte und ohne Aufweiten (damit sich Mengen vereinigen lassen)."""
        gx, gy = self.GRID
        g = np.zeros((gy, gx), dtype=bool)
        if pts is None or len(pts) == 0:
            return g
        sc = self.scanner
        u, v, ok = sc.project(pts, cam, tgt)
        if ok.any():
            cu = ((u[ok] + 0.5) / sc.img_width * gx).astype(int)
            cv = ((v[ok] + 0.5) / sc.img_height * gy).astype(int)
            g[np.clip(cv, 0, gy - 1), np.clip(cu, 0, gx - 1)] = True
        return g

    def _rot(self, cam, tgt):
        from oral_cavity import scanner_pose
        R, _ = scanner_pose(list(cam), list(tgt))
        return R

    def _move_cost(self, c0, R0, c1, R1):
        """Fahrkosten zwischen zwei Posen, gleiche Formel wie motion_penalty."""
        if not self.MOTION_PENALTY:
            return 0.0
        d_mm = float(np.linalg.norm(np.asarray(c1, float) - np.asarray(c0, float)) * 1e3)
        ang = 0.0
        if R0 is not None and R1 is not None:
            ang = float(np.degrees(np.arccos(np.clip((np.trace(R0.T @ R1) - 1.0) / 2.0, -1.0, 1.0))))
        return self.MOTION_PENALTY * (d_mm / self.MOTION_REF_MM + ang / self.MOTION_REF_DEG)

    # ── Neu einordnen ─────────────────────────────────────────────────────────

    def _rank(self, scored):
        scored.sort(key=lambda x: -x[4])
        op = getattr(self, "_open_probes", None)
        if self.LOOKAHEAD_GAMMA <= 0 or len(scored) < 2 or op is None or len(op) == 0:
            return scored
        top = scored[:self.LOOKAHEAD_TOP]
        pool = scored[:self.LOOKAHEAD_POOL]
        sc = self.scanner
        area = sc.FIELD_MM[0] * sc.FIELD_MM[1]

        # je Folgepose B einmal: Raster der bekannten Fläche (ohne Aufweiten), welche offenen Proben sie sieht, Drehung
        info = []
        kpts = self._known_cloud()[0]
        for s, cam, tgt, _, key, _ in pool:
            _, _, ok = sc.project(op, cam, tgt)
            info.append((np.asarray(cam, float), np.asarray(tgt, float), self._raw_grid(kpts, cam, tgt),
                         ok, self._rot(cam, tgt)))

        new_key = []
        for s, cam, tgt, _, key, _ in top:
            _, _, seen_a = sc.project(op, cam, tgt)          # offener Rand, den A abdeckt
            virt = op[seen_a]                               # dort liegt nach A neu bekannte Fläche
            ca, Ra = np.asarray(cam, float), self._rot(cam, tgt)
            best = 0.0
            for (cb, tb, raw_b, ok_b, Rb) in info:
                if np.linalg.norm(cb - ca) < 0.003:         # B = A (oder praktisch dieselbe Pose)
                    continue
                g = raw_b | self._raw_grid(virt, cb, tb)
                if self.GRID_DILATE:
                    g = binary_dilation(g, iterations=self.GRID_DILATE)
                overlap = float(g.mean())
                if self.MIN_OVERLAP_MM2 and self.scan_positions and overlap * area < self.MIN_OVERLAP_MM2:
                    continue
                rim = min(1.0, int((ok_b & ~seen_a).sum()) / self.RIM_NORM)
                gain = self.RIM_WEIGHT * rim + (1 - self.RIM_WEIGHT) * (1.0 - overlap)
                best = max(best, gain - self._move_cost(ca, Ra, cb, Rb))
            new_key.append(key + self.LOOKAHEAD_GAMMA * best)

        order = sorted(range(len(top)), key=lambda i: -new_key[i])
        self.n_la_rounds += 1
        if order[0] != 0:
            self.n_la_changed += 1
        return [top[i] for i in order] + scored[len(top):]