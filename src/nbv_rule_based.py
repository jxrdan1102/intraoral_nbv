import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import open3d as o3d
from nbv_planner import NBVPlanner

class RuleBasedNBV_NoMotion(NBVPlanner):
    """
    Rule-based NBV nach Naazare et al. (2022) — Variante 1.
    Ohne Bewegungskosten (wie im Paper empfohlen).
    G = wf*Gf + wv*Gv
    Gv: Penalty basierend auf Abstand zu ALLEN besuchten Positionen.
    """
    def __init__(self, scene, scanner, tsdf_map, wf=1.0, wv=0.5):
        super().__init__(scene, scanner, tsdf_map)
        self.wf = wf
        self.wv = wv
        print(f"Rule-based NBV (ohne Bewegungskosten) initialisiert")
        print(f"Gewichte: wf={wf}, wv={wv}")

    def score_candidate(self, cam_pos, target_pos):
        pts, _, _, tids = self.scanner.scan(cam_pos, target_pos)
        if len(pts) == 0:
            return 0, pts, tids

        # Gf — neue Voxel normiert
        gf = self.tsdf_map.count_new_voxels(pts)
        gf_norm = gf / (self.scanner.img_width * self.scanner.img_height)

        # Gv — Abstand zu ALLEN besuchten Positionen (nicht nur letzter)
        if len(self.scan_positions) == 0:
            gv_norm = 1.0
        else:
            cam = np.array(cam_pos)
            # Minimaler Abstand zu allen besuchten Positionen
            min_dist = min(
                np.linalg.norm(cam - np.array(v))
                for v in self.scan_positions
            )
            # Binärer Penalty wie bei Naazare:
            # < 5mm = bereits besucht (0), sonst proportional
            if min_dist < 0.005:
                gv_norm = 0.0
            else:
                gv_norm = min(min_dist / 0.020, 1.0)

        score = self.wf * gf_norm + self.wv * gv_norm
        return score, pts, tids


class RuleBasedNBV_WithMotion(NBVPlanner):
    """
    Rule-based NBV nach Naazare et al. (2022) — Variante 2.
    MIT Bewegungskosten (exponentieller Abzug wie bei AEP).
    G = wf*Gf + wv*Gv - lambda * Distanz
    """
    def __init__(self, scene, scanner, tsdf_map,
                 wf=1.0, wv=0.5, lam=2.0):
        super().__init__(scene, scanner, tsdf_map)
        self.wf  = wf
        self.wv  = wv
        self.lam = lam
        print(f"Rule-based NBV (mit Bewegungskosten) initialisiert")
        print(f"Gewichte: wf={wf}, wv={wv}, lambda={lam}")

    def score_candidate(self, cam_pos, target_pos):
        pts, _, _, tids = self.scanner.scan(cam_pos, target_pos)
        if len(pts) == 0:
            return 0, pts, tids

        # Gf
        gf = self.tsdf_map.count_new_voxels(pts)
        gf_norm = gf / (self.scanner.img_width * self.scanner.img_height)

        # Gv
        if len(self.scan_positions) == 0:
            gv_norm = 1.0
        else:
            cam = np.array(cam_pos)
            min_dist = min(
                np.linalg.norm(cam - np.array(v))
                for v in self.scan_positions
            )
            if min_dist < 0.005:
                gv_norm = 0.0
            else:
                gv_norm = min(min_dist / 0.020, 1.0)

        # Bewegungskosten — exponentieller Abzug
        if len(self.scan_positions) == 0:
            motion_cost = 0.0
        else:
            last = np.array(self.scan_positions[-1])
            dist = np.linalg.norm(np.array(cam_pos) - last)
            motion_cost = 1.0 - np.exp(-self.lam * dist)

        score = self.wf * gf_norm + self.wv * gv_norm - motion_cost
        return max(score, 0), pts, tids


if __name__ == "__main__":
    from scene import Scene
    from scanner import VirtualScanner
    from tsdf_map import TSDFMap
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    o3d.utility.random.seed(42)
    scene   = Scene("models/_UpperJaw.stl")
    scanner = VirtualScanner(scene)
    scanner.voxel_size = 0.001

    for name, cls, kwargs in [
        ("Ohne Bewegungskosten", RuleBasedNBV_NoMotion,
         {"wf": 1.0, "wv": 0.5}),
        ("Mit Bewegungskosten",  RuleBasedNBV_WithMotion,
         {"wf": 1.0, "wv": 0.5, "lam": 2.0}),
    ]:
        o3d.utility.random.seed(42)
        tsdf = TSDFMap(scanner, voxel_size=0.001)
        planner = cls(scene, scanner, tsdf, **kwargs)
        history = planner.run(
            fixed_scans=5, nbv_scans=40,
            min_gain=0.001, target_coverage=90.0
        )
        print(f"{name}: {len(history)} Scans, {history[-1]:.1f}%")
        avg_time = np.mean(planner.timing) if planner.timing else 0
        print(f"  Durchschn. Zeit/Scan: {avg_time:.2f}s")

    scene.disconnect()