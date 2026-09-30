import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import open3d as o3d
from nbv_planner import NBVPlanner

class IslerBase(NBVPlanner):
    """Basisklasse für alle Isler-Formulierungen"""

    def _get_known_tree(self):
        pcd = self.tsdf_map.get_pointcloud()
        if len(pcd.points) == 0:
            return None, None
        return o3d.geometry.KDTreeFlann(pcd), pcd

    def _ray_voxels(self, cam_pos, pts):
        """
        Für jeden Punkt: bestimme ob er ein Rear-Side-Voxel ist.
        Vereinfachung: prüfe ob ein bekannter Voxel zwischen
        Kamera und Punkt liegt (Strahl-Okklusionscheck).
        """
        tree, _ = self._get_known_tree()
        if tree is None:
            return np.zeros(len(pts), dtype=bool)

        cam = np.array(cam_pos)
        is_rear = np.zeros(len(pts), dtype=bool)
        voxel_size = self.tsdf_map.voxel_size

        for i, pt in enumerate(pts):
            direction = pt - cam
            dist_total = np.linalg.norm(direction)
            if dist_total < 1e-8:
                continue
            direction_norm = direction / dist_total

            # Prüfe ob bekannter Voxel auf dem Strahl zwischen Kamera und Punkt
            # Sampele mehrere Punkte entlang des Strahls
            n_steps = int(dist_total / voxel_size)
            for step in range(1, max(n_steps, 1)):
                sample = cam + direction_norm * step * voxel_size
                k, _, _ = tree.search_radius_vector_3d(
                    sample, voxel_size * 1.5
                )
                if k > 0:
                    is_rear[i] = True
                    break

        return is_rear


class OcclusionAwareNBV(IslerBase):
    """
    Isler Formulierung 1: Occlusion Aware VI
    Entropie jedes sichtbaren Voxels, gewichtet mit
    Sichtbarkeitswahrscheinlichkeit.
    """
    def __init__(self, scene, scanner, tsdf_map):
        super().__init__(scene, scanner, tsdf_map)
        print("Uncertainty NBV: Occlusion Aware (Isler 1)")

    def score_candidate(self, cam_pos, target_pos):
        pts, _, _, tids = self.scanner.scan(cam_pos, target_pos)
        if len(pts) == 0:
            return 0, pts, tids

        known = self.tsdf_map.known_voxels
        voxel_size = self.tsdf_map.voxel_size
        cam = np.array(cam_pos)

        entropy_sum = 0.0
        for pt in pts:
            voxel_idx = tuple(
                np.floor(pt / voxel_size).astype(int)
            )
            # Belegungswahrscheinlichkeit
            p = 0.5 if voxel_idx not in known else 0.9

            # Entropie: H = -p*log(p) - (1-p)*log(1-p)
            p = np.clip(p, 1e-6, 1 - 1e-6)
            entropy = -p * np.log(p) - (1-p) * np.log(1-p)

            # Sichtbarkeitsgewichtung: weiter weg = weniger sichtbar
            dist = np.linalg.norm(pt - cam)
            visibility = np.exp(-dist / 0.020)

            entropy_sum += entropy * visibility

        score = entropy_sum / max(len(pts), 1)
        return score, pts, tids


class UnobservedVoxelNBV(IslerBase):
    """
    Isler Formulierung 2: Unobserved Voxel VI
    Zählt nur Voxel die noch nie beobachtet wurden.
    """
    def __init__(self, scene, scanner, tsdf_map):
        super().__init__(scene, scanner, tsdf_map)
        print("Uncertainty NBV: Unobserved Voxel (Isler 2)")

    def score_candidate(self, cam_pos, target_pos):
        pts, _, _, tids = self.scanner.scan(cam_pos, target_pos)
        if len(pts) == 0:
            return 0, pts, tids

        # Einfach: neue Voxel zählen (unbekannt = noch nie gesehen)
        new_count = self.tsdf_map.count_new_voxels(pts)
        score = new_count / max(len(pts), 1)
        return score, pts, tids


class RearSideVoxelNBV(IslerBase):
    """
    Isler Formulierung 3: Rear Side Voxel VI
    Bevorzugt Punkte direkt hinter bereits bekannten Oberflächen.
    """
    def __init__(self, scene, scanner, tsdf_map):
        super().__init__(scene, scanner, tsdf_map)
        print("Uncertainty NBV: Rear Side Voxel (Isler 3)")

    def score_candidate(self, cam_pos, target_pos):
        pts, _, _, tids = self.scanner.scan(cam_pos, target_pos)
        if len(pts) == 0:
            return 0, pts, tids

        known = self.tsdf_map.known_voxels
        voxel_size = self.tsdf_map.voxel_size

        # Nur neue Punkte bewerten
        new_pts = [
            pt for pt in pts
            if tuple(np.floor(pt / voxel_size).astype(int)) not in known
        ]

        if not new_pts:
            return 0, pts, tids

        # Rear Side: liegt ein bekannter Voxel direkt vor diesem Punkt
        # (zwischen Kamera und Punkt)?
        is_rear = self._ray_voxels(cam_pos, np.array(new_pts))
        rear_count = is_rear.sum()

        score = rear_count / max(len(pts), 1)
        return score, pts, tids


class RearSideEntropyNBV(IslerBase):
    """
    Isler Formulierung 4: Rear Side Entropy VI
    Wie Rear Side Voxel, aber mit Entropie-Gewichtung.
    """
    def __init__(self, scene, scanner, tsdf_map):
        super().__init__(scene, scanner, tsdf_map)
        print("Uncertainty NBV: Rear Side Entropy (Isler 4)")

    def score_candidate(self, cam_pos, target_pos):
        pts, _, _, tids = self.scanner.scan(cam_pos, target_pos)
        if len(pts) == 0:
            return 0, pts, tids

        known = self.tsdf_map.known_voxels
        voxel_size = self.tsdf_map.voxel_size

        new_pts = np.array([
            pt for pt in pts
            if tuple(np.floor(pt / voxel_size).astype(int)) not in known
        ])

        if len(new_pts) == 0:
            return 0, pts, tids

        is_rear = self._ray_voxels(cam_pos, new_pts)

        entropy_sum = 0.0
        for pt, rear in zip(new_pts, is_rear):
            if rear:
                # Unsicherheit = 0.5 (unbekannter Voxel)
                p = 0.5
                p = np.clip(p, 1e-6, 1-1e-6)
                entropy = -p * np.log(p) - (1-p) * np.log(1-p)
                entropy_sum += entropy

        score = entropy_sum / max(len(pts), 1)
        return score, pts, tids


class ProximityCountNBV(IslerBase):
    """
    Isler Formulierung 5: Proximity Count VI
    Unbekannte Voxel die nah an bekannten Oberflächen liegen
    bekommen höhere Bewertung.
    """
    def __init__(self, scene, scanner, tsdf_map,
                 proximity_radius=0.003):
        super().__init__(scene, scanner, tsdf_map)
        self.proximity_radius = proximity_radius
        print(f"Uncertainty NBV: Proximity Count (Isler 5), "
              f"radius={proximity_radius*1000:.0f}mm")

    def score_candidate(self, cam_pos, target_pos):
        pts, _, _, tids = self.scanner.scan(cam_pos, target_pos)
        if len(pts) == 0:
            return 0, pts, tids

        known = self.tsdf_map.known_voxels
        voxel_size = self.tsdf_map.voxel_size

        tree, _ = self._get_known_tree()
        if tree is None:
            new_count = self.tsdf_map.count_new_voxels(pts)
            return new_count / max(len(pts), 1), pts, tids

        proximity_sum = 0.0
        for pt in pts:
            voxel_idx = tuple(
                np.floor(pt / voxel_size).astype(int)
            )
            if voxel_idx in known:
                continue

            # Wie nah ist bekannte Oberfläche?
            k, _, dist2 = tree.search_radius_vector_3d(
                pt, self.proximity_radius
            )
            if k > 0:
                # Näher = höherer Wert
                min_dist = np.sqrt(dist2[0])
                proximity_val = 1.0 - min_dist / self.proximity_radius
                proximity_sum += proximity_val

        score = proximity_sum / max(len(pts), 1)
        return score, pts, tids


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

    methods = [
        ("Occlusion Aware",    OcclusionAwareNBV,  {}),
        ("Unobserved Voxel",   UnobservedVoxelNBV, {}),
        ("Rear Side Voxel",    RearSideVoxelNBV,   {}),
        ("Rear Side Entropy",  RearSideEntropyNBV, {}),
        ("Proximity Count",    ProximityCountNBV,
         {"proximity_radius": 0.003}),
    ]

    results = {}
    for name, cls, kwargs in methods:
        o3d.utility.random.seed(42)
        tsdf = TSDFMap(scanner, voxel_size=0.001)
        planner = cls(scene, scanner, tsdf, **kwargs)
        history = planner.run(
            fixed_scans=5, nbv_scans=40,
            min_gain=0.001, target_coverage=90.0
        )
        results[name] = history
        avg_t = np.mean(planner.timing) if planner.timing else 0
        print(f"{name}: {len(history)} Scans, "
              f"{history[-1]:.1f}%, {avg_t:.2f}s/Scan")

    scene.disconnect()