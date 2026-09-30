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
        tree, pcd = self._get_known_tree()
        if tree is None:
            return np.zeros(len(pts), dtype=bool)

        cam = np.array(cam_pos)
        known_pts = np.asarray(pcd.points)  # (M, 3)
        thresh = self.tsdf_map.voxel_size * 2

        # Distanzen aller bekannten Punkte zur Kamera
        dists_known = np.linalg.norm(known_pts - cam, axis=1)  # (M,)

        is_rear = np.zeros(len(pts), dtype=bool)

        for i, pt in enumerate(pts):
            dist_pt = np.linalg.norm(pt - cam)
            direction = (pt - cam) / (dist_pt + 1e-8)

            # Nur bekannte Punkte die näher an der Kamera sind
            mask = dists_known < dist_pt
            if not np.any(mask):
                continue

            cands = known_pts[mask] - cam       # (K, 3)
            proj  = cands @ direction            # (K,)
            perp  = cands - proj[:, None] * direction
            perp_dist = np.linalg.norm(perp, axis=1)  # (K,)

            if np.any(perp_dist < thresh):
                is_rear[i] = True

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

        voxel_idx = [tuple(v) for v in np.floor(pts / voxel_size).astype(int)]
        p_vals = np.where([v in known for v in voxel_idx], 0.9, 0.5)
        p_vals = np.clip(p_vals, 1e-6, 1 - 1e-6)
        entropy = -p_vals * np.log(p_vals) - (1 - p_vals) * np.log(1 - p_vals)

        dists = np.linalg.norm(pts - cam, axis=1)
        visibility = np.exp(-dists / 0.020)

        score = np.sum(entropy * visibility) / max(len(pts), 1)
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

        voxel_idx = [tuple(v) for v in np.floor(pts / voxel_size).astype(int)]
        is_new = np.array([v not in known for v in voxel_idx])
        new_pts = pts[is_new]

        if len(new_pts) == 0:
            return 0, pts, tids

        is_rear = self._ray_voxels(cam_pos, new_pts)
        score = is_rear.sum() / max(len(pts), 1)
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

        voxel_idx = [tuple(v) for v in np.floor(pts / voxel_size).astype(int)]
        is_new = np.array([v not in known for v in voxel_idx])
        new_pts = pts[is_new]

        if len(new_pts) == 0:
            return 0, pts, tids

        is_rear = self._ray_voxels(cam_pos, new_pts)
        # Entropie bei p=0.5 ist konstant ln(2)
        entropy_sum = is_rear.sum() * (-0.5 * np.log(0.5) - 0.5 * np.log(0.5))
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

        voxel_idx = [tuple(v) for v in np.floor(pts / voxel_size).astype(int)]
        is_new = np.array([v not in known for v in voxel_idx])
        new_pts = pts[is_new]

        if len(new_pts) == 0 or tree is None:
            return self.tsdf_map.count_new_voxels(pts) / max(len(pts), 1), pts, tids

        proximity_sum = 0.0
        for pt in new_pts:
            k, _, dist2 = tree.search_radius_vector_3d(pt, self.proximity_radius)
            if k > 0:
                min_dist = np.sqrt(dist2[0])
                proximity_sum += 1.0 - min_dist / self.proximity_radius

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