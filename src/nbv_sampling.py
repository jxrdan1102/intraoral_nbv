import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import open3d as o3d
from nbv_planner import NBVPlanner

class SamplingNBV_Standard(NBVPlanner):
    """
    Sampling-based NBV nach Vasquez-Gomez & Sucar (2013).
    Variante 1: Standard Raycasting.
    u(v) = sur(v) * dist(v)
    """
    def __init__(self, scene, scanner, tsdf_map, dist_ref=0.030):
        super().__init__(scene, scanner, tsdf_map)
        self.dist_ref = dist_ref
        print("Sampling-based NBV: Standard Raycasting")

    def score_candidate(self, cam_pos, target_pos):
        pts, _, _, tids = self.scanner.scan(cam_pos, target_pos)
        if len(pts) == 0:
            return 0, pts, tids

        # sur(v)
        new_voxels = self.tsdf_map.count_new_voxels(pts)
        sur = new_voxels / (self.scanner.img_width * self.scanner.img_height)

        if sur == 0:
            return 0, pts, tids

        # dist(v)
        if len(self.scan_positions) == 0:
            dist_factor = 1.0
        else:
            last = np.array(self.scan_positions[-1])
            dist = np.linalg.norm(np.array(cam_pos) - last)
            dist_factor = max(0, 1.0 - dist / self.dist_ref)

        score = sur * (0.5 + 0.5 * dist_factor)
        return score, pts, tids

    def generate_candidates(self, n=100):
        ref_pcd = self.scene.mesh.sample_points_uniformly(n)
        points  = np.asarray(ref_pcd.points)
        normals = np.asarray(ref_pcd.normals)

        candidates = []
        for pt, normal in zip(points, normals):
            n_vec = normal / (np.linalg.norm(normal) + 1e-8)
            candidates.append((
                (pt + n_vec * 0.010).tolist(),
                pt.tolist()
            ))
        return candidates


class SamplingNBV_HRT(NBVPlanner):
    """
    Sampling-based NBV nach Vasquez-Gomez & Sucar (2013).
    Variante 2: Hierarchisches Raycasting (HRT).
    Nutzt Octree-Struktur für schnellere Sichtbarkeitsberechnung.
    u(v) = sur(v) * dist(v)
    """
    def __init__(self, scene, scanner, tsdf_map, dist_ref=0.030):
        super().__init__(scene, scanner, tsdf_map)
        self.dist_ref = dist_ref
        print("Sampling-based NBV: Hierarchisches Raycasting (HRT)")
        self._build_octree()

    def _build_octree(self):
        """Octree aus dem Referenz-Mesh für HRT aufbauen"""
        print("  Baue Octree...")
        # Open3D Octree aus Mesh-Punkten
        pcd = self.scene.mesh.sample_points_uniformly(50000)
        self.octree = o3d.geometry.Octree(max_depth=6)
        self.octree.convert_from_point_cloud(pcd, size_expand=0.01)
        print("  Octree fertig")

    def _hrt_count_new_voxels(self, cam_pos, target_pos):
        """
        Hierarchisches Raycasting in zwei Stufen.
        Stufe 1: alle groben Strahlen als ein Batch
        Stufe 2: alle feinen Strahlen als ein Batch
        """
        cam = np.array(cam_pos, dtype=np.float64)
        forward, right, up_corr = self.scanner._get_camera_axes(
            cam_pos, target_pos
        )
        fov_v = np.radians(self.scanner.fov)
        fov_h = fov_v * self.scanner.img_width / self.scanner.img_height

        known      = self.tsdf_map.known_voxels
        voxel_size = self.tsdf_map.voxel_size

        # ── Stufe 1: grobe Auflösung (1/4) als ein Batch ──────────────────
        coarse_w = self.scanner.img_width  // 4
        coarse_h = self.scanner.img_height // 4

        coarse_rays = []
        for v in range(coarse_h):
            for u in range(coarse_w):
                x_ndc = (u / coarse_w - 0.5) * 2
                y_ndc = (v / coarse_h - 0.5) * 2
                ray_dir = (forward
                        + x_ndc * np.tan(fov_h/2) * right
                        - y_ndc * np.tan(fov_v/2) * up_corr)
                ray_dir = ray_dir / np.linalg.norm(ray_dir)
                coarse_rays.append([*cam, *ray_dir])

        rays_t = o3d.core.Tensor(
            np.array(coarse_rays, dtype=np.float32),
            dtype=o3d.core.Dtype.Float32
        )
        result = self.scanner.o3d_scene.cast_rays(rays_t)
        t_hits = result['t_hit'].numpy().reshape(coarse_h, coarse_w)

        # Interessante Regionen finden
        interesting = []
        coarse_new  = 0
        for v in range(coarse_h):
            for u in range(coarse_w):
                t = t_hits[v, u]
                if np.isinf(t) or t < self.scanner.near or t > self.scanner.far:
                    continue
                pt        = cam + t * np.array(coarse_rays[v*coarse_w+u][3:])
                voxel_idx = tuple(np.floor(pt / voxel_size).astype(int))
                if voxel_idx not in known:
                    coarse_new += 1
                    interesting.append((u, v))

        if not interesting:
            return 0

        # ── Stufe 2: Verfeinerung aller interessanten Regionen als ein Batch
        fine_rays = []
        fine_ray_dirs = []
        for (cu, cv) in interesting:
            for dv in range(4):
                for du in range(4):
                    u_f = cu * 4 + du
                    v_f = cv * 4 + dv
                    x_ndc = (u_f / self.scanner.img_width  - 0.5) * 2
                    y_ndc = (v_f / self.scanner.img_height - 0.5) * 2
                    ray_dir = (forward
                            + x_ndc * np.tan(fov_h/2) * right
                            - y_ndc * np.tan(fov_v/2) * up_corr)
                    ray_dir = ray_dir / np.linalg.norm(ray_dir)
                    fine_rays.append([*cam, *ray_dir])
                    fine_ray_dirs.append(ray_dir)

        rays_t2 = o3d.core.Tensor(
            np.array(fine_rays, dtype=np.float32),
            dtype=o3d.core.Dtype.Float32
        )
        result2 = self.scanner.o3d_scene.cast_rays(rays_t2)
        t_hits2 = result2['t_hit'].numpy()

        fine_new = 0
        for i, t in enumerate(t_hits2):
            if np.isinf(t) or t < self.scanner.near or t > self.scanner.far:
                continue
            pt        = cam + t * np.array(fine_ray_dirs[i])
            voxel_idx = tuple(np.floor(pt / voxel_size).astype(int))
            if voxel_idx not in known:
                fine_new += 1

        return coarse_new + fine_new

    def score_candidate(self, cam_pos, target_pos):
        # sur(v) via HRT
        new_voxels = self._hrt_count_new_voxels(cam_pos, target_pos)
        sur = new_voxels / (self.scanner.img_width * self.scanner.img_height)

        if sur == 0:
            return 0, np.zeros((0, 3)), np.zeros(0, dtype=int)

        # Echter Scan nur für Integration (nicht für Bewertung)
        pts, _, _, tids = self.scanner.scan(cam_pos, target_pos)

        # dist(v)
        if len(self.scan_positions) == 0:
            dist_factor = 1.0
        else:
            last = np.array(self.scan_positions[-1])
            dist = np.linalg.norm(np.array(cam_pos) - last)
            dist_factor = max(0, 1.0 - dist / self.dist_ref)

        score = sur * (0.5 + 0.5 * dist_factor)
        return score, pts, tids

    def generate_candidates(self, n=100):
        ref_pcd = self.scene.mesh.sample_points_uniformly(n)
        points  = np.asarray(ref_pcd.points)
        normals = np.asarray(ref_pcd.normals)

        candidates = []
        for pt, normal in zip(points, normals):
            n_vec = normal / (np.linalg.norm(normal) + 1e-8)
            candidates.append((
                (pt + n_vec * 0.010).tolist(),
                pt.tolist()
            ))
        return candidates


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

    for name, cls in [
        ("Standard Raycasting", SamplingNBV_Standard),
        ("Hierarchisches RT",   SamplingNBV_HRT),
    ]:
        o3d.utility.random.seed(42)
        tsdf = TSDFMap(scanner, voxel_size=0.001)
        planner = cls(scene, scanner, tsdf)
        history = planner.run(
            fixed_scans=5, nbv_scans=40,
            min_gain=0.0001, target_coverage=90.0
        )
        avg_t = np.mean(planner.timing) if planner.timing else 0
        print(f"{name}: {len(history)} Scans, "
              f"{history[-1]:.1f}%, {avg_t:.2f}s/Scan")

    scene.disconnect()