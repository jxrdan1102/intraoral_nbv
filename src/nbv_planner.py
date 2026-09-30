import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import open3d as o3d
import time
import pickle


class NBVPlanner:
    def __init__(self, scene, scanner, tsdf_map):
        self.scene    = scene
        self.scanner  = scanner
        self.tsdf_map = tsdf_map

        self.bbox_min = scene.bbox_min
        self.bbox_max = scene.bbox_max
        self.center   = scene.center

        self.scan_positions  = []
        self.timing          = []
        self.total_triangles = len(np.asarray(scene.mesh.triangles))

        # Erreichbare Dreiecke vorab berechnen (mit Cache)
        print("Berechne erreichbare Dreiecke (einmalig)...")
        self.reachable_triangles = self._compute_reachable_triangles()
        print(f"Erreichbar: {len(self.reachable_triangles)} / "
              f"{self.total_triangles} Dreiecke "
              f"({len(self.reachable_triangles)/self.total_triangles*100:.1f}%)")

        print(f"NBV Planner initialisiert")
        print(f"Referenz-Mesh: {self.total_triangles} Dreiecke")

    def _compute_reachable_triangles(self, n_positions=200):
        """Vorab berechnen welche Dreiecke erreichbar sind (mit Cache)."""
        cache_path = "results/reachable_triangles.pkl"

        if os.path.exists(cache_path):
            with open(cache_path, 'rb') as f:
                reachable = pickle.load(f)
            print(f"  Cache geladen: {len(reachable)} erreichbare Dreiecke")
            return reachable

        print(f"  Berechne {n_positions} Positionen...")
        ref_pcd = self.scene.mesh.sample_points_uniformly(n_positions)
        points  = np.asarray(ref_pcd.points)
        normals = np.asarray(ref_pcd.normals)

        reachable = set()
        for i, (pt, normal) in enumerate(zip(points, normals)):
            n = normal / (np.linalg.norm(normal) + 1e-8)
            cam_pos    = (pt + n * 0.010).tolist()
            target_pos = pt.tolist()
            _, _, _, tids = self.scanner.scan(cam_pos, target_pos)
            reachable.update(tids[tids >= 0].tolist())
            if (i + 1) % 10 == 0:
                print(f"  {i+1}/{n_positions}")

        os.makedirs("results", exist_ok=True)
        with open(cache_path, 'wb') as f:
            pickle.dump(reachable, f)
        print(f"  Cache gespeichert: {len(reachable)} erreichbare Dreiecke")
        return reachable

    # ── FESTE STARTROUTE ──────────────────────────────────────────────────────

    def get_fixed_route(self):
        """
        Feste Startroute aus gleichmäßig verteilten Oberflächenpunkten.
        5 Regionen: vorne, links, rechts, hinten-links, hinten-rechts.
        """
        points  = np.asarray(self.scene.mesh.vertices)
        normals = np.asarray(self.scene.mesh.vertex_normals)
        c = self.center

        regions = [
            (points[:, 1] < c[1] * 0.5,                     "vorne"),
            (points[:, 0] < c[0] - 0.015,                   "links"),
            (points[:, 0] > c[0] + 0.015,                   "rechts"),
            ((points[:, 1] > c[1]) & (points[:, 0] < c[0]), "hinten-links"),
            ((points[:, 1] > c[1]) & (points[:, 0] >= c[0]),"hinten-rechts"),
        ]

        route = []
        for mask, name in regions:
            if mask.sum() == 0:
                continue
            region_pts = points[mask]
            region_nrm = normals[mask]
            region_center = region_pts.mean(axis=0)
            dists = np.linalg.norm(region_pts - region_center, axis=1)
            idx = dists.argmin()

            pt = region_pts[idx]
            n  = region_nrm[idx]
            n  = n / (np.linalg.norm(n) + 1e-8)

            cam_pos    = (pt + n * 0.010).tolist()
            target_pos = pt.tolist()
            route.append((cam_pos, target_pos, name))

        return route

    def run_fixed_route(self):
        """Feste Startroute mit Kinematik-Check"""
        import time
        print("\n=== Feste Startroute (mit Arm) ===\n")
        route = self.get_fixed_route()
        prev_arm_pos = None

        for cam_pos, target_pos, name in route:
            t_start = time.time()
            print(f"Scan: {name}")

            # NEU:
            pts, depth, extrinsic, tids = self.scanner.scan(cam_pos, target_pos)
            self.tsdf_map.integrate(pts, depth, extrinsic, tids)
            self.scan_positions.append(cam_pos)

            t_elapsed = time.time() - t_start
            self.timing.append(t_elapsed)

            cov = self.tsdf_map.get_coverage(self.reachable_triangles)
            print(f"  Coverage: {cov:.1f}%, Zeit: {t_elapsed:.1f}s\n")

        print(f"Startroute fertig — "
            f"Coverage: "
            f"{self.tsdf_map.get_coverage(self.reachable_triangles):.1f}%\n")

    # ── NBV KANDIDATEN ────────────────────────────────────────────────────────

    def generate_candidates(self, n=100):
        """Kandidaten aus Oberflächennormalen."""
        ref_pcd = self.scene.mesh.sample_points_uniformly(
            number_of_points=n
        )
        points  = np.asarray(ref_pcd.points)
        normals = np.asarray(ref_pcd.normals)

        candidates = []
        for pt, normal in zip(points, normals):
            n_vec = normal / (np.linalg.norm(normal) + 1e-8)
            cam_pos    = (pt + n_vec * 0.010).tolist()
            target_pos = pt.tolist()
            candidates.append((cam_pos, target_pos))

        return candidates

    def score_candidate(self, cam_pos, target_pos):
        """Baseline Bewertungsfunktion — neue Voxel zählen."""
        pts, _, _, tids = self.scanner.scan(cam_pos, target_pos)
        if len(pts) == 0:
            return 0, pts, tids

        score = self.tsdf_map.count_new_voxels(pts)
        score_norm = score / (self.scanner.img_width * self.scanner.img_height)
        return score_norm, pts, tids

    def select_nbv(self, candidates):
        """Besten Kandidaten auswählen."""
        best_score  = -1
        best_pos    = None
        best_target = None
        best_pts    = None

        print(f"Bewerte {len(candidates)} Kandidaten...")

        for i, (cam_pos, target_pos) in enumerate(candidates):
            # Bereits besuchte Positionen überspringen
            too_close = any(
                np.linalg.norm(np.array(cam_pos) - np.array(v)) < 0.005
                for v in self.scan_positions
            )
            if too_close:
                continue

            score, pts, _ = self.score_candidate(cam_pos, target_pos)

            if score > best_score:
                best_score  = score
                best_pos    = cam_pos
                best_target = target_pos
                best_pts    = pts

            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{len(candidates)}, "
                      f"bester Score: {best_score}")

        return best_pos, best_target, best_score, best_pts

    # ── NBV LOOP ──────────────────────────────────────────────────────────────

    def run_nbv(self, max_scans=40, min_gain=0.0001, target_coverage=90.0):
        """NBV-Loop."""
        print(f"\n=== NBV Loop "
              f"(max {max_scans} Scans, Ziel: {target_coverage}%) ===\n")
        coverage_history = []

        for scan_nr in range(max_scans):
            print(f"--- NBV Iteration {scan_nr + 1} ---")
            t_start = time.time()

            candidates = self.generate_candidates()
            best_pos, best_target, score, pts = self.select_nbv(candidates)

            if best_pos is None or score < min_gain:
                print(f"Kein guter Kandidat (Score: {score}), stoppe.")
                break

            pts, depth, extrinsic, tids = self.scanner.scan(best_pos, best_target)
            self.tsdf_map.integrate(pts, depth, extrinsic, tids)
            self.scan_positions.append(best_pos)

            t_elapsed = time.time() - t_start
            self.timing.append(t_elapsed)

            cov = self.tsdf_map.get_coverage(self.reachable_triangles)
            coverage_history.append(cov)
            print(f"Coverage: {cov:.1f}%, Zeit: {t_elapsed:.1f}s\n")

            if cov >= target_coverage:
                print(f"Ziel {target_coverage}% erreicht!")
                break

        return coverage_history

    # ── HAUPT-LOOP ────────────────────────────────────────────────────────────

    def run(self, fixed_scans=5, nbv_scans=40,
            min_gain=0.001, target_coverage=90.0):
        """
        Kombinierter Ansatz:
        1. Feste Startroute (wenn fixed_scans > 0)
        2. NBV Loop
        """
        self.timing = []
        coverage_history = []

        # Phase 1: Feste Route
        if fixed_scans > 0:
            self.run_fixed_route()
            cov = self.tsdf_map.get_coverage(self.reachable_triangles)
            coverage_history.append(cov)

            if cov >= target_coverage:
                print(f"Ziel bereits nach Startroute erreicht!")
                return coverage_history
        else:
            print("Keine feste Startroute — direkt NBV\n")

        # Phase 2: NBV
        nbv_coverage = self.run_nbv(
            max_scans=nbv_scans,
            min_gain=min_gain,
            target_coverage=target_coverage
        )
        coverage_history.extend(nbv_coverage)
        return coverage_history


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
    tsdf = TSDFMap(scanner, voxel_size=0.001)

    planner = NBVPlanner(scene, scanner, tsdf)
    coverage_history = planner.run(
        fixed_scans=5,
        nbv_scans=40,
        min_gain=0.0001,
        target_coverage=90.0
    )

    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(coverage_history)+1),
             coverage_history, 'b-o', linewidth=2)
    plt.axvline(x=5.5, color='r', linestyle='--',
                label='Ende Startroute / Start NBV')
    plt.axhline(y=90, color='gray', linestyle=':',
                label='Ziel: 90%')
    plt.xlabel("Anzahl Scans")
    plt.ylabel("Surface Coverage (%)")
    plt.title("Baseline NBV")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("results/coverage_baseline.png", dpi=150)
    print("Plot gespeichert: results/coverage_baseline.png")

    scene.disconnect()