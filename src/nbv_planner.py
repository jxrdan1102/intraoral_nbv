import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import open3d as o3d

class NBVPlanner:
    def __init__(self, scene, scanner, tsdf_map):
        self.scene    = scene
        self.scanner  = scanner
        self.tsdf_map = tsdf_map

        self.bbox_min = scene.bbox_min
        self.bbox_max = scene.bbox_max
        self.center   = scene.center

        self.scan_positions  = []
        self.total_triangles = len(np.asarray(scene.mesh.triangles))

        # Erreichbare Dreiecke vorab berechnen
        print("Berechne erreichbare Dreiecke (einmalig)...")
        self.reachable_triangles = self._compute_reachable_triangles()
        print(f"Erreichbar: {len(self.reachable_triangles)} / "
            f"{self.total_triangles} Dreiecke "
            f"({len(self.reachable_triangles)/self.total_triangles*100:.1f}%)")

    def _compute_reachable_triangles(self, n_positions=100):
        """
        Vorab berechnen welche Dreiecke überhaupt erreichbar sind.
        Macht einen dichten Scan von vielen Positionen rund um das Mesh.
        """
        ref_pcd = self.scene.mesh.sample_points_uniformly(n_positions)
        points  = np.asarray(ref_pcd.points)
        normals = np.asarray(ref_pcd.normals)

        reachable = set()
        for pt, normal in zip(points, normals):
            n = normal / (np.linalg.norm(normal) + 1e-8)
            cam_pos    = (pt + n * 0.010).tolist()
            target_pos = pt.tolist()

            _, _, _, tids = self.scanner.scan(cam_pos, target_pos)
            valid = tids[tids >= 0]
            reachable.update(valid.tolist())

        return reachable
    
    # ─── FESTE STARTROUTE ────────────────────────────────────────────────────

    def get_fixed_route(self):
        """
        Feste Startroute aus gleichmäßig verteilten Oberflächenpunkten.
        Garantiert dass alle Positionen tatsächlich Oberfläche treffen.
        """
        # Mesh in 5 Regionen aufteilen und aus jeder einen Punkt nehmen
        # Region 1: vorne (niedrige Y-Werte)
        # Region 2: links (niedrige X-Werte)  
        # Region 3: rechts (hohe X-Werte)
        # Region 4: hinten-links (hohe Y, niedrige X)
        # Region 5: hinten-rechts (hohe Y, hohe X)

        points  = np.asarray(self.scene.mesh.vertices)
        normals = np.asarray(self.scene.mesh.vertex_normals)
        c = self.center

        regions = [
            # (Bedingung, Name)
            (points[:, 1] < c[1] * 0.5,                              "vorne"),
            (points[:, 0] < c[0] - 0.015,                            "links"),
            (points[:, 0] > c[0] + 0.015,                            "rechts"),
            ((points[:, 1] > c[1]) & (points[:, 0] < c[0]),          "hinten-links"),
            ((points[:, 1] > c[1]) & (points[:, 0] >= c[0]),         "hinten-rechts"),
        ]

        route = []
        for mask, name in regions:
            if mask.sum() == 0:
                continue

            # Mittelpunkt der Region
            region_pts = points[mask]
            region_nrm = normals[mask]

            # Punkt nehmen der am nächsten am Regionsmittelpunkt liegt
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
        """Feste Startroute abfahren"""
        print("\n=== Feste Startroute ===\n")
        route = self.get_fixed_route()

        for cam_pos, target_pos, name in route:
            print(f"Scan: {name}")
            pts, depth, ext, tids = self.scanner.scan(cam_pos, target_pos)
            print(f"  Punkte: {len(pts)}")

            self.tsdf_map.integrate(pts, tids)
            self.scan_positions.append(cam_pos)

            coverage = self.tsdf_map.get_coverage(self.reachable_triangles)
            print(f"  Coverage: {coverage:.1f}%\n")

        print(f"Startroute fertig — Coverage: "
              f"{self.tsdf_map.get_coverage(self.reachable_triangles):.1f}%\n")

    # ─── NBV-LOOP ─────────────────────────────────────────────────────────────

    def generate_candidates(self, n=36):
        """Kandidaten aus Oberflächennormalen"""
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
        """Bewertungsfunktion — neue Voxel"""
        pts, _, _, _ = self.scanner.scan(cam_pos, target_pos)
        if len(pts) == 0:
            return 0, pts, np.zeros(0, dtype=int)

        score = self.tsdf_map.count_new_voxels(pts)
        return score, pts, np.zeros(len(pts), dtype=int)

    def select_nbv(self, candidates):
        """Besten Kandidaten auswählen"""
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
                print(f"  {i+1}/{len(candidates)}, bester Score: {best_score}")

        return best_pos, best_target, best_score, best_pts

    def run_nbv(self, max_scans=50, min_gain=10):
        """NBV-Loop nach der festen Startroute"""
        print(f"\n=== NBV Loop (max {max_scans} Scans) ===\n")
        coverage_history = []

        for scan_nr in range(max_scans):
            print(f"--- NBV Iteration {scan_nr + 1} ---")

            candidates       = self.generate_candidates()
            best_pos, best_target, score, pts = self.select_nbv(candidates)

            if best_pos is None or score < min_gain:
                print(f"Kein guter Kandidat (Score: {score}), stoppe.")
                break

            print(f"NBV Position: {np.array(best_pos)*1000} mm")
            print(f"Score: {score} neue Voxel")

            # Echter Scan mit triangle_ids
            pts, _, _, tids = self.scanner.scan(best_pos, best_target)
            self.tsdf_map.integrate(pts, tids)
            self.scan_positions.append(best_pos)

            coverage = self.tsdf_map.get_coverage(self.reachable_triangles)
            coverage_history.append(coverage)
            print(f"Coverage: {coverage:.1f}%\n")

        return coverage_history

    def run(self, fixed_scans=5, nbv_scans=50, min_gain=10):
        """
        Kombinierter Ansatz:
        1. Feste Startroute
        2. NBV Loop
        """
        coverage_history = []

        # Phase 1: Feste Route
        self.run_fixed_route()
        coverage_history.append(
            self.tsdf_map.get_coverage(self.reachable_triangles)
        )

        # Phase 2: NBV
        nbv_coverage = self.run_nbv(max_scans=nbv_scans, min_gain=min_gain)
        coverage_history.extend(nbv_coverage)

        return coverage_history


if __name__ == "__main__":
    from scene import Scene
    from scanner import VirtualScanner
    from tsdf_map import TSDFMap
    import matplotlib
    matplotlib.use('Agg')  # kein Fenster für Plot
    import matplotlib.pyplot as plt

    scene   = Scene("models/_UpperJaw.stl")
    scanner = VirtualScanner(scene)
    scanner.voxel_size = 0.001
    tsdf    = TSDFMap(voxel_size=0.001)

    planner = NBVPlanner(scene, scanner, tsdf)
    coverage_history = planner.run(fixed_scans=5, nbv_scans=50)

    # Plot
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(coverage_history)+1),
             coverage_history, 'b-o', linewidth=2)
    plt.axvline(x=5.5, color='r', linestyle='--',
                label='Ende Startroute / Start NBV')
    plt.xlabel("Anzahl Scans")
    plt.ylabel("Surface Coverage (%)")
    plt.title("Kombinierter Ansatz: Feste Route + NBV")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("results/coverage_combined.png", dpi=150)
    print("Plot gespeichert: results/coverage_combined.png")

    # Finale Visualisierung
    recon_pcd = tsdf.get_pointcloud()
    recon_pcd.paint_uniform_color([0, 0, 1])

    visited = []
    for pos in planner.scan_positions:
        s = o3d.geometry.TriangleMesh.create_sphere(radius=0.002)
        s.translate(pos)
        s.paint_uniform_color([1, 0, 0])
        visited.append(s)

    scene.mesh.paint_uniform_color([0.9, 0.85, 0.7])
    axes = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=0.01, origin=scene.center
    )

    o3d.visualization.draw_geometries(
        [scene.mesh, recon_pcd, axes] + visited,
        window_name="Kombinierter Ansatz — Ergebnis",
        width=1024, height=768
    )

    scene.disconnect()