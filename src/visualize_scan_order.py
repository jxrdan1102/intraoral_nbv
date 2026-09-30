import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import open3d as o3d
import time

from scene import Scene
from scanner import VirtualScanner
from tsdf_map import TSDFMap
from nbv_planner import NBVPlanner

def visualize_scan_order(method_name, planner, max_scans=None):
    """
    Visualisiert den Scan-Prozess Schritt für Schritt.
    Zeigt nach jedem Scan:
    - Bisherige Punktwolke (blau)
    - Neue Punkte dieses Scans (rot)
    - Scan-Positionen als Kugeln (orange)
    - Trajektorie als Linien
    """
    scene   = planner.scene
    scanner = planner.scanner
    tsdf    = planner.tsdf_map

    # Visualizer aufsetzen
    vis = o3d.visualization.Visualizer()
    vis.create_window(
        window_name=f"NBV Scan-Reihenfolge: {method_name}",
        width=1280, height=720
    )

    # Zahnbogen als transparentes Mesh
    mesh = scene.mesh
    mesh.paint_uniform_color([0.9, 0.85, 0.7])
    vis.add_geometry(mesh)

    # Koordinatensystem
    axes = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=0.01, origin=scene.center
    )
    vis.add_geometry(axes)

    # Kamera-Einstellungen
    ctr = vis.get_view_control()
    ctr.set_zoom(0.5)

    # Scan-Positionen und Trajektorie
    scan_spheres   = []
    traj_lines     = []
    all_pts_pcd    = o3d.geometry.PointCloud()
    current_pts    = o3d.geometry.PointCloud()

    vis.add_geometry(all_pts_pcd)
    vis.add_geometry(current_pts)

    # Feste Route + NBV nacheinander durchführen
    route = planner.get_fixed_route()
    all_positions = []

    def do_scan(cam_pos, target_pos, scan_nr, scan_type="NBV"):
        nonlocal all_pts_pcd, current_pts

        pts, _, _, tids = scanner.scan(cam_pos, target_pos)
        tsdf.integrate(pts, tids)
        all_positions.append(cam_pos)

        cov = tsdf.get_coverage(planner.reachable_triangles)
        print(f"Scan {scan_nr:2d} ({scan_type}): "
              f"{len(pts):6d} Punkte, Coverage: {cov:.1f}%")

        # Neue Punkte rot
        if len(pts) > 0:
            new_pcd = o3d.geometry.PointCloud()
            new_pcd.points = o3d.utility.Vector3dVector(pts)
            new_pcd.paint_uniform_color([1, 0, 0])

            vis.remove_geometry(current_pts, reset_bounding_box=False)
            current_pts = new_pcd
            vis.add_geometry(current_pts, reset_bounding_box=False)

            # Alle Punkte blau aktualisieren
            all_pcd = tsdf.get_pointcloud()
            all_pcd.paint_uniform_color([0.2, 0.4, 1.0])
            vis.remove_geometry(all_pts_pcd, reset_bounding_box=False)
            all_pts_pcd = all_pcd
            vis.add_geometry(all_pts_pcd, reset_bounding_box=False)

        # Scanner-Position als Kugel
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.002)
        sphere.translate(cam_pos)
        color = [1, 0.5, 0] if scan_type == "Route" else [0, 0.8, 0]
        sphere.paint_uniform_color(color)
        vis.add_geometry(sphere, reset_bounding_box=False)
        scan_spheres.append(sphere)

        # Trajektorie als Linie
        if len(all_positions) >= 2:
            points = [all_positions[-2], all_positions[-1]]
            lines  = [[0, 1]]
            colors = [[0.5, 0.5, 0.5]]
            line_set = o3d.geometry.LineSet(
                points=o3d.utility.Vector3dVector(points),
                lines=o3d.utility.Vector2iVector(lines)
            )
            line_set.colors = o3d.utility.Vector3dVector(colors)
            vis.add_geometry(line_set, reset_bounding_box=False)

        # Kurz anzeigen
        vis.poll_events()
        vis.update_renderer()
        time.sleep(0.5)  # 0.5s pro Scan

        return cov

    # Phase 1: Feste Route
    print("\n=== Feste Startroute ===")
    for i, (cam_pos, target_pos, name) in enumerate(route):
        planner.scan_positions.append(cam_pos)
        do_scan(cam_pos, target_pos, i+1, "Route")

    # Phase 2: NBV
    print("\n=== NBV Loop ===")
    scan_nr = len(route) + 1
    for _ in range(max_scans or 40):
        candidates = planner.generate_candidates()
        best_pos, best_target, score, _ = planner.select_nbv(candidates)

        if best_pos is None or score < 0.0001:
            print("Stoppe.")
            break

        pts, _, _, tids = scanner.scan(best_pos, best_target)
        tsdf.integrate(pts, tids)
        planner.scan_positions.append(best_pos)

        cov = do_scan(best_pos, best_target, scan_nr, "NBV")
        scan_nr += 1

        if cov >= 90.0:
            print(f"90% erreicht!")
            break

    print("\nVisualisierung fertig — Fenster schließen zum Beenden")
    vis.run()
    vis.destroy_window()


if __name__ == "__main__":
    o3d.utility.random.seed(42)

    scene   = Scene("models/_UpperJaw.stl")
    scanner = VirtualScanner(scene)
    scanner.voxel_size = 0.001
    tsdf = TSDFMap(scanner, voxel_size=0.001)

    planner = NBVPlanner(scene, scanner, tsdf)

    visualize_scan_order("Baseline NBV", planner, max_scans=40)

    scene.disconnect()