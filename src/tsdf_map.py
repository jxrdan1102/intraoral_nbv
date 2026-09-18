import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import open3d as o3d

class TSDFMap:
    def __init__(self, voxel_size=0.001):
        """
        Einfaches Voxelgrid für NBV-Planung.
        voxel_size: Voxelgröße in Metern (0.001 = 1mm)
        """
        self.voxel_size  = voxel_size
        self.scan_count  = 0
        self.all_points  = []  # alle gescannten Punkte

        print(f"Voxelmap initialisiert, Voxelgröße: {voxel_size*1000:.1f}mm")

    def integrate(self, points):
        """Neue Punktwolke integrieren"""
        if len(points) == 0:
            return
        self.all_points.append(points)
        self.scan_count += 1
        total = sum(len(p) for p in self.all_points)
        print(f"Scan {self.scan_count} integriert: {len(points)} neue Punkte, {total} gesamt")

    def get_pointcloud(self):
        """Alle gescannten Punkte als Punktwolke"""
        if not self.all_points:
            return o3d.geometry.PointCloud()

        all_pts = np.vstack(self.all_points)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(all_pts)

        # Voxel-Downsampling um Duplikate zu entfernen
        pcd = pcd.voxel_down_sample(self.voxel_size)
        return pcd

    def get_coverage(self, reference_mesh, threshold=0.001):
        """
        Surface Coverage berechnen.
        Wie viel Prozent des Referenz-Meshs wurde abgedeckt?
        threshold: maximaler Abstand in Metern (1mm)
        """
        if not self.all_points:
            return 0.0

        # Referenz-Mesh sampeln
        ref_pcd = reference_mesh.sample_points_uniformly(number_of_points=10000)
        ref_pts = np.asarray(ref_pcd.points)

        # Gescannte Punkte
        scanned_pcd = self.get_pointcloud()
        if len(scanned_pcd.points) == 0:
            return 0.0

        # Für jeden Referenzpunkt: ist er nah genug an einem gescannten Punkt?
        scanned_tree = o3d.geometry.KDTreeFlann(scanned_pcd)
        covered = 0
        for pt in ref_pts:
            k, idx, dist = scanned_tree.search_radius_vector_3d(pt, threshold)
            if k > 0:
                covered += 1

        coverage = covered / len(ref_pts) * 100
        return coverage


if __name__ == "__main__":
    from scene import Scene
    from scanner import VirtualScanner

    scene   = Scene("models/_UpperJaw.stl")
    scanner = VirtualScanner(scene)
    tsdf    = TSDFMap(voxel_size=0.001)

    center   = scene.center
    bbox_min = scene.bbox_min
    bbox_max = scene.bbox_max

    # Scan 1 — von vorne
    cam_y      = bbox_min[1] - 0.010
    cam_pos    = [center[0], cam_y, center[2]]
    target_pos = [center[0], bbox_min[1], center[2]]

    print("\n--- Scan 1: von vorne ---")
    points, depth, extrinsic = scanner.scan(cam_pos, target_pos)
    tsdf.integrate(points)

    # Scan 2 — von links
    cam_x      = bbox_min[0] - 0.010
    cam_pos2   = [cam_x, center[1], center[2]]
    target_pos2 = [bbox_min[0], center[1], center[2]]

    print("\n--- Scan 2: von links ---")
    points2, depth2, extrinsic2 = scanner.scan(cam_pos2, target_pos2)
    tsdf.integrate(points2)

    # Scan 3 — von rechts
    cam_x3     = bbox_max[0] + 0.010
    cam_pos3   = [cam_x3, center[1], center[2]]
    target_pos3 = [bbox_max[0], center[1], center[2]]

    print("\n--- Scan 3: von rechts ---")
    points3, depth3, extrinsic3 = scanner.scan(cam_pos3, target_pos3)
    tsdf.integrate(points3)

    # Coverage berechnen
    print("\n--- Evaluation ---")
    coverage = tsdf.get_coverage(scene.mesh, threshold=0.001)
    print(f"Surface Coverage: {coverage:.1f}%")

    # Visualisieren
    recon_pcd = tsdf.get_pointcloud()
    recon_pcd.paint_uniform_color([0, 0, 1])

    scene.mesh.paint_uniform_color([0.9, 0.85, 0.7])
    axes = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=0.01, origin=center
    )

    o3d.visualization.draw_geometries(
        [scene.mesh, recon_pcd, axes],
        window_name="Voxelmap nach 3 Scans",
        width=1024, height=768
    )

    scene.disconnect()