import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import open3d as o3d

class TSDFMap:
    def __init__(self, voxel_size=0.001):
        self.voxel_size    = voxel_size
        self.scan_count    = 0
        self.all_points    = []
        self.known_voxels  = set()  # Voxel-Indizes als Set
        self.hit_triangles = set()  # getroffene Dreiecke (für Coverage)

        print(f"Voxelmap initialisiert, Voxelgröße: {voxel_size*1000:.1f}mm")

    def integrate(self, points, triangle_ids=None):
        """
        Punktwolke integrieren.
        points:       numpy array (N, 3)
        triangle_ids: numpy array (N,) — welche Dreiecke getroffen wurden
        """
        if len(points) == 0:
            return

        # Punkte speichern
        self.all_points.append(points)

        # Voxel-Set aktualisieren
        voxel_indices = set(
            map(tuple, np.floor(points / self.voxel_size).astype(int))
        )
        self.known_voxels.update(voxel_indices)

        # Getroffene Dreiecke speichern
        if triangle_ids is not None:
            valid = triangle_ids[triangle_ids >= 0]
            self.hit_triangles.update(valid.tolist())

        self.scan_count += 1
        total = sum(len(p) for p in self.all_points)
        print(f"Scan {self.scan_count}: {len(points)} neue Punkte, "
              f"{len(self.known_voxels)} bekannte Voxel, "
              f"{len(self.hit_triangles)} getroffene Dreiecke")

    def count_new_voxels(self, points):
        """Wie viele neue Voxel würden diese Punkte hinzufügen?"""
        if len(points) == 0:
            return 0
        new_voxels = set(
            map(tuple, np.floor(points / self.voxel_size).astype(int))
        )
        return len(new_voxels - self.known_voxels)

    def get_pointcloud(self):
        """Alle gescannten Punkte als Punktwolke"""
        if not self.all_points:
            return o3d.geometry.PointCloud()
        all_pts = np.vstack(self.all_points)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(all_pts)
        pcd = pcd.voxel_down_sample(self.voxel_size)
        return pcd

    def get_coverage(self, reachable_triangles):
        """Coverage als Anteil getroffener vs erreichbarer Dreiecke"""
        if len(reachable_triangles) == 0:
            return 0.0
        return len(self.hit_triangles) / len(reachable_triangles) * 100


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