import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import open3d as o3d


class TSDFMap:
    def __init__(self, scanner, voxel_size=0.001, sdf_trunc=0.004):
        self.voxel_size = voxel_size
        self.sdf_trunc  = sdf_trunc
        self.scan_count = 0

        # Echtes TSDF-Volume
        self.volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=voxel_size,
            sdf_trunc=sdf_trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.Gray32,
        )

        # Intrinsics vom Scanner übernehmen
        self.intrinsics = o3d.camera.PinholeCameraIntrinsic(
            int(scanner.img_width),
            int(scanner.img_height),
            float(scanner.fx),
            float(scanner.fy),
            float(scanner.cx),
            float(scanner.cy),
        )

        # Schnelle Voxel-Strukturen (für Scoring & Coverage)
        self.known_voxels  = set()
        self.hit_triangles = set()
        self.all_points    = []

        print(f"TSDFMap initialisiert")
        print(f"  Voxelgröße: {voxel_size*1000:.1f}mm, Truncation: {sdf_trunc*1000:.1f}mm")

    def integrate(self, pts, depth_image, extrinsic, triangle_ids=None):
        # 1. Echtes TSDF-Update
        H, W = depth_image.shape
        depth_mm  = (depth_image * 1000.0).astype(np.float32)
        depth_o3d = o3d.geometry.Image(depth_mm)
        gray      = np.full((H, W), 0.8, dtype=np.float32)
        gray_o3d  = o3d.geometry.Image(gray)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            gray_o3d, depth_o3d,
            depth_scale=1000.0,
            depth_trunc=self.sdf_trunc * 10,
            convert_rgb_to_intensity=True,
        )
        self.volume.integrate(rgbd, self.intrinsics, extrinsic)

        # 2. Voxel-Set für Scoring
        if len(pts) > 0:
            self.all_points.append(pts)
            voxels = set(map(tuple, np.floor(pts / self.voxel_size).astype(int)))
            self.known_voxels.update(voxels)

        # 3. Triangle-Set für Coverage
        if triangle_ids is not None and len(triangle_ids) > 0:
            valid = triangle_ids[triangle_ids >= 0]
            self.hit_triangles.update(valid.tolist())

        self.scan_count += 1

    def count_new_voxels(self, pts):
        if len(pts) == 0:
            return 0
        candidate_voxels = set(map(tuple, np.floor(pts / self.voxel_size).astype(int)))
        return len(candidate_voxels - self.known_voxels)

    def get_coverage(self, reachable_triangles):
        if len(reachable_triangles) == 0:
            return 0.0
        seen = self.hit_triangles & reachable_triangles
        return len(seen) / len(reachable_triangles) * 100.0

    def get_pointcloud(self):
        try:
            pcd = self.volume.extract_point_cloud()
            if len(pcd.points) > 0:
                return pcd
        except Exception as e:
            print(f"  TSDF-Punktwolke fehlgeschlagen ({e}), Fallback")
        if self.all_points:
            all_pts = np.vstack(self.all_points)
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(all_pts)
            return pcd.voxel_down_sample(self.voxel_size)
        return o3d.geometry.PointCloud()

    def get_mesh(self):
        try:
            mesh = self.volume.extract_triangle_mesh()
            mesh.compute_vertex_normals()
            return mesh
        except Exception as e:
            print(f"  TSDF-Mesh fehlgeschlagen: {e}")
            return o3d.geometry.TriangleMesh()