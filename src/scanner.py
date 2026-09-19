import numpy as np
import open3d as o3d

class VirtualScanner:
    def __init__(self, scene):
        self.scene = scene

        # Scanner-Parameter (angelehnt an CEREC Omnicam)
        self.img_width  = 320
        self.img_height = 240
        self.fov        = 70      # Grad — vertikales FOV
        self.near       = 0.005  # 5mm
        self.far        = 0.017  # 17mm

        # Intrinsics berechnen
        self.fy = (self.img_height / 2) / np.tan(np.radians(self.fov / 2))
        self.fx = self.fy  # quadratische Pixel
        self.cx = self.img_width  / 2
        self.cy = self.img_height / 2

        # Open3D Raycast-Scene
        self.o3d_scene = o3d.t.geometry.RaycastingScene()
        mesh_t = o3d.t.geometry.TriangleMesh.from_legacy(scene.mesh)
        self.o3d_scene.add_triangles(mesh_t)

        print(f"Scanner initialisiert (Open3D Raycasting)")
        print(f"FOV: {self.fov}°, Auflösung: {self.img_width}x{self.img_height}")
        print(f"Arbeitsabstand: {self.near*1000:.0f}mm - {self.far*1000:.0f}mm")
        print(f"Intrinsics: fx={self.fx:.1f}, fy={self.fy:.1f}")

    def _get_camera_axes(self, camera_pos, target_pos, up_vector=None):
        """Kamera-Koordinatensystem berechnen"""
        cam_pos = np.array(camera_pos, dtype=np.float64)
        target  = np.array(target_pos, dtype=np.float64)

        forward = target - cam_pos
        forward = forward / np.linalg.norm(forward)

        if up_vector is None:
            up = np.array([0, 0, 1])
            if abs(np.dot(forward, up)) > 0.99:
                up = np.array([0, 1, 0])
        else:
            up = np.array(up_vector, dtype=np.float64)

        right   = np.cross(forward, up)
        right   = right / np.linalg.norm(right)
        up_corr = np.cross(right, forward)

        return forward, right, up_corr

    def get_extrinsic(self, camera_pos, target_pos, up_vector=None):
        """4x4 Extrinsic Matrix (Welt → Kamera) für Open3D TSDF"""
        forward, right, up_corr = self._get_camera_axes(
            camera_pos, target_pos, up_vector
        )
        cam_pos = np.array(camera_pos, dtype=np.float64)

        # Open3D Konvention: X rechts, Y runter, Z vorwärts
        # Unsere Konvention:  right, up_corr, forward
        R = np.array([
            right,          # X = rechts
            -up_corr,       # Y = runter (negiertes up)
            forward         # Z = vorwärts
        ])

        # Translation: Kameraposition in Kamera-Koordinaten
        t = -R @ cam_pos

        extrinsic = np.eye(4)
        extrinsic[:3, :3] = R
        extrinsic[:3,  3] = t

        return extrinsic

    def scan(self, camera_pos, target_pos, up_vector=None):
        """
        Scan von gegebener Kameraposition.
        Gibt zurück: points (N,3), depth_image (H,W), 
                    extrinsic (4,4), triangle_ids (N,)
        """
        cam_pos = np.array(camera_pos, dtype=np.float64)
        forward, right, up_corr = self._get_camera_axes(
            camera_pos, target_pos, up_vector
        )

        fov_v = np.radians(self.fov)
        fov_h = fov_v * self.img_width / self.img_height

        # Rays generieren
        rays = np.zeros(
            (self.img_height, self.img_width, 6), dtype=np.float32
        )
        for v in range(self.img_height):
            for u in range(self.img_width):
                x_ndc = (u / self.img_width  - 0.5) * 2
                y_ndc = (v / self.img_height - 0.5) * 2
                ray_dir = (forward
                        + x_ndc * np.tan(fov_h/2) * right
                        - y_ndc * np.tan(fov_v/2) * up_corr)
                ray_dir = ray_dir / np.linalg.norm(ray_dir)
                rays[v, u, :3] = cam_pos
                rays[v, u, 3:] = ray_dir

        rays_t = o3d.core.Tensor(
            rays.reshape(-1, 6), dtype=o3d.core.Dtype.Float32
        )

        # Raycasting — jetzt auch primitive_ids
        result      = self.o3d_scene.cast_rays(rays_t)
        t_hit       = result['t_hit'].numpy().reshape(
            self.img_height, self.img_width
        )
        prim_ids    = result['primitive_ids'].numpy().reshape(
            self.img_height, self.img_width
        )

        # Maske gültiger Treffer
        mask = (~np.isinf(t_hit)) & (t_hit >= self.near) & (t_hit <= self.far)

        # Tiefenbild
        depth_image = np.zeros(
            (self.img_height, self.img_width), dtype=np.float32
        )
        depth_image[mask] = t_hit[mask]

        # Punkte und Triangle IDs sammeln
        points       = []
        triangle_ids = []
        for v in range(self.img_height):
            for u in range(self.img_width):
                if mask[v, u]:
                    origin    = rays[v, u, :3]
                    direction = rays[v, u, 3:]
                    point     = origin + t_hit[v, u] * direction
                    points.append(point)
                    triangle_ids.append(prim_ids[v, u])

        extrinsic = self.get_extrinsic(camera_pos, target_pos, up_vector)

        pts  = np.array(points)       if points       else np.zeros((0, 3))
        tids = np.array(triangle_ids) if triangle_ids else np.zeros(0, dtype=int)

        return pts, depth_image, extrinsic, tids

if __name__ == "__main__":
    from scene import Scene

    scene   = Scene("models/_UpperJaw.stl")
    scanner = VirtualScanner(scene)

    center   = scene.center
    bbox_min = scene.bbox_min

    cam_y      = bbox_min[1] - 0.010
    cam_pos    = [center[0], cam_y, center[2]]
    target_pos = [center[0], bbox_min[1], center[2]]

    points, depth, extrinsic = scanner.scan(cam_pos, target_pos)
    print(f"Punkte: {len(points)}")
    print(f"Depth min: {depth[depth>0].min()*1000:.1f}mm, max: {depth.max()*1000:.1f}mm")
    print(f"Extrinsic:\n{extrinsic}")

    scene.disconnect()