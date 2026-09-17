import numpy as np
import open3d as o3d

class VirtualScanner:
    def __init__(self, scene):
        self.scene = scene

        # Scanner-Parameter (angelehnt an CEREC Omnicam)
        self.img_width  = 320
        self.img_height = 240
        self.fov        = 35      # Grad — vertikales FOV
        self.near       = 0.005  # 5mm
        self.far        = 0.017  # 17mm

        # Open3D Raycast-Scene aufbauen
        self.o3d_scene = o3d.t.geometry.RaycastingScene()
        mesh_t = o3d.t.geometry.TriangleMesh.from_legacy(scene.mesh)
        self.o3d_scene.add_triangles(mesh_t)

        print(f"Scanner initialisiert (Open3D Raycasting)")
        print(f"FOV: {self.fov}°, Auflösung: {self.img_width}x{self.img_height}")
        print(f"Arbeitsabstand: {self.near*1000:.0f}mm - {self.far*1000:.0f}mm")

    def scan(self, camera_pos, target_pos, up_vector=None):
        """
        Tiefenbild von gegebener Kameraposition aufnehmen.
        Gibt Punktwolke zurück.
        """
        cam_pos    = np.array(camera_pos, dtype=np.float64)
        target     = np.array(target_pos, dtype=np.float64)

        # Up-Vektor bestimmen
        forward = target - cam_pos
        forward = forward / np.linalg.norm(forward)

        if up_vector is None:
            up = np.array([0, 0, 1])
            if abs(np.dot(forward, up)) > 0.99:
                up = np.array([0, 1, 0])
        else:
            up = np.array(up_vector, dtype=np.float64)

        # Kamera-Koordinatensystem
        right  = np.cross(forward, up)
        right  = right / np.linalg.norm(right)
        up_corr = np.cross(right, forward)

        # FOV
        fov_v = np.radians(self.fov)
        fov_h = fov_v * self.img_width / self.img_height

        # Rays generieren
        rays = []
        for v in range(self.img_height):
            for u in range(self.img_width):
                x_ndc = (u / self.img_width  - 0.5) * 2
                y_ndc = (v / self.img_height - 0.5) * 2

                ray_dir = (forward
                           + x_ndc * np.tan(fov_h/2) * right
                           - y_ndc * np.tan(fov_v/2) * up_corr)
                ray_dir = ray_dir / np.linalg.norm(ray_dir)
                rays.append(np.concatenate([cam_pos, ray_dir]))

        rays_np = np.array(rays, dtype=np.float32)
        rays_t  = o3d.core.Tensor(rays_np, dtype=o3d.core.Dtype.Float32)

        # Raycasting
        result = self.o3d_scene.cast_rays(rays_t)
        t_hit  = result['t_hit'].numpy().reshape(self.img_height, self.img_width)

        # Punkte berechnen
        points = []
        rays_np = rays_np.reshape(self.img_height, self.img_width, 6)

        for v in range(self.img_height):
            for u in range(self.img_width):
                t = t_hit[v, u]
                if np.isinf(t) or t < self.near or t > self.far:
                    continue
                origin = rays_np[v, u, :3]
                direction = rays_np[v, u, 3:]
                point = origin + t * direction
                points.append(point)

        return np.array(points) if points else np.zeros((0, 3))


if __name__ == "__main__":
    from scene import Scene

    scene   = Scene("models/_UpperJaw.stl")
    scanner = VirtualScanner(scene)

    center   = scene.center
    bbox_min = scene.bbox_min

    # Kamera von vorne (negative Y) auf den Zahnbogen
    cam_y      = bbox_min[1] - 0.010  # 10mm vor der Vorderkante
    cam_pos    = [center[0], cam_y, center[2]]
    target_pos = [center[0], bbox_min[1], center[2]]

    print(f"\nKamera Position: {np.array(cam_pos)*1000} mm")
    print(f"Abstand zur Vorderkante: 10mm")

    points = scanner.scan(cam_pos, target_pos)
    print(f"Punktwolke: {len(points)} Punkte")

    if len(points) > 0:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.paint_uniform_color([1, 0, 0])

        axes = o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=0.01, origin=center
        )
        scene.mesh.paint_uniform_color([0.9, 0.85, 0.7])

        o3d.visualization.draw_geometries(
            [scene.mesh, pcd, axes],
            window_name="Erster Scan von vorne",
            width=1024, height=768
        )
    else:
        print("Keine Punkte")

    scene.disconnect()