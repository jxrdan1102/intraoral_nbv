import open3d as o3d
import numpy as np

mesh = o3d.io.read_triangle_mesh("models/_UpperJaw.stl")
mesh.orient_triangles()
mesh.compute_vertex_normals()
mesh.scale(0.001, center=[0, 0, 0])

bb = mesh.get_axis_aligned_bounding_box()
center = (bb.min_bound + bb.max_bound) / 2

scene = o3d.t.geometry.RaycastingScene()
mesh_t = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
scene.add_triangles(mesh_t)

# Kamera von vorne (negative Y Richtung) auf den Zahnbogen
# Zahnbogen Y: -0.005 bis 0.062
# Kamera bei Y = -0.005 - 0.010 = 15mm vor dem Zahnbogen
cam_y   = bb.min_bound[1] - 0.010  # 10mm vor der Vorderkante
cam_pos = np.array([center[0], cam_y, center[2]])
target  = np.array([center[0], bb.min_bound[1], center[2]])

print(f"Kamera Position: {cam_pos * 1000} mm")
print(f"Ziel: {target * 1000} mm")
print(f"Abstand: {(target[1] - cam_y) * 1000:.1f} mm")

# Einzelstrahl testen
direction = target - cam_pos
direction = direction / np.linalg.norm(direction)

ray = np.array([[*cam_pos, *direction]], dtype=np.float32)
rays_t = o3d.core.Tensor(ray, dtype=o3d.core.Dtype.Float32)
result = scene.cast_rays(rays_t)
t = result['t_hit'].numpy()[0]

if not np.isinf(t):
    hit = cam_pos + t * direction
    print(f"Treffer bei t={t*1000:.1f}mm: {hit*1000} mm")
else:
    print("Kein Treffer")