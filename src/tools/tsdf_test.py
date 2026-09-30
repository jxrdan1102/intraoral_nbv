import open3d as o3d
import numpy as np

# STL laden
print("Lade STL...")
mesh = o3d.io.read_triangle_mesh("models/_UpperJaw.stl")
mesh.compute_vertex_normals()
print(f"Dreiecke: {len(mesh.triangles)}")
print(f"Vertices: {len(mesh.vertices)}")

# Bounding Box anzeigen
bb = mesh.get_axis_aligned_bounding_box()
print(f"Bounding Box: {bb.min_bound} bis {bb.max_bound}")
print(f"Größe: {bb.get_extent()} mm")

# TSDF Volume erstellen
# voxel_length: Auflösung in Metern (1mm = 0.001)
# sdf_trunc: Truncation distance (typisch 4x voxel_length)
tsdf = o3d.pipelines.integration.ScalableTSDFVolume(
    voxel_length=0.001,   # 1mm Auflösung
    sdf_trunc=0.004,      # 4mm Truncation
    color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8
)

print("TSDF Volume erstellt")
print("Voxel-Größe: 1mm")

# Mesh visualisieren zum Prüfen
o3d.visualization.draw_geometries(
    [mesh],
    window_name="Zahnbogen - STL",
    width=800,
    height=600
)