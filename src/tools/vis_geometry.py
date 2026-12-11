"""
vis_geometry.py — Open3D-Geometrien für die Anzeige in open3d_nbv_vis.py

Nur Zeichnen, keine Logik: Arm als Zylinderkette, Omnicam-Handstück, Sichtstrahl, Bodengitter.
"""

import numpy as np
import open3d as o3d

import oral_cavity


def _colored(mesh, color):
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color(color)
    return mesh


def cylinder(a, b, radius, color):
    """Zylinder von Punkt a nach Punkt b (m)."""
    diff = np.asarray(b) - np.asarray(a)
    L = np.linalg.norm(diff)
    if L < 1e-4:
        return None
    cyl = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=L, resolution=16)
    z = diff / L
    up = np.array([0, 0, 1]) if abs(np.dot(z, [0, 0, 1])) < 0.999 else np.array([1, 0, 0])
    x = np.cross(up, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    cyl.rotate(np.column_stack([x, y, z]), center=[0, 0, 0])
    cyl.translate((np.asarray(a) + np.asarray(b)) / 2)
    return _colored(cyl, color)


def sphere(pos, radius, color):
    s = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=12)
    s.translate(pos)
    return _colored(s, color)


# Radius und Farbe je Armsegment (Basis -> Handgelenk)
_SEG_STYLES = [
    (0.038, [0.25, 0.25, 0.25]),
    (0.032, [0.20, 0.45, 0.90]),
    (0.028, [0.25, 0.25, 0.25]),
    (0.028, [0.25, 0.25, 0.25]),
    (0.022, [0.20, 0.45, 0.90]),
    (0.020, [0.25, 0.25, 0.25]),
    (0.018, [0.20, 0.45, 0.90]),
]


def arm(positions):
    """UR5e als Kette aus Zylindern und Gelenkkugeln zwischen den Gliedpositionen."""
    meshes = []
    for i in range(len(positions) - 1):
        r, c = _SEG_STYLES[min(i, len(_SEG_STYLES) - 1)]
        cyl = cylinder(positions[i], positions[i + 1], r, c)
        if cyl:
            meshes.append(cyl)
        meshes.append(sphere(positions[i + 1], r * 1.15, [0.18, 0.18, 0.18]))
    meshes.append(sphere(positions[0], 0.045, [0.18, 0.18, 0.18]))
    return meshes


def scanner(cam, R):
    """Omnicam-Handstück an Fenstermitte cam mit Drehmatrix R (dieselbe Geometrie wie die Kollisionsprüfung)."""
    meshes = []
    for verts, faces, color in oral_cavity.scanner_meshes_local():
        m = o3d.geometry.TriangleMesh()
        m.vertices = o3d.utility.Vector3dVector(oral_cavity.scanner_world(verts, cam, R))
        m.triangles = o3d.utility.Vector3iVector(faces)
        meshes.append(_colored(m, color))
    return meshes


def ray(cam, tgt, color):
    """Sichtstrahl Fenster -> Ziel als Linie."""
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector([cam, tgt])
    ls.lines = o3d.utility.Vector2iVector([[0, 1]])
    ls.colors = o3d.utility.Vector3dVector([color])
    return ls


def ground(z, n=10, step=0.05):
    """Bodengitter in Höhe z (m)."""
    lines, pts = [], []
    for i in range(-n, n + 1):
        pts += [[i * step, -n * step, z], [i * step, n * step, z]]
        pts += [[-n * step, i * step, z], [n * step, i * step, z]]
        k = len(pts)
        lines += [[k - 4, k - 3], [k - 2, k - 1]]
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(pts)
    ls.lines = o3d.utility.Vector2iVector(lines)
    ls.paint_uniform_color([0.5, 0.5, 0.5])
    return ls
