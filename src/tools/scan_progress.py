"""
scan_progress.py — Aufbau des gescannten Ergebnisses (Einfärben + STL/PLY-Export)

Verfolgt, welche Dreiecke des Referenz-Meshes (scene.mesh, Meter) bisher gescannt wurden:
  • colors()  -> Vertex-Farben für die Live-Ansicht
                 ungescannt = dunkel, gescannt = blau -> grün nach Scan-Reihenfolge,
                 Dreiecke des neuesten Scans = gelb
  • export()  -> STL (nur gescannte Fläche, in mm, gleiches Koordinatensystem wie die
                 Kiefer-STLs) und optional PLY mit den Farben der Scan-Reihenfolge

Die Dreiecks-IDs kommen direkt aus VirtualScanner.scan() (tids), identisch zu dem, was
TSDFMap.hit_triangles für die Coverage zählt.
"""

import numpy as np
import open3d as o3d


class ScanProgress:
    GHOST = np.array([0.20, 0.20, 0.26])   # noch nicht gescannt
    C_OLD = np.array([0.15, 0.45, 0.80])   # erste Scans
    C_NEW = np.array([0.30, 0.85, 0.50])   # spätere Scans
    LATEST = np.array([1.00, 0.85, 0.20])  # Dreiecke des neuesten Scans

    def __init__(self, mesh):
        """mesh: o3d.geometry.TriangleMesh – dieselbe Reihenfolge wie scene.mesh."""
        self.V = np.asarray(mesh.vertices)
        self.T = np.asarray(mesh.triangles)
        self.tri_seen = np.zeros(len(self.T), dtype=bool)
        self.vert_scan = np.full(len(self.V), -1, dtype=np.int32)   # Nr. des Scans, der den Vertex zuerst sah
        self.n_scans = 0

    def register(self, tids, scan_no):
        """Neue Dreiecke eines Scans eintragen. Rückgabe: Anzahl neu gesehener Dreiecke."""
        tids = np.asarray(tids)
        ids = np.unique(tids[tids >= 0])
        new = ids[~self.tri_seen[ids]]
        self.tri_seen[new] = True
        if len(new):
            vs = np.unique(self.T[new].ravel())
            vs = vs[self.vert_scan[vs] < 0]
            self.vert_scan[vs] = scan_no
        self.n_scans = max(self.n_scans, scan_no + 1)
        return int(len(new))

    @property
    def seen_fraction(self):
        return float(self.tri_seen.mean()) if len(self.tri_seen) else 0.0

    def colors(self, highlight_latest=True):
        """(N,3) Vertex-Farben der aktuellen Phase."""
        col = np.tile(self.GHOST, (len(self.V), 1))
        seen = self.vert_scan >= 0
        if seen.any():
            last = max(1, self.n_scans - 1)
            t = np.clip(self.vert_scan[seen] / last, 0.0, 1.0)[:, None]
            col[seen] = (1 - t) * self.C_OLD + t * self.C_NEW
            if highlight_latest:
                col[self.vert_scan == self.n_scans - 1] = self.LATEST
        return col

    def submesh(self, scale=1.0, highlight_latest=False):
        """Nur die gescannten Dreiecke als eigenes Mesh (Farben nach Scan-Reihenfolge)."""
        sel = np.where(self.tri_seen)[0]
        m = o3d.geometry.TriangleMesh()
        m.vertices = o3d.utility.Vector3dVector(self.V)
        m.triangles = o3d.utility.Vector3iVector(self.T[sel])
        m.vertex_colors = o3d.utility.Vector3dVector(self.colors(highlight_latest=highlight_latest))
        m.remove_unreferenced_vertices()
        if scale != 1.0:
            m.scale(scale, center=[0, 0, 0])
        m.compute_triangle_normals()
        m.compute_vertex_normals()
        return m

    def export(self, stl_path, ply_path=None):
        """STL (mm) der gescannten Fläche; optional PLY (mm, farbig nach Scan-Reihenfolge).
        Rückgabe: Anzahl exportierter Dreiecke."""
        if not self.tri_seen.any():
            return 0
        m = self.submesh(scale=1000.0)
        o3d.io.write_triangle_mesh(stl_path, m)
        if ply_path:
            o3d.io.write_triangle_mesh(ply_path, m)
        return len(m.triangles)
