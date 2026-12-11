"""
scene.py — lädt die Kiefer (Ground Truth der Simulation)

Scene(stl_path) liest die Oberkiefer-STL und hängt den Unterkiefer passend zur Mundraum-Variante an
(oral_cavity.CONFIG, z. B. LowerJaw_offen.stl). Alles wird von mm in Meter umgerechnet.

  scene.mesh               Ober- + Unterkiefer als ein Open3D-Mesh (Meter); Dreiecke 0..n_upper_triangles-1
                           sind der Oberkiefer, danach der Unterkiefer
  scene.bbox_min/max       Quader um beide Kiefer (der Planer nutzt nur diesen für die Startposen)
  scene.center             Mitte des Quaders
  scene.tag                Kennung für Cache-Dateien, z. B. "both_offen"

Das Mesh benutzt nur die Scanner-Simulation (Raycasting) und die Auswertung, nie der Planer.
"""

import os
import numpy as np
import open3d as o3d

import oral_cavity


class Scene:
    def __init__(self, stl_path, gui=False, scan_lower=None):
        """stl_path: Oberkiefer-STL (mm). scan_lower: Unterkiefer mitscannen
        (None = oral_cavity.SCAN_BOTH_JAWS). gui wird nicht mehr benutzt (Kompatibilität)."""
        self.stl_path = stl_path
        self.scan_lower = oral_cavity.SCAN_BOTH_JAWS if scan_lower is None else bool(scan_lower)
        self.lower_path = oral_cavity.lower_jaw_path() if self.scan_lower else None
        self.tag = f"both_{oral_cavity.CONFIG}" if self.scan_lower else "upper"

        self.mesh = self._load(stl_path)
        self.n_upper_triangles = len(self.mesh.triangles)
        if self.scan_lower:
            self.mesh = self.mesh + self._load(self.lower_path)    # Oberkiefer-Dreiecke zuerst
        self.mesh.compute_vertex_normals()

        bb = self.mesh.get_axis_aligned_bounding_box()
        self.bbox_min = np.asarray(bb.min_bound)
        self.bbox_max = np.asarray(bb.max_bound)
        self.center = (self.bbox_min + self.bbox_max) / 2

        print(f"Szene geladen: {stl_path}"
              + (f" + {os.path.basename(self.lower_path)}" if self.scan_lower else ""))
        print(f"Größe: {(self.bbox_max - self.bbox_min) * 1000} mm")
        print(f"Mittelpunkt: {self.center * 1000} mm")

    @staticmethod
    def _load(path):
        m = o3d.io.read_triangle_mesh(path)
        m.orient_triangles()
        m.scale(0.001, center=[0, 0, 0])                          # mm -> Meter
        return m

    def disconnect(self):
        """Nichts mehr zu tun (früher PyBullet); bleibt für ältere Skripte, die es aufrufen."""
        pass
