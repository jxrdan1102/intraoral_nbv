import pybullet as p
import pybullet_data
import numpy as np
import open3d as o3d
import time

class Scene:
    def __init__(self, stl_path, gui=True):
        self.stl_path = stl_path
        self.gui = gui

        # PyBullet starten (nur für Kollision, kein GUI nötig)
        self.client = p.connect(p.DIRECT)  # DIRECT = kein PyBullet-Fenster
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, 0)

        # STL als Kollisionsobjekt laden (nur für Kollisionscheck)
        collision_id = p.createCollisionShape(
            p.GEOM_MESH,
            fileName=stl_path,
            meshScale=[0.001, 0.001, 0.001]  # mm → Meter
        )
        self.jaw_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision_id,
            basePosition=[0, 0, 0]
        )

        # Open3D Mesh laden (für Visualisierung und TSDF)
        self.mesh = o3d.io.read_triangle_mesh(stl_path)
        self.mesh.orient_triangles()
        self.mesh.compute_vertex_normals()
        self.mesh.scale(0.001, center=[0, 0, 0])  # mm → Meter

        # Bounding Box berechnen
        bb = self.mesh.get_axis_aligned_bounding_box()
        self.bbox_min = np.asarray(bb.min_bound)
        self.bbox_max = np.asarray(bb.max_bound)
        self.center   = (self.bbox_min + self.bbox_max) / 2

        print(f"Szene geladen: {stl_path}")
        print(f"Größe: {(self.bbox_max - self.bbox_min) * 1000} mm")
        print(f"Mittelpunkt: {self.center * 1000} mm")

    def visualize(self, extras=[]):
        """Zahnbogen + optionale weitere Geometrien anzeigen"""
        # Mesh einfärben
        self.mesh.paint_uniform_color([0.9, 0.85, 0.7])

        # Koordinatensystem anzeigen
        axes = o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=0.01, origin=self.center
        )

        o3d.visualization.draw_geometries(
            [self.mesh, axes] + extras,
            window_name="Intraoral NBV — Zahnbogen",
            width=1024,
            height=768
        )

    def is_collision_free(self, position):
        """Prüft ob eine Position kollisionsfrei ist"""
        # Kleiner Testkörper an der Position
        test_shape = p.createCollisionShape(
            p.GEOM_SPHERE, radius=0.002  # 2mm Radius
        )
        test_body = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=test_shape,
            basePosition=position
        )
        # Kollision prüfen
        contacts = p.getContactPoints(test_body, self.jaw_id)
        p.removeBody(test_body)
        return len(contacts) == 0

    def disconnect(self):
        p.disconnect()


if __name__ == "__main__":
    scene = Scene("models/_UpperJaw.stl")
    scene.visualize()
    scene.disconnect()