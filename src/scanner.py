"""
scanner.py — simulierter Intraoralscanner, angelehnt an die CEREC Omnicam

Omnicam-Daten (Quellen):
  • Messfeld ca. 16,1 x 16,2 mm, Messprinzip Triangulation          (medizinio.de, Produktseite Omnicam)
  • Scantiefe ("focal depth") 0–15 mm vor dem Scanfenster            (dentalcommunity.com.au, CEREC Omnicam)
  • Kopf (Spitze) 16 x 16 mm                                         (BMC Oral Health 2024, Tab. 1)

Modell:
  • Lochkamera, deren Projektionszentrum PROJ_CENTER_BEHIND_MM hinter dem Scanfenster liegt. Dadurch ist
    das Messfeld nahezu konstant (in der Mitte des Tiefenbereichs 16,1 x 16,2 mm, am Fenster etwas
    kleiner, am Ende etwas größer). Der genaue Strahlengang der Omnicam ist nicht veröffentlicht –
    das ist eine Annahme.
  • Gemessen wird nur zwischen Fenster und Fenster + 15 mm. Die Strahlen starten am Fenster.
  • cam_pos = Mitte des Scanfensters (wie in oral_cavity), target_pos legt die Blickrichtung fest.
  • Strahlen und TSDF verwenden DIESELBEN Intrinsics; das Tiefenbild enthält z-Tiefen bezogen auf das
    Projektionszentrum (so erwartet es Open3D). Die alte Version hatte hier zwei Fehler
    (horizontaler Öffnungswinkel passte nicht zu den Intrinsics, Strahllänge statt z-Tiefe).
  • Treffer auf Weichgewebe zählen nicht als Scandaten (Gewebe verdeckt nur).
"""

import numpy as np
import open3d as o3d


class VirtualScanner:
    NAME                  = "omnicam"
    FIELD_MM              = (16.1, 16.2)   # Messfeld Breite x Höhe (Mitte des Tiefenbereichs)
    DEPTH_RANGE_MM        = (0.0, 15.0)    # Messbereich vor dem Scanfenster
    PROJ_CENTER_BEHIND_MM = 60.0           # Annahme: fast telezentrisch
    IMG_SIZE              = (240, 240)     # Breite, Höhe (quadratisch wie das Messfeld)
    DEPTH_NOISE_MM        = 0.0            # optional: Messrauschen entlang des Strahls (σ in mm)
    # Güteprüfung (aus, Standard = wie bisher):
    FILTER_MAX_ANGLE_DEG  = 0.0            # Pixel mit flacherem Einfallswinkel verwerfen (aus dem Tiefenbild geschätzt), 0 = aus
    FILTER_EDGE_MM        = 0.0            # Pixel an Tiefensprüngen verwerfen (2. Differenz in mm), 0 = aus

    def __init__(self, scene, seed=0):
        self.scene = scene
        self.rng = np.random.default_rng(seed)

        self.img_width, self.img_height = self.IMG_SIZE
        self.d_center = self.PROJ_CENTER_BEHIND_MM * 1e-3                 # Zentrum -> Fenster
        self.win_near = self.DEPTH_RANGE_MM[0] * 1e-3                     # ab Fenster
        self.win_far  = self.DEPTH_RANGE_MM[1] * 1e-3
        z_mid = self.d_center + 0.5 * (self.win_near + self.win_far)
        self.fx = self.img_width  * z_mid / (self.FIELD_MM[0] * 1e-3)
        self.fy = self.img_height * z_mid / (self.FIELD_MM[1] * 1e-3)
        self.cx = self.img_width  / 2.0
        self.cy = self.img_height / 2.0
        self.z_near = self.d_center + self.win_near                       # z-Tiefen ab Zentrum
        self.z_far  = self.d_center + self.win_far
        self.depth_trunc = self.z_far + 0.002                             # für die TSDF-Integration

        # nur für die älteren Algorithmen (nbv_sampling): Abstände ab Fenster, Öffnungswinkel
        self.near = max(self.win_near, 0.0005)
        self.far  = self.win_far
        self.fov  = float(np.degrees(2 * np.arctan(0.5 * self.img_height / self.fy)))

        # Strahlrichtungen im Kamerasystem (x rechts, y runter, z vorwärts), Pixelmitten auf ganzen Zahlen
        u = np.arange(self.img_width, dtype=np.float64)
        v = np.arange(self.img_height, dtype=np.float64)
        U, V = np.meshgrid(u, v)
        d = np.stack([(U - self.cx) / self.fx, (V - self.cy) / self.fy, np.ones_like(U)], axis=-1)
        self._dirs_cam = d / np.linalg.norm(d, axis=-1, keepdims=True)    # (H, W, 3)

        # Raycast-Szene: Kiefer + Verdecker (Weichgewebe)
        self.o3d_scene = o3d.t.geometry.RaycastingScene()
        self.jaw_geom_id = self.o3d_scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(scene.mesh))
        self.occluder_ids = []
        try:
            import oral_cavity
            if oral_cavity.OCCLUDE_SCANS:
                for occ in oral_cavity.get_occluder_meshes_t():
                    self.occluder_ids.append(self.o3d_scene.add_triangles(occ))
                print(f"Mundraum-Verdeckung aktiv ({oral_cavity.CONFIG})")
        except FileNotFoundError as e:
            print(f"Mundraum-Verdeckung deaktiviert: {e}")

        w0 = self.FIELD_MM[0] * self.z_near / z_mid
        w1 = self.FIELD_MM[0] * self.z_far / z_mid
        print("Scanner initialisiert: CEREC Omnicam (Modell)")
        print(f"  Messfeld {self.FIELD_MM[0]:.1f} x {self.FIELD_MM[1]:.1f} mm (Mitte), "
              f"{w0:.1f} mm am Fenster … {w1:.1f} mm bei {self.DEPTH_RANGE_MM[1]:.0f} mm")
        print(f"  Messbereich {self.DEPTH_RANGE_MM[0]:.0f}–{self.DEPTH_RANGE_MM[1]:.0f} mm vor dem Fenster, "
              f"Auflösung {self.img_width}x{self.img_height}")

    # ── Geometrie ─────────────────────────────────────────────────────────────

    def _get_camera_axes(self, camera_pos, target_pos, up_vector=None):
        """forward, right, up (Welt). Bild-x = right, Bild-y = -up."""
        cam_pos = np.array(camera_pos, dtype=np.float64)
        forward = np.array(target_pos, dtype=np.float64) - cam_pos
        forward = forward / np.linalg.norm(forward)
        if up_vector is None:
            up = np.array([0.0, 0.0, 1.0])
            if abs(np.dot(forward, up)) > 0.99:
                up = np.array([0.0, 1.0, 0.0])
        else:
            up = np.array(up_vector, dtype=np.float64)
        right = np.cross(forward, up)
        right = right / np.linalg.norm(right)
        up_corr = np.cross(right, forward)
        return forward, right, up_corr

    def center_pos(self, camera_pos, target_pos, up_vector=None):
        """Projektionszentrum (Welt) = Fenstermitte - d_center * Blickrichtung."""
        fwd, _, _ = self._get_camera_axes(camera_pos, target_pos, up_vector)
        return np.asarray(camera_pos, dtype=np.float64) - self.d_center * fwd

    def get_extrinsic(self, camera_pos, target_pos, up_vector=None):
        """4x4 Welt -> Kamera (Projektionszentrum), Open3D-Konvention (x rechts, y runter, z vorwärts)."""
        forward, right, up_corr = self._get_camera_axes(camera_pos, target_pos, up_vector)
        R = np.array([right, -up_corr, forward])
        c = np.asarray(camera_pos, dtype=np.float64) - self.d_center * forward
        E = np.eye(4)
        E[:3, :3] = R
        E[:3, 3] = -R @ c
        return E

    def project(self, points, camera_pos, target_pos, up_vector=None):
        """Weltpunkte (N,3) ins Bild dieser Pose projizieren.
        Rückgabe: (u, v) in Pixeln und Maske 'liegt im Messvolumen' (Messfeld UND 0–15 mm vor dem Fenster).
        Ohne Verdeckungsprüfung."""
        E = self.get_extrinsic(camera_pos, target_pos, up_vector)
        P = np.asarray(points, dtype=np.float64) @ E[:3, :3].T + E[:3, 3]
        z = P[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.fx * P[:, 0] / z + self.cx
            v = self.fy * P[:, 1] / z + self.cy
        ok = ((z > self.z_near) & (z < self.z_far)
              & (u >= -0.5) & (u < self.img_width - 0.5) & (v >= -0.5) & (v < self.img_height - 0.5))
        return u, v, ok

    # ── Scan ──────────────────────────────────────────────────────────────────

    def scan(self, camera_pos, target_pos, up_vector=None):
        """Rückgabe: pts (Welt, nur Kiefer-Treffer im Messbereich), depth_image (z-Tiefe ab Zentrum, 0 = keine
        Messung), extrinsic (Welt -> Projektionszentrum), tids (Dreiecks-IDs der Kiefertreffer).
        Zusätzlich self.last_any_depth: wie depth_image, aber mit Gewebe-Treffern (für die Volumenkarte)."""
        forward, right, up_corr = self._get_camera_axes(camera_pos, target_pos, up_vector)
        Rc2w = np.column_stack([right, -up_corr, forward])                 # Kamera -> Welt
        dirs = self._dirs_cam @ Rc2w.T                                     # (H, W, 3) Welt
        cos_f = self._dirs_cam[..., 2]                                     # dir · forward
        center = np.asarray(camera_pos, dtype=np.float64) - self.d_center * forward

        # Strahlen starten am Scanfenster (Ebene durch cam_pos senkrecht zur Blickrichtung)
        t0 = (self.d_center + self.win_near) / cos_f                       # Zentrum -> Fensterebene
        # Scannerkopf darf Weichgewebe eindrücken: steckt das Fenster im Gewebe, starten die Strahlen
        # erst hinter der Toleranzzone
        if self.occluder_ids:
            import oral_cavity
            _, sc_tis = oral_cavity._raycast_scene()
            q = o3d.core.Tensor(np.asarray(camera_pos, dtype=np.float32)[None])
            if sc_tis.compute_occupancy(q).numpy()[0] > 0.5:
                t0 = t0 + oral_cavity.TISSUE_TOLERANCE_MM * 1e-3 / cos_f
        origins = center[None, None, :] + t0[..., None] * dirs
        rays = np.concatenate([origins, dirs], axis=2).astype(np.float32).reshape(-1, 6)
        res = self.o3d_scene.cast_rays(o3d.core.Tensor(rays))

        t_hit = res["t_hit"].numpy().reshape(self.img_height, self.img_width) + t0   # ab Zentrum
        prim  = res["primitive_ids"].numpy().reshape(self.img_height, self.img_width)
        geom  = res["geometry_ids"].numpy().reshape(self.img_height, self.img_width)
        if self.DEPTH_NOISE_MM > 0:
            fin = np.isfinite(t_hit)
            t_hit[fin] += self.rng.normal(0.0, self.DEPTH_NOISE_MM * 1e-3, int(fin.sum()))
        z = t_hit * cos_f
        mask = (np.isfinite(t_hit) & (z >= self.z_near) & (z <= self.z_far) & (geom == self.jaw_geom_id))

        depth_image = np.where(mask, z, 0.0).astype(np.float32)
        if self.FILTER_MAX_ANGLE_DEG > 0 or self.FILTER_EDGE_MM > 0:     # Güteprüfung aus dem Tiefenbild selbst
            import scan_filter
            depth_image = scan_filter.filter_depth(depth_image, self, self.FILTER_MAX_ANGLE_DEG, self.FILTER_EDGE_MM)
            mask &= depth_image > 0
        # erster Treffer überhaupt (Kiefer ODER Weichgewebe): bis dorthin ist der Raum frei. Ein echter
        # Scanner misst das Gewebe ja auch – hier fließt es nur nicht ins Kiefermodell ein, aber die
        # Volumenkarte (volume_map.py) nutzt es für Freiraum und Verdeckung.
        any_hit = np.isfinite(t_hit) & (z >= self.z_near) & (z <= self.z_far)
        self.last_any_depth = np.where(any_hit, z, 0.0).astype(np.float32)
        pts = (center + t_hit[mask][:, None] * dirs[mask]).astype(np.float32)
        tids = prim[mask].astype(np.int32)
        extrinsic = self.get_extrinsic(camera_pos, target_pos, up_vector)
        return pts, depth_image, extrinsic, tids
