"""
registration.py — Karte des Planers: Pose-Rauschen, ICP-Registrierung und Endmodell

Ablauf pro Scan (integrate):
  1. Startscan (kalibrierte Startpose) -> exakt übernehmen, legt das Koordinatensystem fest.
  2. Sonst: Pose verrauschen (σ noise_t_mm / noise_r_deg). So würde der Roboter den Scan einfügen.
  3. Point-to-Plane-ICP an alle bisher registrierten Punkte (Zielwolke). Die verrauschte Pose ist nur
     der Startwert. Zu wenig Überlappung oder zu große Korrektur -> Scan verwerfen.
  4. Angenommene Scans: Punkte in die Voxelkarte (known_voxels, 1 mm) für den Planer; Tiefenbild +
     korrigierte Pose merken für das Endmodell. Ist eine Volumenkarte angehängt (self.volume, nur bei der
     Planer-Variante "volumen"), wird der Scan mit derselben korrigierten Pose auch dort eingetragen.
  5. Pose-Ausgleich gegen Drift (pose_graph.py): jeder angenommene Scan wird zusätzlich gegen jeden
     überlappenden Nachbarscan einzeln vermessen. Alle OPT_EVERY Scans und vor dem Endmodell werden alle
     Posen gemeinsam so korrigiert, dass alle Paare möglichst gut zusammenpassen. Danach werden Zielwolke,
     Voxelkarte (und Volumenkarte) mit den korrigierten Posen neu aufgebaut.
Am Ende baut reconstruct() aus allen gemerkten Tiefenbildern ein TSDF (0,4 mm) und daraus das Netz.

Die wahre Pose (Ground Truth) wird nur benutzt, um das Rauschen zu erzeugen und Fehler zu messen,
nie für die Registrierung selbst.

    tsdf = RegisteringTSDFMap(scanner, voxel_size=0.001, reference_mesh=scene.mesh,
                              noise_t_mm=0.5, noise_r_deg=0.3, use_icp=True)
"""

import time
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

from pose_graph import PoseGraph


def _rot_angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


class RegisteringTSDFMap:
    # ── ICP-Einstellungen ─────────────────────────────────────────────────────
    ICP_VOXEL        = 0.0005   # Scan und Zielwolke für ICP auf 0,5 mm ausdünnen
    ICP_DIST_COARSE  = 0.0015   # max. Abstand für Punktpaare, grober Durchgang (1,5 mm ~ 3σ Roboterfehler)
    ICP_DIST_FINE    = 0.0005   # feiner Durchgang (0,5 mm)
    ICP_MAX_ITER     = 40
    MIN_FITNESS      = 0.15     # Mindestanteil des Scans, der auf die Karte passt (= Überlappung)
    MAX_CORR_MM      = 2.0      # ICP-Korrektur größer als das gilt als Fehlregistrierung
    MAX_CORR_DEG     = 2.0
    NORMAL_RADIUS    = 0.002    # Umkreis für die Normalen der Zielwolke
    # ── Pose-Ausgleich gegen Drift ────────────────────────────────────────────
    GLOBAL_OPT       = True     # False = aus (nur ICP beim Einfügen, wie früher)
    OPT_EVERY        = 10       # alle so viele angenommenen Scans ausgleichen (und immer vor dem Endmodell)
    # ── ICP-Varianten (alle abschaltbar, Standard = wie bisher) ───────────────
    #   icp_method "ebene": Point-to-Plane + Tukey (Standard) | "gicp": Generalized ICP (Fläche-zu-Fläche, Kovarianzen)
    #   icp_target "punkte": Zielwolke = alle bisherigen Messpunkte (Standard)
    #              "volumen": Scan-to-Model, Zielwolke = Oberfläche einer fusionierten TSDF (0,5 mm) aller bisherigen Scans
    #                         (gemittelt, dadurch rauschärmer als die Rohpunkte; kostet pro Scan etwas Zeit)
    ICP_MODEL_VOXEL  = 0.0005   # Voxelgröße der Modell-TSDF (nur icp_target "volumen")
    ICP_MODEL_TRUNC  = 0.002
    ICP_QUAL_ANGLE_DEG = 0.0    # Qualitätsfilter NUR für die ICP-Quellpunkte: Einfallswinkel flacher als das -> nicht benutzen
    ICP_QUAL_EDGE_MM   = 0.0    # ... und Punkte an Tiefensprüngen (2. Differenz, mm); 0 = aus. Die Karte bekommt weiter alle Punkte.
    # ── Güte der Beobachtung je Voxel (für die Verdichtungsphase des Planers) ──
    TRACK_ANGLE      = False    # True: je Voxel den BESTEN Einfallswinkel merken (voxel_cos, aus dem Tiefenbild geschätzt)

    def __init__(self, scanner, voxel_size=0.001, *, reference_mesh=None,
                 noise_t_mm=0.5, noise_r_deg=0.3, use_icp=True, seed=0, global_opt=None,
                 icp_method="ebene", icp_target="punkte"):
        self.scanner = scanner
        self.icp_method = icp_method
        self.icp_target = icp_target
        self._fus = None                # Modell-TSDF für icp_target "volumen" (None = beim nächsten Bedarf neu aufbauen)
        self.recon_info = {}
        self.voxel_size = voxel_size
        self.noise_t = noise_t_mm * 1e-3
        self.noise_r = np.radians(noise_r_deg)
        self.use_icp = use_icp
        self.rng = np.random.default_rng(seed)

        # Kamera-Daten fürs TSDF des Endmodells (gleiche Intrinsics wie die Strahlen des Scanners)
        self.intrinsics = o3d.camera.PinholeCameraIntrinsic(
            int(scanner.img_width), int(scanner.img_height),
            float(scanner.fx), float(scanner.fy), float(scanner.cx), float(scanner.cy))
        self.depth_trunc = float(scanner.depth_trunc)

        # Karte für den Planer
        self.known_voxels = set()       # 1-mm-Würfel mit mindestens einem registrierten Messpunkt
        self.voxel_cos = {}             # Würfel -> bester (größter) cos(Einfallswinkel) aller Scans (nur mit TRACK_ANGLE)
        self.voxel_info = {}            # Würfel -> Summe über die Scans von cos² (je Scan der beste Einfall im Würfel);
                                        # "Information": Messfehler eines Scans ~ 1/cos, verschmolzen ~ 1/sqrt(Summe cos²)
        self._cos = []                  # je angenommenem Scan: cos(Einfallswinkel) je Punkt (float16), nur mit TRACK_ANGLE
        self.scan_count = 0             # angenommene + verworfene Scans
        # nur Auswertung (Ground Truth): Dreiecke der Original-STL, die ein Strahl getroffen hat
        self.hit_triangles = set()

        # Projektionszentren der kalibrierten Startposen (exakt); vom Planer gesetzt.
        # Leer = nur der allererste Scan gilt als kalibriert.
        self.calibrated_centers = []
        self._pts_parts = []            # registrierte Scan-Punkte (jeder 3.), für Zielwolke + Modellfehler
        self._frames = []               # (Tiefenbild, registrierte Extrinsik) je angenommenem Scan -> Endmodell
        self._target = None
        self._tgt_dirty = True
        self.reg_log = []
        self.volume = None              # optional: VolumeMap (volume_map.py), wird vom Volumen-Planer gesetzt
        self.last_accepted = True
        self.n_rejected = 0

        # je angenommenem Scan, so wie beim Einfügen registriert (Grundlage für den Pose-Ausgleich)
        self._P0 = []                   # alle Punkte (für die Voxelkarte)
        self._P0s = []                  # jeder 3. Punkt (Zielwolke, Paar-ICP)
        self._E0 = []                   # Extrinsik beim Einfügen
        self._any = []                  # Tiefe inkl. Gewebe (nur für den Neuaufbau der Volumenkarte)
        self._fixed = []                # kalibrierte Startscans
        self._truth = []                # wahre Lage der Punkte in _P0s – NUR für die Fehlermessung (Simulation)
        use_opt = self.GLOBAL_OPT if global_opt is None else bool(global_opt)
        self.pose_graph = PoseGraph() if (use_opt and use_icp) else None
        self._opt_dirty = False
        self.opt_log = []
        self.map_version = 0            # zählt Ausgleiche; der Planer baut seine Karte dann neu auf

        self._ref = None
        if reference_mesh is not None:
            self._ref = o3d.t.geometry.RaycastingScene()
            self._ref.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(reference_mesh))
        print(f"Karte: Voxel {voxel_size*1000:.1f} mm, Pose-Rauschen σ={noise_t_mm} mm / {noise_r_deg}°, "
              f"{'ICP aktiv' if use_icp else 'ohne ICP'}"
              f"{'' if not use_icp or (icp_method, icp_target) == ('ebene', 'punkte') else f' ({icp_method}, Ziel: {icp_target})'}"
              f"{f', Pose-Ausgleich alle {self.OPT_EVERY} Scans' if self.pose_graph is not None else ''}")

    # ── ICP ───────────────────────────────────────────────────────────────────

    def _target_cloud(self):
        """Zielwolke: alle bisher registrierten Punkte, 0,5 mm ausgedünnt, mit Normalen."""
        if self._tgt_dirty:
            if self.icp_target == "volumen" and self._frames:
                pcd = self._model_cloud()
            else:
                P = np.vstack(self._pts_parts).astype(np.float64)
                pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).voxel_down_sample(self.ICP_VOXEL)
                pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=self.NORMAL_RADIUS, max_nn=30))
            if self.icp_method == "gicp":
                pcd.estimate_covariances(o3d.geometry.KDTreeSearchParamHybrid(radius=1.5 * self.NORMAL_RADIUS, max_nn=30))
            self._target, self._tgt_dirty = pcd, False
        return self._target

    def _model_cloud(self):
        """Scan-to-Model: Oberfläche (Netz-Eckpunkte + Normalen) einer TSDF, in die alle bisher registrierten
        Tiefenbilder mit ihren aktuellen Posen integriert sind. Nach einem Pose-Ausgleich wird sie neu aufgebaut."""
        import tsdf_fusion
        if self._fus is None:
            sc = self.scanner.scene
            lo, hi = np.asarray(sc.bbox_min) - 0.012, np.asarray(sc.bbox_max) + 0.012
            self._fus = tsdf_fusion.FusionTSDF(lo, hi, self.ICP_MODEL_VOXEL, self.ICP_MODEL_TRUNC)
            for depth, E in self._frames:
                self._fus.integrate(depth, E, self.scanner)
        m = self._fus.mesh(min_obs=1)
        pcd = o3d.geometry.PointCloud(m.vertices)
        pcd.normals = m.vertex_normals
        return pcd.voxel_down_sample(self.ICP_VOXEL)

    def _icp(self, pts_b):
        reg = o3d.pipelines.registration
        src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts_b.astype(np.float64)))
        src = src.voxel_down_sample(self.ICP_VOXEL)
        tgt = self._target_cloud()
        T = np.eye(4)
        res = None
        if self.icp_method == "gicp":
            src.estimate_covariances(o3d.geometry.KDTreeSearchParamHybrid(radius=1.5 * self.NORMAL_RADIUS, max_nn=30))
        for d in (self.ICP_DIST_COARSE, self.ICP_DIST_FINE):
            if self.icp_method == "gicp":
                res = reg.registration_generalized_icp(
                    src, tgt, d, T, reg.TransformationEstimationForGeneralizedICP(),
                    reg.ICPConvergenceCriteria(max_iteration=self.ICP_MAX_ITER))
            else:
                res = reg.registration_icp(
                    src, tgt, d, T, reg.TransformationEstimationPointToPlane(reg.TukeyLoss(k=d)),
                    reg.ICPConvergenceCriteria(max_iteration=self.ICP_MAX_ITER))
            T = res.transformation
        return np.asarray(T), float(res.fitness), float(res.inlier_rmse)

    def _point_cos(self, depth_image, n_pts):
        """cos(Einfallswinkel) je Messpunkt (Reihenfolge wie die Pixel mit Tiefe > 0); nicht bestimmbar = 0.5."""
        import scan_filter
        d = np.asarray(depth_image, np.float32)
        if int((d > 0).sum()) != n_pts:
            return np.full(n_pts, 0.5, np.float16)
        cos_inc, _ = scan_filter.analyse(d, self.scanner)
        return np.nan_to_num(cos_inc[d > 0], nan=0.5).astype(np.float16)

    def _icp_quality_mask(self, depth_image, n_pts):
        """Welche Punkte des Scans (Reihenfolge wie die Pixel mit Tiefe > 0) für den ICP taugen: nicht zu flach
        getroffen, nicht an einem Tiefensprung. Aus dem Tiefenbild geschätzt (kein Referenzwissen)."""
        import scan_filter
        d = np.asarray(depth_image, np.float32)
        if int((d > 0).sum()) != n_pts:
            return None
        cos_inc, kantig = scan_filter.analyse(d, self.scanner, edge_mm=self.ICP_QUAL_EDGE_MM if self.ICP_QUAL_EDGE_MM > 0 else 0.1)
        good = np.ones(d.shape, bool)
        if self.ICP_QUAL_ANGLE_DEG > 0:
            good &= np.nan_to_num(cos_inc, nan=1.0) >= np.cos(np.radians(self.ICP_QUAL_ANGLE_DEG))
        if self.ICP_QUAL_EDGE_MM > 0:
            good &= ~kantig
        return good[d > 0]

    def _voxel_max(self, P, cs):
        v = np.floor(np.asarray(P, np.float64) / self.voxel_size).astype(np.int64)
        U, inv = np.unique(v, axis=0, return_inverse=True)
        m = np.full(len(U), -1.0, np.float32)
        np.maximum.at(m, inv.ravel(), np.asarray(cs, np.float32))
        return U, m

    # ── Fehlermaße (nur Simulation) ───────────────────────────────────────────

    def mean_point_error_mm(self):
        """RMS des Punktfehlers beim Einfügen (nach ICP, vor jedem Ausgleich) über alle angenommenen
        Nicht-Startscans, in mm."""
        v = [i["pe_after"] for i in self.reg_log if "pe_after" in i and i.get("accepted")]
        return float(np.sqrt(np.mean(np.square(v)))) if v else 0.0

    def current_point_error_mm(self):
        """RMS-Abstand aller Messpunkte (Nicht-Startscans) zu ihrer wahren Lage mit den AKTUELLEN Posen,
        also nach dem letzten Ausgleich, in mm. Nur in der Simulation messbar."""
        d2, n = 0.0, 0
        for P, Tr, fx in zip(self._pts_parts, self._truth, self._fixed):
            if fx:
                continue
            d2 += float(np.sum((P.astype(np.float64) - Tr) ** 2))
            n += len(P)
        return float(np.sqrt(d2 / n) * 1e3) if n else 0.0

    def model_error_mm(self):
        """RMS-Abstand der registrierten Scan-Punkte zur wahren Oberfläche, in mm."""
        if self._ref is None or not self._pts_parts:
            return float("nan")
        P = np.vstack(self._pts_parts)
        if len(P) > 150000:
            P = P[np.random.default_rng(0).choice(len(P), 150000, replace=False)]
        d = self._ref.compute_distance(o3d.core.Tensor(P.astype(np.float32))).numpy()
        return float(np.sqrt(np.mean(d ** 2)) * 1e3)

    # ── Scan einfügen ─────────────────────────────────────────────────────────

    def integrate(self, pts, depth_image, extrinsic, triangle_ids=None, any_depth=None):
        """any_depth: Tiefenbild inkl. Gewebe-Treffern (scanner.last_any_depth), nur für die Volumenkarte."""
        E_true = np.asarray(extrinsic, dtype=np.float64)
        pts = np.asarray(pts, dtype=np.float64)
        info = {"scan": len(self.reg_log) + 1, "accepted": True}

        c = -E_true[:3, :3].T @ E_true[:3, 3]                           # Projektionszentrum (Welt)
        calibrated = any(np.linalg.norm(c - np.asarray(cc)) < 1e-6 for cc in self.calibrated_centers)
        if calibrated or not self._pts_parts or len(pts) == 0:
            # Startscan(s): feste, kalibrierte Startpose -> exakt, definiert das Kartenkoordinatensystem
            E_use, p_use = E_true, pts
            info.update(first=True, t_before=0.0, r_before=0.0, t_after=0.0, r_after=0.0, fitness=1.0, rmse=0.0)
        else:
            # verrauschte Pose, mit der der Roboter den Scan einfügen würde: Drehung um c + Verschiebung
            Rn = Rotation.from_rotvec(self.rng.normal(0.0, self.noise_r, 3)).as_matrix()
            tn = self.rng.normal(0.0, self.noise_t, 3)
            D = np.eye(4); D[:3, :3] = Rn; D[:3, 3] = c + tn - Rn @ c   # Welt: p -> Rn (p-c) + c + tn
            p_b = pts @ D[:3, :3].T + D[:3, 3]
            E_b = E_true @ np.linalg.inv(D)
            info.update(t_before=float(np.linalg.norm(tn) * 1e3), r_before=_rot_angle_deg(Rn),
                        pe_before=float(np.sqrt(np.mean(np.sum((p_b - pts) ** 2, axis=1))) * 1e3))

            if self.use_icp:
                p_icp = p_b
                if (self.ICP_QUAL_ANGLE_DEG > 0 or self.ICP_QUAL_EDGE_MM > 0) and depth_image is not None:
                    q = self._icp_quality_mask(depth_image, len(p_b))
                    if q is not None and q.sum() > 200:
                        p_icp = p_b[q]
                T, fit, rmse = self._icp(p_icp)
                corr_mm = float(np.linalg.norm(T[:3, 3]) * 1e3)
                corr_deg = _rot_angle_deg(T[:3, :3])
                C = T @ D                                              # verbleibender Fehler (wahr -> korrigiert)
                info.update(fitness=fit, rmse=rmse * 1e3,
                            pe_after=float(np.sqrt(np.mean(np.sum(((p_b @ T[:3, :3].T + T[:3, 3]) - pts) ** 2, axis=1))) * 1e3),
                            t_after=float(np.linalg.norm(C[:3, :3] @ c + C[:3, 3] - c) * 1e3),
                            r_after=_rot_angle_deg(C[:3, :3]))
                if fit < self.MIN_FITNESS or corr_mm > self.MAX_CORR_MM or corr_deg > self.MAX_CORR_DEG:
                    info["accepted"] = False
                    info["reason"] = (f"Überlappung {fit*100:.0f} % < {self.MIN_FITNESS*100:.0f} %"
                                      if fit < self.MIN_FITNESS else f"ICP-Korrektur {corr_mm:.1f} mm/{corr_deg:.1f}°")
                    E_use, p_use = None, None
                else:
                    p_use = p_b @ T[:3, :3].T + T[:3, 3]
                    E_use = E_b @ np.linalg.inv(T)
            else:
                info.update(fitness=float("nan"), rmse=float("nan"), t_after=info["t_before"], r_after=info["r_before"],
                            pe_after=info["pe_before"])
                E_use, p_use = E_b, p_b

        self.scan_count += 1
        self.last_accepted = bool(info["accepted"])
        if info["accepted"]:
            if len(p_use):
                self.known_voxels.update(map(tuple, np.floor(p_use / self.voxel_size).astype(int)))
            if triangle_ids is not None and len(triangle_ids):
                self.hit_triangles.update(np.asarray(triangle_ids)[np.asarray(triangle_ids) >= 0].tolist())
            depth = np.asarray(depth_image, np.float32).copy()
            anyd = depth if any_depth is None else np.asarray(any_depth, np.float32).copy()
            P0s = p_use.astype(np.float32)[::3]                         # jeden 3. Punkt reicht für Zielwolke/Fehler
            self._frames.append((depth, np.asarray(E_use, np.float64).copy()))
            self._pts_parts.append(P0s)
            self._P0.append(p_use.astype(np.float32))
            self._P0s.append(P0s)
            self._E0.append(np.asarray(E_use, np.float64).copy())
            self._any.append(anyd)
            self._fixed.append(bool(info.get("first")))
            self._truth.append(pts[::3].astype(np.float64))
            self._tgt_dirty = True
            if self.TRACK_ANGLE and len(p_use):
                cs = self._point_cos(depth, len(p_use))
                self._cos.append(cs)
                U, m = self._voxel_max(p_use, cs)
                for key, c_ in zip(map(tuple, U.tolist()), m.tolist()):
                    if c_ > self.voxel_cos.get(key, -1.0):
                        self.voxel_cos[key] = c_
                    self.voxel_info[key] = self.voxel_info.get(key, 0.0) + max(c_, 0.05) ** 2
            elif self.TRACK_ANGLE:
                self._cos.append(np.zeros(0, np.float16))
            if self._fus is not None:                                   # Modell-TSDF (Scan-to-Model) fortschreiben
                self._fus.integrate(depth, E_use, self.scanner)
            info["model_rms_mm"] = self.model_error_mm()
            if self.volume is not None:
                self.volume.integrate(depth, anyd, E_use)
            if self.pose_graph is not None:
                info["kanten_neu"] = self.pose_graph.add_node(P0s, fixed=bool(info.get("first")))
                self._opt_dirty = True
                n_free = len(self._fixed) - sum(self._fixed)
                if n_free and n_free % self.OPT_EVERY == 0:
                    self.optimize()
        else:
            self.n_rejected += 1
        self.reg_log.append(info)
        return info

    # ── Pose-Ausgleich ────────────────────────────────────────────────────────

    def optimize(self, verbose=True):
        """Alle Scan-Posen gemeinsam ausgleichen (pose_graph.py) und die Karte mit den korrigierten Posen
        neu aufbauen: Zielwolke, Voxelkarte, Tiefenbild-Posen fürs Endmodell, ggf. Volumenkarte."""
        if self.pose_graph is None or not self._opt_dirty:
            return None
        t0 = time.time()
        pe0 = self.current_point_error_mm()
        res = self.pose_graph.optimize()
        X = self.pose_graph.transforms()
        vox, cmax = [], []
        for k in range(len(self._P0)):
            R, t = X[k, :3, :3], X[k, :3, 3]
            self._pts_parts[k] = (self._P0s[k].astype(np.float64) @ R.T + t).astype(np.float32)
            self._frames[k] = (self._frames[k][0], self._E0[k] @ np.linalg.inv(X[k]))
            P = self._P0[k].astype(np.float64) @ R.T + t
            if self.TRACK_ANGLE and len(self._cos) == len(self._P0) and len(P):
                U_k, m_k = self._voxel_max(P, self._cos[k])
                vox.append(U_k)
                cmax.append(m_k)
            else:
                vox.append(np.unique(np.floor(P / self.voxel_size).astype(np.int64), axis=0))
        U = np.unique(np.vstack(vox), axis=0)
        self._fus = None                                               # Modell-TSDF mit den neuen Posen neu aufbauen
        self.known_voxels = set(map(tuple, U.tolist()))
        if cmax:
            allv, allc = np.vstack(vox), np.concatenate(cmax)
            Uc, inv = np.unique(allv, axis=0, return_inverse=True)
            mc = np.full(len(Uc), -1.0, np.float32)
            np.maximum.at(mc, inv.ravel(), allc)
            self.voxel_cos = dict(zip(map(tuple, Uc.tolist()), mc.tolist()))
            ic = np.zeros(len(Uc), np.float64)
            np.add.at(ic, inv.ravel(), np.maximum(allc.astype(np.float64), 0.05) ** 2)
            self.voxel_info = dict(zip(map(tuple, Uc.tolist()), ic.tolist()))
        if self.volume is not None:
            self.volume.reset()
            for (depth, E), anyd in zip(self._frames, self._any):
                self.volume.integrate(depth, anyd, E)
        self._tgt_dirty = True
        self._opt_dirty = False
        self.map_version += 1
        shift = [np.sqrt(np.mean(np.sum((self._pts_parts[k].astype(np.float64) - self._P0s[k]) ** 2, axis=1)))
                 for k in range(len(self._P0s)) if not self._fixed[k]]
        res.update(scans=len(self._P0) - sum(self._fixed), punktfehler_vorher_mm=pe0,
                   punktfehler_nachher_mm=self.current_point_error_mm(),
                   korrektur_mittel_mm=float(np.mean(shift) * 1e3) if shift else 0.0,
                   korrektur_max_mm=float(np.max(shift) * 1e3) if shift else 0.0,
                   zeit_s=time.time() - t0)
        self.opt_log.append(res)
        if verbose:
            print(f"  Pose-Ausgleich ({res['scans']} Scans, {res['kanten']} Kanten): Kantenfehler "
                  f"{res.get('kantenfehler_vorher_mm', 0):.3f} -> {res.get('kantenfehler_nachher_mm', 0):.3f} mm, "
                  f"Scans im Mittel {res['korrektur_mittel_mm']:.2f} mm verschoben (max {res['korrektur_max_mm']:.2f}); "
                  f"Punktfehler {pe0:.3f} -> {res['punktfehler_nachher_mm']:.3f} mm (nur Simulation), "
                  f"{res['zeit_s']:.1f} s")
        return res

    # ── Endmodell ─────────────────────────────────────────────────────────────

    def reconstruct(self, voxel_size=0.0004, sdf_trunc=0.0016, margin=0.012, method="open3d", min_obs=1,
                    weight_pow=0.0, min_weight=0.0, bilinear=False):
        """Endmodell: alle angenommenen Tiefenbilder mit ihren REGISTRIERTEN Posen zu einem Dreiecksnetz (Meter)
        zusammensetzen. Enthält also die Registrierfehler – so wie es ein echtes System liefern würde. Vorher ein
        letzter Pose-Ausgleich (falls aktiv).
          method "open3d"   Open3D-TSDF (wie bisher; min_obs gibt es hier nicht)
                 "eigen"    eigene TSDF-Fusion (tsdf_fusion.py): Mindestbeobachtungen pro Voxel (min_obs)"""
        self.optimize()
        self.recon_info = {"verfahren": method}
        sc = self.scanner.scene
        lo, hi = np.asarray(sc.bbox_min) - margin, np.asarray(sc.bbox_max) + margin
        if not self._frames:
            return o3d.geometry.TriangleMesh()
        if method == "eigen":
            import tsdf_fusion
            mesh, info = tsdf_fusion.fuse(self._frames, self.scanner, lo, hi, voxel_size, sdf_trunc, min_obs,
                                        weight_pow, min_weight, bilinear)
            self.recon_info.update(info)
            return mesh
        res = int(np.ceil(float((hi - lo).max()) / voxel_size))
        origin = ((lo + hi) / 2 - res * voxel_size / 2).astype(np.float64).reshape(3, 1)
        # festes Volumen um die Kiefer (ScalableTSDFVolume bleibt in Open3D 0.20 bei diesen Tiefen leer)
        vol = o3d.pipelines.integration.UniformTSDFVolume(
            res * voxel_size, res, sdf_trunc, o3d.pipelines.integration.TSDFVolumeColorType.Gray32, origin)
        gray = o3d.geometry.Image(np.full(self._frames[0][0].shape, 0.8, np.float32))
        for depth, E in self._frames:
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                gray, o3d.geometry.Image((depth * 1000.0).astype(np.float32)), depth_scale=1000.0,
                depth_trunc=self.depth_trunc, convert_rgb_to_intensity=True)
            vol.integrate(rgbd, self.intrinsics, E)
        mesh = vol.extract_triangle_mesh()
        mesh.compute_vertex_normals()
        return mesh

    def last_report(self):
        i = self.reg_log[-1]
        if i.get("first"):
            return "Registrierung: Startscan (kalibrierte Startpose, exakt)"
        if not i["accepted"]:
            return f"Registrierung: Scan VERWORFEN ({i['reason']})"
        if self.use_icp:
            return (f"Registrierung: Punktfehler {i['pe_before']:.2f} -> {i['pe_after']:.2f} mm "
                    f"(Pose {i['t_before']:.2f} mm/{i['r_before']:.2f}° -> {i['t_after']:.2f} mm/{i['r_after']:.2f}°), "
                    f"Überlappung {i['fitness']*100:.0f} %")
        return (f"Registrierung: ohne ICP, Punktfehler {i['pe_before']:.2f} mm "
                f"(Pose {i['t_before']:.2f} mm/{i['r_before']:.2f}°)")