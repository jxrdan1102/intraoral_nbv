"""
pose_graph.py — globaler Ausgleich der Scan-Posen gegen ICP-Drift (Pose-Graph)

Problem: Jeder Scan wird beim Einfügen per ICP an die bisherigen Punkte angelegt. Ein kleiner Fehler bleibt
dabei und wird für alle folgenden Scans Teil der Zielwolke -> Fehler summieren sich auf (Drift), vor allem
auf glatten Flächen, wo ICP entlang der Fläche rutschen kann.

Idee: Nicht nur "neuer Scan an alles Bisherige", sondern jeden Scan gegen jeden überlappenden Nachbarn
einzeln vermessen und dann alle Posen GEMEINSAM so verschieben, dass alle Paare möglichst gut zusammenpassen.
Ein Fehler in einem Scan widerspricht dann mehreren Nachbarn und wird ausgeglichen statt weitergereicht.

  Knoten  = ein angenommener Scan; Unbekannte = Korrektur X_k (Drehung um den Scan-Mittelpunkt + Verschiebung),
            die auf seine Punkte P0_k (registriert beim Einfügen) angewendet wird. Kalibrierte Startscans sind
            fest (X = Identität) und halten das Koordinatensystem.
  Kanten  = Paar-ICP zwischen zwei überlappenden Scans (an ihren Einfüge-Punkten P0): gemessene Relativ-
            Transformation T_ij mit T_ij · P0_i ≈ P0_j. Gemessen wird jedes Paar nur einmal, beim Einfügen
            des jüngeren Scans; die Messung hängt nicht von späteren Korrekturen ab.
  Fehler  = je Kante: wie weit X_j⁻¹ · X_i von T_ij abweicht, gewichtet mit der Point-to-Plane-Information
            des Paares. Entlang glatter Flächen ist eine Kante "weich" (dort misst ICP schlecht), quer dazu "hart".
            Robust (soft-L1): einzelne falsche Paare ziehen kaum.
          + je Knoten ein schwacher Anker an seiner Einfüge-Pose (hält Knoten mit wenigen Nachbarn ruhig).
  Lösung  = nichtlineare kleinste Quadrate (scipy least_squares, dünnbesetzte Jacobi-Matrix).

Benutzt von registration.py (RegisteringTSDFMap): neue Knoten beim Einfügen, Ausgleich alle OPT_EVERY Scans
und vor dem Endmodell.
"""

import numpy as np
import open3d as o3d
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def _rigid(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def _rot_angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


class PoseGraph:
    # ── Kanten (Paar-ICP) ─────────────────────────────────────────────────────
    VOXEL          = 0.0005   # Punkte je Scan auf 0,5 mm ausdünnen
    NORMAL_RADIUS  = 0.002
    PAIR_MAX_DIST  = 0.020    # nur Scans, deren Mittelpunkte näher als 20 mm liegen (Messfeld 16 mm)
    PAIR_MIN_PRE   = 0.15     # Vorab-Test: so viel des kleineren Scans liegt < 0,5 mm am anderen
    ICP_DIST       = (0.0015, 0.0005)   # grob, fein (wie die Registrierung beim Einfügen)
    ICP_MAX_ITER   = 40
    MIN_FITNESS    = 0.20     # Kante nur bei so viel Überlappung (Anteil gepaarter Punkte) ...
    MAX_RMSE       = 0.00025  # ... Rest-Abstand ≤ 0,25 mm ...
    MAX_CORR_MM    = 2.0      # ... und Relativ-Korrektur ≤ 2 mm / 2° (sonst vermutlich falsch eingerastet)
    MAX_CORR_DEG   = 2.0
    # ── Ausgleich ─────────────────────────────────────────────────────────────
    ROBUST_SCALE   = 0.0002   # soft-L1: Abweichungen über ~0,2 mm zählen nur noch linear
    PRIOR_WEIGHT   = 0.1      # Anker an der Einfüge-Pose: 1 mm Verschiebung "kostet" wie 0,1 mm Kantenfehler
    PRIOR_RADIUS   = 0.008    # Drehung im Anker wie die Verschiebung eines Punkts 8 mm vom Scan-Mittelpunkt
    EIG_FLOOR      = 1e-3     # Information je Kante: Eigenwerte nicht kleiner als 0,1 % des größten

    def __init__(self):
        self.nodes = []        # dict: pcd (o3d, ausgedünnt mit Normalen), kd, c (Mittelpunkt), fixed
        self.edges = []        # dict: i, j, T (4x4), L (6x6), w
        self.x = np.zeros((0, 6))   # je Knoten (Drehvektor, Verschiebung) um den Mittelpunkt
        self.n_pairs_tested = 0

    # ── Knoten + Kanten ───────────────────────────────────────────────────────

    def add_node(self, P0, fixed):
        """Neuen Scan (Punkte P0 so, wie sie beim Einfügen registriert wurden) aufnehmen und gegen alle
        überlappenden Scans vermessen. Gibt die Zahl neuer Kanten zurück."""
        P0 = np.asarray(P0, np.float64)
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P0)).voxel_down_sample(self.VOXEL)
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=self.NORMAL_RADIUS, max_nn=30))
        pts = np.asarray(pcd.points)
        node = {"pcd": pcd, "kd": cKDTree(pts), "c": pts.mean(axis=0), "fixed": bool(fixed), "n": len(pts)}
        k = len(self.nodes)
        self.nodes.append(node)
        self.x = np.vstack([self.x, np.zeros((1, 6))])
        new = 0
        for j in range(k):
            other = self.nodes[j]
            if node["fixed"] and other["fixed"]:
                continue
            if np.linalg.norm(node["c"] - other["c"]) > self.PAIR_MAX_DIST:
                continue
            # Vorab: grobe Überlappung (billig), erst dann ICP
            small, big = (node, other) if node["n"] <= other["n"] else (other, node)
            d, _ = big["kd"].query(np.asarray(small["pcd"].points), distance_upper_bound=0.0005)
            if np.isfinite(d).mean() < self.PAIR_MIN_PRE:
                continue
            self.n_pairs_tested += 1
            e = self._pair(k, j)
            if e is not None:
                self.edges.append(e)
                new += 1
        return new

    def _pair(self, i, j):
        """Paar-ICP Scan i -> Scan j (beide an ihren Einfüge-Punkten). None = keine verlässliche Kante."""
        reg = o3d.pipelines.registration
        src, tgt = self.nodes[i]["pcd"], self.nodes[j]["pcd"]
        T = np.eye(4)
        res = None
        for d in self.ICP_DIST:
            res = reg.registration_icp(src, tgt, d, T, reg.TransformationEstimationPointToPlane(reg.TukeyLoss(k=d)),
                                       reg.ICPConvergenceCriteria(max_iteration=self.ICP_MAX_ITER))
            T = np.asarray(res.transformation)
        corr = np.asarray(res.correspondence_set)
        if (res.fitness < self.MIN_FITNESS or res.inlier_rmse > self.MAX_RMSE or len(corr) < 30
                or np.linalg.norm(T[:3, 3]) * 1e3 > self.MAX_CORR_MM or _rot_angle_deg(T[:3, :3]) > self.MAX_CORR_DEG):
            return None
        # Point-to-Plane-Information: J = [p × n, n] je Punktpaar (Bewegung = Drehung um den Ursprung + Verschiebung).
        # Gemittelt statt summiert -> Kantenfehler in Metern (Abstand quer zur Fläche, RMS über die Überlappung).
        p = (np.asarray(src.points)[corr[:, 0]] @ T[:3, :3].T) + T[:3, 3]
        n = np.asarray(tgt.normals)[corr[:, 1]]
        J = np.hstack([np.cross(p, n), n])
        info = J.T @ J / len(corr)
        ev, V = np.linalg.eigh(info)
        ev = np.maximum(ev, self.EIG_FLOOR * ev.max())          # Gleitrichtungen schwach, aber nicht ganz frei
        L = np.diag(np.sqrt(ev)) @ V.T
        return {"i": i, "j": j, "T": T, "L": L, "w": float(np.sqrt(res.fitness)),
                "fitness": float(res.fitness), "rmse": float(res.inlier_rmse)}

    # ── Korrekturen ───────────────────────────────────────────────────────────

    def _mats(self, x):
        """Parameter (N,6) -> Korrekturen X_k als 4x4 (Drehung um den Scan-Mittelpunkt c_k)."""
        N = len(self.nodes)
        R = Rotation.from_rotvec(x[:, :3]).as_matrix()
        c = np.array([nd["c"] for nd in self.nodes])
        X = np.tile(np.eye(4), (N, 1, 1))
        X[:, :3, :3] = R
        X[:, :3, 3] = c + x[:, 3:] - np.einsum("nij,nj->ni", R, c)
        return X

    def transforms(self):
        """Aktuelle Korrektur je Knoten (4x4), anzuwenden auf die Einfüge-Punkte P0."""
        return self._mats(self.x)

    def _residuals(self, xf, free, ei, ej, Tinv, L, w):
        x = np.zeros((len(self.nodes), 6))
        x[free] = xf.reshape(-1, 6)
        X = self._mats(x)
        Xi, Xj = X[ei], X[ej]
        Rj_t = np.transpose(Xj[:, :3, :3], (0, 2, 1))
        Xj_inv = np.tile(np.eye(4), (len(ei), 1, 1))
        Xj_inv[:, :3, :3] = Rj_t
        Xj_inv[:, :3, 3] = -np.einsum("nij,nj->ni", Rj_t, Xj[:, :3, 3])
        E = Tinv @ Xj_inv @ Xi                                    # = Identität, wenn alles zusammenpasst
        xi = np.hstack([Rotation.from_matrix(E[:, :3, :3]).as_rotvec(), E[:, :3, 3]])
        r_e = np.einsum("nij,nj->ni", L, xi) * w[:, None]
        xp = x[free]
        r_p = self.PRIOR_WEIGHT * np.hstack([xp[:, :3] * self.PRIOR_RADIUS, xp[:, 3:]])
        return np.concatenate([r_e.ravel(), r_p.ravel()])

    def optimize(self, max_nfev=60):
        """Alle Posen gemeinsam ausgleichen. Rückgabe: Info-Dict (Kanten, Kosten vorher/nachher)."""
        free = np.array([not nd["fixed"] for nd in self.nodes])
        if not free.any() or not self.edges:
            return {"kanten": len(self.edges), "geaendert": False}
        idx = -np.ones(len(self.nodes), int)
        idx[free] = np.arange(free.sum())
        ei = np.array([e["i"] for e in self.edges])
        ej = np.array([e["j"] for e in self.edges])
        Tinv = np.array([np.linalg.inv(e["T"]) for e in self.edges])
        L = np.array([e["L"] for e in self.edges])
        w = np.array([e["w"] for e in self.edges])

        # dünnbesetzte Jacobi-Struktur: Kante hängt nur von ihren zwei Knoten ab, Anker nur vom eigenen
        nE, nF = len(self.edges), int(free.sum())
        S = lil_matrix((6 * nE + 6 * nF, 6 * nF), dtype=int)
        for r, (a, b) in enumerate(zip(ei, ej)):
            for k in (a, b):
                if idx[k] >= 0:
                    S[6 * r:6 * r + 6, 6 * idx[k]:6 * idx[k] + 6] = 1
        for k in range(nF):
            S[6 * nE + 6 * k:6 * nE + 6 * k + 6, 6 * k:6 * k + 6] = 1

        args = (free, ei, ej, Tinv, L, w)
        x0 = self.x[free].ravel()
        r0 = self._residuals(x0, *args)
        sol = least_squares(self._residuals, x0, jac_sparsity=S, args=args, loss="soft_l1",
                            f_scale=self.ROBUST_SCALE, x_scale="jac", max_nfev=max_nfev, method="trf")
        self.x[free] = sol.x.reshape(-1, 6)
        r1 = sol.fun
        re0, re1 = r0[:6 * nE].reshape(-1, 6), r1[:6 * nE].reshape(-1, 6)
        return {"kanten": nE, "geaendert": True,
                "kantenfehler_vorher_mm": float(np.sqrt((np.linalg.norm(re0, axis=1) ** 2).mean()) * 1e3),
                "kantenfehler_nachher_mm": float(np.sqrt((np.linalg.norm(re1, axis=1) ** 2).mean()) * 1e3)}
