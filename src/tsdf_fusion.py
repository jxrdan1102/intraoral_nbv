"""
tsdf_fusion.py — eigene TSDF-Fusion für das Endmodell (Alternative zum Open3D-Volumen)

Warum eine eigene Fusion? Open3D integriert jedes Tiefenbild mit festem Gewicht und braucht für 0,2 mm Voxel etwa
13 GB. Hier gibt es
    • Mindestanzahl Beobachtungen pro Voxel (min_obs): Voxel, die nur ein einziger Scan gesehen hat, ergeben kein
      Netz -> keine losen Fetzen aus einzelnen schrägen Scans (Rekonstruktionseinstellung, keine Nachbearbeitung)
    • Voxelgröße und Trunkierung unabhängig voneinander
    • sparsamen Speicher: pro Voxel 4 B (TSDF) + 4 B (Gewicht) + 1 B (Anzahl), also ca. 2 GB bei 0,2 mm statt 13 GB
Das Verfahren ist die klassische projektive TSDF (wie Open3D/KinectFusion): je Voxel Abstand (Tiefe am Pixel - Tiefe
des Voxels) / Trunkierung, auf [-1, 1] begrenzt, gewichtet gemittelt. Netz: Marching Cubes (scikit-image) in
z-Scheiben, damit der Speicher klein bleibt; Würfel nur, wenn alle 8 Eckvoxel genug Beobachtungen haben.

    mesh, info = fuse(frames, scanner, lo, hi, voxel, trunc, min_obs=1, weight_pow=0.0, min_weight=0.0)
        frames: [(Tiefenbild z in m, Extrinsik 4x4 Welt -> Projektionszentrum)]

Gewichtete Fusion (weight_pow > 0): Jede Messung zählt mit cos(Einfallswinkel)^weight_pow (Winkel aus dem Tiefenbild
selbst, scan_filter.analyse; Untergrenze 0,05; Pixel ohne bestimmbaren Winkel zählen mit 0,3). Senkrechte Messungen
bestimmen die Fläche, streifende verfälschen sie kaum. 0 = alle Messungen gleich (wie bisher).
min_weight > 0: Würfel nur, wenn alle 8 Ecken mindestens dieses Gesamtgewicht haben (schwach gestützte Ränder ergeben
kein Netz). 0 = aus.
bilinear=True: Tiefe zwischen vier Pixeln interpolieren statt am gerundeten Pixel abzulesen (glattere Fläche, keine
Pixel-Stufen); über Tiefensprünge hinweg wird nicht interpoliert. Alles sind Rekonstruktionseinstellungen, keine Nachbearbeitung des Netzes.
"""

import numpy as np
import open3d as o3d
from skimage.measure import marching_cubes

import scan_filter


class FusionTSDF:
    def __init__(self, lo, hi, voxel, trunc, bilinear=False):
        self.bilinear = bool(bilinear)
        self.lo = np.asarray(lo, np.float64)
        self.voxel = float(voxel)
        self.trunc = float(trunc)
        self.shape = tuple(np.ceil((np.asarray(hi) - self.lo) / self.voxel).astype(int) + 1)
        n = int(np.prod(self.shape))
        self.sdf = np.zeros(n, np.float32)
        self.w = np.zeros(n, np.float32)
        self.n = np.zeros(n, np.uint8)
        self.strides = np.array([self.shape[1] * self.shape[2], self.shape[2], 1], np.int64)

    def integrate(self, depth, E, sc, w_img=None):
        d = np.asarray(depth, np.float64)
        vu = np.argwhere(d > 0)
        if len(vu) == 0:
            return
        v, u = vu[:, 0], vu[:, 1]
        z = d[v, u]
        xn, yn = scan_filter._xy(sc)
        R, t = E[:3, :3], E[:3, 3]
        step = self.voxel * 0.5
        k = np.arange(-int(np.ceil(self.trunc / step)), int(np.ceil(self.trunc / step)) + 1)
        zz = z[:, None] + k[None, :] * step                           # (N, K) Tiefen entlang des Strahls
        Pc = np.stack([xn[v, u][:, None] * zz, yn[v, u][:, None] * zz, zz], axis=-1).reshape(-1, 3)
        Pw = (Pc - t) @ R                                             # R^T (Pc - t)
        ijk = np.floor((Pw - self.lo) / self.voxel).astype(np.int64)
        ok = np.all((ijk >= 0) & (ijk < np.array(self.shape)), axis=1)
        flat = np.unique(ijk[ok] @ self.strides)
        ijk = np.column_stack([flat // self.strides[0], (flat // self.strides[1]) % self.shape[1], flat % self.shape[2]])
        C = self.lo + (ijk + 0.5) * self.voxel
        Q = C @ R.T + t
        zq = Q[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            uq = np.rint(sc.fx * Q[:, 0] / zq + sc.cx).astype(np.int64)
            vq = np.rint(sc.fy * Q[:, 1] / zq + sc.cy).astype(np.int64)
        inb = (zq > 0) & (uq >= 0) & (uq < d.shape[1]) & (vq >= 0) & (vq < d.shape[0])
        uq, vq, zq, flat = uq[inb], vq[inb], zq[inb], flat[inb]
        dq = d[vq, uq]
        if self.bilinear:
            dq = self._bilinear(d, Q[inb], sc, dq)
        sd = dq - zq
        sel = (dq > 0) & (sd > -self.trunc)
        flat, sd = flat[sel], sd[sel]
        wi = np.ones(len(flat)) if w_img is None else w_img[vq[sel], uq[sel]].astype(np.float64)
        tsdf = np.minimum(sd / self.trunc, 1.0)
        w0 = self.w[flat].astype(np.float64)
        self.sdf[flat] = ((self.sdf[flat] * w0 + tsdf * wi) / (w0 + wi)).astype(np.float32)
        self.w[flat] = (w0 + wi).astype(np.float32)
        self.n[flat] = np.minimum(self.n[flat].astype(np.int16) + 1, 255).astype(np.uint8)

    def _bilinear(self, d, Qin, sc, nearest):
        """Tiefe zwischen vier Pixeln interpolieren (statt am gerundeten Pixel ablesen). Nur wenn alle vier Pixel
        gemessen sind und nicht über einen Tiefensprung gehen (Spanne < Trunkierung/2), sonst bleibt der Nachbarpixelwert."""
        with np.errstate(divide="ignore", invalid="ignore"):
            uf = sc.fx * Qin[:, 0] / Qin[:, 2] + sc.cx
            vf = sc.fy * Qin[:, 1] / Qin[:, 2] + sc.cy
        u0, v0 = np.floor(uf).astype(np.int64), np.floor(vf).astype(np.int64)
        ok = (u0 >= 0) & (u0 + 1 < d.shape[1]) & (v0 >= 0) & (v0 + 1 < d.shape[0])
        u0c, v0c = np.clip(u0, 0, d.shape[1] - 2), np.clip(v0, 0, d.shape[0] - 2)
        a, b = uf - u0c, vf - v0c
        d00, d10, d01, d11 = d[v0c, u0c], d[v0c, u0c + 1], d[v0c + 1, u0c], d[v0c + 1, u0c + 1]
        st = np.stack([d00, d10, d01, d11])
        ok &= (st.min(axis=0) > 0) & (st.max(axis=0) - st.min(axis=0) < 0.5 * self.trunc)
        di = (d00 * (1 - a) * (1 - b) + d10 * a * (1 - b) + d01 * (1 - a) * b + d11 * a * b)
        return np.where(ok, di, nearest)

    def mesh(self, min_obs=1, slab=64, min_weight=0.0):
        """Marching Cubes in z-Scheiben. Würfel nur, wenn alle 8 Ecken >= min_obs Beobachtungen haben."""
        nx, ny, nz = self.shape
        S = self.sdf.reshape(self.shape)
        N = self.n.reshape(self.shape)
        Wt = self.w.reshape(self.shape)
        verts, faces, off = [], [], 0
        for x0 in range(0, nx - 1, slab):
            x1 = min(x0 + slab, nx - 1)                               # Scheibe: Ecken x0..x1, Würfel x0..x1-1
            obs = (N[x0:x1 + 1] >= min_obs) & (Wt[x0:x1 + 1] > 0) & (Wt[x0:x1 + 1] >= min_weight)
            cube = obs[:-1, :-1, :-1].copy()
            for a in (0, 1):
                for b in (0, 1):
                    for c in (0, 1):
                        if a == b == c == 0:
                            continue
                        cube &= obs[a:a + cube.shape[0], b:b + cube.shape[1], c:c + cube.shape[2]]
            if not cube.any():
                continue
            mask = np.zeros(obs.shape, bool)
            mask[1:, 1:, 1:] = cube                                    # skimage: Maskenelement = Würfel mit dieser MAX-Ecke
            vol = np.where(obs, S[x0:x1 + 1], 1.0).astype(np.float32)
            try:
                v, f, _, _ = marching_cubes(vol, 0.0, spacing=(self.voxel,) * 3, mask=mask, gradient_direction="ascent")
            except RuntimeError:                                       # keine Fläche in dieser Scheibe
                continue
            v = v + self.lo + np.array([x0 * self.voxel, 0, 0]) + 0.5 * self.voxel
            f = f[:, ::-1]                                             # Windung umdrehen: Normalen zeigen zur Luft (nach außen)
            verts.append(v)
            faces.append(f + off)
            off += len(v)
        m = o3d.geometry.TriangleMesh()
        if verts:
            m.vertices = o3d.utility.Vector3dVector(np.vstack(verts))
            m.triangles = o3d.utility.Vector3iVector(np.vstack(faces).astype(np.int32))
            m.merge_close_vertices(1e-9)                               # Scheibennähte verschweißen
            m.remove_degenerate_triangles()
            m.compute_vertex_normals()
        return m


def winkel_gewicht(depth, scanner, weight_pow):
    """Pixelgewicht cos(Einfallswinkel)^weight_pow aus dem Tiefenbild (Untergrenze 0,05; unbestimmt -> 0,3)."""
    cos_inc, _ = scan_filter.analyse(np.asarray(depth, np.float32), scanner)
    c = np.where(np.isfinite(cos_inc), np.clip(cos_inc, 0.05, 1.0), 0.3)
    return c ** weight_pow


def fuse(frames, scanner, lo, hi, voxel, trunc, min_obs=1, weight_pow=0.0, min_weight=0.0, bilinear=False):
    vol = FusionTSDF(lo, hi, voxel, trunc, bilinear=bilinear)
    for depth, E in frames:
        wi = winkel_gewicht(depth, scanner, weight_pow) if weight_pow > 0 else None
        vol.integrate(depth, np.asarray(E, np.float64), scanner, w_img=wi)
    mesh = vol.mesh(min_obs=min_obs, min_weight=min_weight)
    info = {"voxel_mm": voxel * 1e3, "trunc_mm": trunc * 1e3, "gitter": [int(x) for x in vol.shape],
            "speicher_gb": float((vol.sdf.nbytes + vol.w.nbytes + vol.n.nbytes) / 1e9),
            "voxel_beobachtet": int((vol.n > 0).sum()), "min_obs": min_obs,
            "fusion_gewicht_pot": weight_pow, "fusion_mindestgewicht": min_weight,
            "bilinear": bool(bilinear)}
    return mesh, info