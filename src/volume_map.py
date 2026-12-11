"""
volume_map.py — Volumenkarte (TSDF + Freiraum) für die zweite Planer-Variante (nbv_volumetric.py)

Ein festes 1-mm-Gitter um die Kiefer (Quader aus scene.bbox + 2 cm). Jede Zelle speichert
    sdf     Abstand zur gemessenen Kieferoberfläche entlang des Strahls (m), auf ±TRUNC begrenzt und über
            alle Scans gemittelt (TSDF). > 0 = vor der Oberfläche (Luft), < 0 = dahinter.
    weight  wie viele Messungen die Zelle bekommen hat (0 = noch nie gesehen)
Daraus ergeben sich die Zustände, mit denen der Planer arbeitet:
    unbekannt   weight == 0                         noch kein Strahl war dort
    frei        weight > 0 und sdf > SURF           ein Strahl ist durchgelaufen = Luft
    Oberfläche  weight > 0 und |sdf| <= SURF         Kieferoberfläche (nur die fließt ins Kiefermodell)
    belegt      Oberfläche, dahinter (sdf < -SURF) oder Weichgewebe laut Anatomiemodell
Unterschied zur Voxelkarte der Baseline (registration.known_voxels): dort steht nur "hier lag ein Messpunkt".
Hier weiß die Karte zusätzlich, wo schon Luft gesehen wurde – ein Strahl, der nichts trifft, ist auch eine
Information – und was verdeckt ist.

Eingetragen wird jeder angenommene Scan mit seiner REGISTRIERTEN Pose (nach ICP), wie bei der Voxelkarte:
    jeder 4. Pixel = ein Strahl, abgetastet alle 0,5 mm vom Scanfenster bis
        Kiefertreffer + TRUNC    (TSDF-Werte: Abstand zum Treffer)
        Gewebetreffer - 0,5 mm   (nur "frei"; Gewebe gehört nicht zum Modell, aber bis dorthin ist Luft)
        Ende des Messbereichs    (kein Treffer: alles frei)
"""

import numpy as np
from scipy.ndimage import binary_dilation

import oral_cavity

UNKNOWN, FREE, SURFACE, BLOCKED = 0, 1, 2, 3


class VolumeMap:
    VOXEL    = 0.001     # Kantenlänge (m)
    TRUNC    = 0.003     # TSDF-Band ±3 mm um die Oberfläche
    SURF     = 0.0008    # |sdf| darunter = Oberfläche (Strahlen treffen schräg -> etwas mehr als ein halbes Voxel)
    SAMPLE   = 0.0005    # Abtastschritt entlang eines Strahls
    PIX_STEP = 4         # jeden n-ten Pixel als Strahl eintragen (0,27 mm Abstand, reicht für 1-mm-Zellen)
    MARGIN   = 0.020     # Gitter = Kieferquader + so viel Rand

    def __init__(self, scanner, bbox_min, bbox_max):
        self.scanner = scanner
        lo = np.asarray(bbox_min, float) - self.MARGIN
        hi = np.asarray(bbox_max, float) + self.MARGIN
        self.origin = lo
        self.shape = np.ceil((hi - lo) / self.VOXEL).astype(int)
        n = int(np.prod(self.shape))
        self.sdf = np.zeros(n, np.float32)
        self.weight = np.zeros(n, np.float32)
        self.version = 0
        self._codes = None

        # Weichgewebe aus dem Anatomiemodell (dasselbe wie für die Kollisionsprüfung): gilt als belegt
        self.tissue = oral_cavity._tissue_sd(self.centers(np.arange(n))) < 0

        # Strahlen im Kamerasystem (Pixel-Teilmenge): Richtung (x/z, y/z) je Pixel
        sc = scanner
        u = np.arange(0, sc.img_width, self.PIX_STEP) + self.PIX_STEP / 2 - 0.5
        v = np.arange(0, sc.img_height, self.PIX_STEP) + self.PIX_STEP / 2 - 0.5
        U, V = np.meshgrid(u, v)
        self._pix = (np.round(V).astype(int).ravel(), np.round(U).astype(int).ravel())
        self._xy = np.column_stack([((U - sc.cx) / sc.fx).ravel(), ((V - sc.cy) / sc.fy).ravel()])
        print(f"Volumenkarte: {self.shape[0]} x {self.shape[1]} x {self.shape[2]} Zellen à "
              f"{self.VOXEL * 1000:.0f} mm, TSDF-Band ±{self.TRUNC * 1000:.0f} mm")

    def reset(self):
        """Alle Messungen löschen (Gewebe bleibt) – vor dem Neuaufbau nach einem Pose-Ausgleich."""
        self.sdf[:] = 0
        self.weight[:] = 0
        self.version += 1
        self._codes = None

    # ── Gitter-Helfer ─────────────────────────────────────────────────────────

    def centers(self, flat):
        ijk = np.column_stack(np.unravel_index(flat, self.shape))
        return self.origin + (ijk + 0.5) * self.VOXEL

    def index(self, P):
        """Weltpunkte (N,3) -> flache Zellnummer, -1 = außerhalb des Gitters."""
        ijk = np.floor((np.asarray(P, float) - self.origin) / self.VOXEL).astype(np.int64)
        ok = np.all((ijk >= 0) & (ijk < self.shape), axis=1)
        out = np.full(len(ijk), -1, np.int64)
        out[ok] = np.ravel_multi_index(ijk[ok].T, self.shape)
        return out

    @staticmethod
    def _cam_to_world(E, Pc):
        R, t = E[:3, :3], E[:3, 3]
        return (Pc - t) @ R                                    # = R^T (Pc - t)

    # ── Scan eintragen ────────────────────────────────────────────────────────

    def integrate(self, depth_jaw, depth_any, E):
        """Einen Scan mit seiner (registrierten) Extrinsik E (Welt -> Kamera) eintragen."""
        sc = self.scanner
        D = np.asarray(depth_jaw, np.float32)[self._pix].astype(np.float64)
        A = np.asarray(depth_any, np.float32)[self._pix].astype(np.float64)
        z_end = np.where(D > 0, D + self.TRUNC, np.where(A > 0, A - 0.0005, sc.z_far))
        zs = sc.z_near + np.arange(0.0, sc.z_far + self.TRUNC - sc.z_near + 1e-9, self.SAMPLE)
        Z = np.broadcast_to(zs, (len(D), len(zs)))
        m = Z <= z_end[:, None]
        r, c = np.nonzero(m)
        z = Z[r, c]
        Pc = np.column_stack([self._xy[r, 0] * z, self._xy[r, 1] * z, z])
        obs = np.where(D[r] > 0, np.clip(D[r] - z, -self.TRUNC, self.TRUNC), self.TRUNC)
        idx = self.index(self._cam_to_world(np.asarray(E, float), Pc))
        ok = idx >= 0
        idx, obs = idx[ok], obs[ok]
        cells, inv = np.unique(idx, return_inverse=True)
        s = np.bincount(inv, weights=obs)
        cnt = np.bincount(inv).astype(np.float64)
        w0 = self.weight[cells].astype(np.float64)
        self.sdf[cells] = ((self.sdf[cells] * w0 + s) / (w0 + cnt)).astype(np.float32)
        self.weight[cells] = (w0 + cnt).astype(np.float32)
        self.version += 1
        self._codes = None

    # ── Zustände ──────────────────────────────────────────────────────────────

    def codes(self):
        """Zustand je Zelle (UNKNOWN, FREE, SURFACE, BLOCKED) als uint8, flach."""
        if self._codes is None:
            seen = self.weight > 0
            c = np.zeros(len(self.sdf), np.uint8)
            c[seen & (self.sdf > self.SURF)] = FREE
            c[seen & (np.abs(self.sdf) <= self.SURF)] = SURFACE
            c[seen & (self.sdf < -self.SURF)] = BLOCKED
            c[self.tissue & (c != SURFACE)] = BLOCKED
            self._codes = c
        return self._codes

    def stats(self):
        c = self.codes()
        return {k: int((c == v).sum()) for k, v in
                (("unbekannt", UNKNOWN), ("frei", FREE), ("oberflaeche", SURFACE), ("belegt", BLOCKED))}

    def _normals(self, flat):
        """Normalen der Oberfläche = Gradient der TSDF (zeigt zur Luft), nur aus gemessenen Nachbarzellen."""
        ijk = np.column_stack(np.unravel_index(flat, self.shape))
        g = np.zeros((len(flat), 3))
        for a in range(3):
            p, m = ijk.copy(), ijk.copy()
            p[:, a] = np.minimum(p[:, a] + 1, self.shape[a] - 1)
            m[:, a] = np.maximum(m[:, a] - 1, 0)
            ip, im = np.ravel_multi_index(p.T, self.shape), np.ravel_multi_index(m.T, self.shape)
            wp, wm = self.weight[ip] > 0, self.weight[im] > 0
            s0, sp, sm = self.sdf[flat], self.sdf[ip], self.sdf[im]
            g[:, a] = np.where(wp & wm, (sp - sm) / 2, np.where(wp, sp - s0, np.where(wm, s0 - sm, 0.0)))
        n = np.linalg.norm(g, axis=1)
        return g / (n[:, None] + 1e-12), n

    def surface_and_frontier(self, radius=2, min_count=2):
        """Oberfläche + offener Rand aus der Volumenkarte.
        Rückgabe: pts (auf die Nullstelle der TSDF geschoben), Normalen, Zellindizes ijk, Randscore (0/1),
        Richtung ins Unbekannte (tangential).
        Rand = Oberflächenzelle, in deren Nähe (radius Zellen) unbekannte Zellen liegen, die an Luft grenzen
        (Frontier im Sinne von Yamauchi, beschränkt auf die Oberfläche). Unbekanntes HINTER der Oberfläche zählt
        nicht."""
        c = self.codes()
        surf = np.where(c == SURFACE)[0]
        if len(surf) == 0:
            z = np.zeros((0, 3))
            return z, z, np.zeros((0, 3), int), np.zeros(0), z
        nrm, gnorm = self._normals(surf)
        good = gnorm > 1e-5
        surf, nrm = surf[good], nrm[good]
        pts = self.centers(surf) - self.sdf[surf][:, None] * nrm

        C = c.reshape(self.shape)
        fu = (C == UNKNOWN) & binary_dilation(C == FREE, structure=np.ones((3, 3, 3), bool))
        fu = np.pad(fu, radius)
        ijk = np.column_stack(np.unravel_index(surf, self.shape))
        cnt = np.zeros(len(surf))
        acc = np.zeros((len(surf), 3))
        r = range(-radius, radius + 1)
        for di in r:
            for dj in r:
                for dk in r:
                    if di == dj == dk == 0:
                        continue
                    off = np.array([di, dj, dk], float)
                    hit = fu[ijk[:, 0] + radius + di, ijk[:, 1] + radius + dj, ijk[:, 2] + radius + dk]
                    hit &= (nrm @ off) > -0.5                    # nicht hinter der Oberfläche
                    cnt += hit
                    acc[hit] += off
        front = cnt >= min_count
        away = acc - np.einsum("ij,ij->i", acc, nrm)[:, None] * nrm
        an = np.linalg.norm(away, axis=1)
        fall = an < 0.2 * np.maximum(cnt, 1)
        away[fall] = acc[fall]
        away /= np.linalg.norm(away, axis=1)[:, None] + 1e-12
        return pts, nrm, ijk, front.astype(float), away

    # ── Sichtprüfung für Kandidaten ───────────────────────────────────────────

    def _lookup(self, P):
        idx = self.index(P)
        out = np.full(len(idx), FREE, np.uint8)               # außerhalb des Gitters: Luft
        ok = idx >= 0
        out[ok] = self.codes()[idx[ok]]
        return out

    def cast(self, cam, tgt, grid=(32, 32)):
        """Strahlen durch das Messfeld einer Kandidatenpose schicken (grid Strahlen, je 0,5 mm abgetastet).
        Ein Strahl endet an der ersten Oberfläche bzw. belegten Zelle; unbekannte Zellen werden durchlaufen.
        Rückgabe: (endet an Kieferoberfläche, sieht Unbekanntes) je Strahl, als (gy, gx)-Bilder."""
        sc = self.scanner
        gx, gy = grid
        E = sc.get_extrinsic(cam, tgt)
        u = (np.arange(gx) + 0.5) / gx * sc.img_width - 0.5
        v = (np.arange(gy) + 0.5) / gy * sc.img_height - 0.5
        U, V = np.meshgrid(u, v)
        xy = np.column_stack([((U - sc.cx) / sc.fx).ravel(), ((V - sc.cy) / sc.fy).ravel()])
        zs = np.arange(sc.z_near, sc.z_far + 1e-9, self.SAMPLE)
        Pc = np.concatenate([xy[:, None, :] * zs[None, :, None],
                             np.broadcast_to(zs[None, :, None], (len(xy), len(zs), 1))], axis=2)
        code = self._lookup(self._cam_to_world(E, Pc.reshape(-1, 3))).reshape(len(xy), len(zs))
        stop = (code == SURFACE) | (code == BLOCKED)
        first = np.where(stop.any(axis=1), stop.argmax(axis=1), len(zs))
        before = np.arange(len(zs))[None, :] < first[:, None]
        sees_unknown = ((code == UNKNOWN) & before).any(axis=1)
        ends_surface = np.zeros(len(xy), bool)
        hit = first < len(zs)
        ends_surface[hit] = code[hit, first[hit]] == SURFACE
        return ends_surface.reshape(gy, gx), sees_unknown.reshape(gy, gx)

    def visible(self, cam, tgt, P, skip_last=0.0015):
        """Für Punkte P (im Messfeld): ist die Sichtlinie vom Scanfenster zum Punkt frei
        (keine Oberfläche/belegte Zelle bis skip_last vor dem Punkt)?"""
        P = np.asarray(P, float)
        if len(P) == 0:
            return np.zeros(0, bool)
        sc = self.scanner
        E = sc.get_extrinsic(cam, tgt)
        Pc = P @ E[:3, :3].T + E[:3, 3]
        zP = Pc[:, 2]
        frac = np.arange(0.0, 1.0, self.SAMPLE / max(sc.z_far - sc.z_near, 1e-3) / 2)
        z = sc.z_near + frac[None, :] * (zP[:, None] - sc.z_near)
        dist_left = (zP[:, None] - z)
        S = Pc[:, None, :] * (z / zP[:, None])[..., None]
        code = self._lookup(self._cam_to_world(E, S.reshape(-1, 3))).reshape(len(P), len(frac))
        block = ((code == SURFACE) | (code == BLOCKED)) & (dist_left > skip_last)
        return ~block.any(axis=1)
