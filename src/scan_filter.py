"""
scan_filter.py — Güteprüfung der Tiefenbilder (Einfallswinkel, Kanten) aus dem Tiefenbild selbst

Ein echter Scanner kennt die Fläche nicht, er schätzt Normalen und Kanten aus seinen eigenen Messungen. Deshalb
wird hier nichts aus dem Referenzmodell benutzt: Normalen und Kanten kommen nur aus dem Tiefenbild.

    analyse(depth, scanner)      -> cos_inc (Kosinus des Einfallswinkels, NaN = nicht bestimmbar),
                                    kantig (Tiefensprung oder starke Krümmung zwischen Nachbarpixeln)
    filter_depth(depth, scanner, max_angle_deg, edge_mm) -> Tiefenbild, in dem schlechte Pixel auf 0 stehen

Einfallswinkel = Winkel zwischen Messstrahl und Flächennormale (0° = senkrecht, 90° = streifend). Bei flachen
Winkeln wird die Messung ungenau (Pixel überstreicht viel Fläche, Kanten verwischen) – das ist der vermutete
Hauptgrund für die Fransen an den Rändern (siehe coverage_analysis.py, Auswertung nach Einfallswinkel).

Kantenfilter: zweite Differenz der Tiefe zwischen drei Nachbarpixeln. Auf glatten Flächen ist sie auch bei
streifendem Blick ~0 (die Tiefe ändert sich gleichmäßig), an Tiefensprüngen (Zahnkante, Messfeldrand zum
Hintergrund) ist sie groß. Beide Seiten des Sprungs werden verworfen.
"""

import numpy as np


def _shift(a, du, dv, fill):
    """a[v+dv, u+du] an der Stelle (v, u); außerhalb = fill."""
    H, W = a.shape[:2]
    out = np.full_like(a, fill)
    vs = slice(max(0, -dv), min(H, H - dv))
    us = slice(max(0, -du), min(W, W - du))
    vd = slice(max(0, dv), min(H, H + dv))
    ud = slice(max(0, du), min(W, W + du))
    out[vs, us] = a[vd, ud]
    return out


def _xy(sc):
    """Strahlrichtung (x/z, y/z) je Pixel im Kamerasystem (gecacht am Scanner)."""
    if not hasattr(sc, "_sf_xy"):
        U, V = np.meshgrid(np.arange(sc.img_width, dtype=np.float64), np.arange(sc.img_height, dtype=np.float64))
        sc._sf_xy = ((U - sc.cx) / sc.fx, (V - sc.cy) / sc.fy)
    return sc._sf_xy


def analyse(depth, sc, edge_mm=0.1, step=2, return_normals=False):
    """Siehe Moduldoku. depth: z-Tiefe (m) ab Projektionszentrum, 0 = keine Messung.
    return_normals=True: zusätzlich Normalen (HxWx3, Kamerasystem, zur Kamera gerichtet, NaN = unbestimmt)."""
    z = np.asarray(depth, np.float64)
    ok = z > 0
    zn = np.where(ok, z, np.nan)
    xn, yn = _xy(sc)

    # --- Kanten: zweite Differenz in u und v (nur wo beide Nachbarn gemessen sind)
    kantig = np.zeros(z.shape, bool)
    for du, dv in ((1, 0), (0, 1)):
        zp, zm = _shift(zn, du, dv, np.nan), _shift(zn, -du, -dv, np.nan)
        d2 = np.abs(zp - 2 * zn + zm)
        bad = np.nan_to_num(d2, nan=0.0) > edge_mm * 1e-3
        kantig |= bad
        # beide Seiten eines Sprungs: Nachbarn des auffälligen Pixels, die mit ihm den Sprung bilden
        kantig |= _shift(bad, du, dv, False) & ok & (np.abs(_shift(zn, du, dv, np.nan) - zn) > edge_mm * 1e-3)
        kantig |= _shift(bad, -du, -dv, False) & ok & (np.abs(_shift(zn, -du, -dv, np.nan) - zn) > edge_mm * 1e-3)
    kantig &= ok

    # --- Normalen aus dem Tiefenbild (ohne Kantenpixel als Nachbarn)
    zc = np.where(kantig, np.nan, zn)
    P = np.stack([xn * zc, yn * zc, zc], axis=-1)              # (H, W, 3), NaN = unbrauchbar

    def diff(du, dv):
        c = _shift(P, du * step, dv * step, np.nan) - _shift(P, -du * step, -dv * step, np.nan)
        f = _shift(P, du, dv, np.nan) - P
        b = P - _shift(P, -du, -dv, np.nan)
        out = np.where(np.isfinite(c[..., :1]), c, np.where(np.isfinite(f[..., :1]), f, b))
        return out

    a, b = diff(1, 0), diff(0, 1)
    n = np.cross(a, b)
    nn = np.linalg.norm(n, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        n = n / nn[..., None]
        r = P / np.linalg.norm(P, axis=-1)[..., None]
        cos_inc = np.abs(np.sum(n * r, axis=-1))
    cos_inc[~np.isfinite(cos_inc)] = np.nan
    cos_inc[~ok] = np.nan
    if return_normals:
        flip = np.sum(n * r, axis=-1) > 0                      # Normale soll zur Kamera zeigen (Strahl zeigt von ihr weg)
        n = np.where(flip[..., None], -n, n)
        return cos_inc.astype(np.float32), kantig, n
    return cos_inc.astype(np.float32), kantig


def filter_depth(depth, sc, max_angle_deg=0.0, edge_mm=0.0):
    """Tiefenbild mit auf 0 gesetzten Pixeln (flacher Einfallswinkel / Kante). 0 = Filter aus.
    Pixel, deren Winkel sich nicht bestimmen lässt (Rand der Messfläche), bleiben erhalten."""
    d = np.asarray(depth, np.float32)
    if max_angle_deg <= 0 and edge_mm <= 0:
        return d
    cos_inc, kantig = analyse(d, sc, edge_mm=edge_mm if edge_mm > 0 else 0.1)
    drop = np.zeros(d.shape, bool)
    if edge_mm > 0:
        drop |= kantig
    if max_angle_deg > 0:
        drop |= np.nan_to_num(cos_inc, nan=1.0) < np.cos(np.radians(max_angle_deg))
    out = d.copy()
    out[drop] = 0
    return out
