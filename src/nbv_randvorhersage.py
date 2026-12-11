"""
Planer mit Randvorhersage (flächenbasiert, ohne Lernen): wie der Basisplaner (nbv_blind.py), aber die Kandidaten
am offenen Rand zielen auf die VORHERGESAGTE Fläche hinter dem Rand.

Basisplaner: Ziel = Randpunkt, 0–3 mm Richtung Unbekanntes verschoben (gerade, in der Tangentialebene), Blick zufällig
            bis 75° von der Normalen Richtung Unbekanntes gedreht.
Hier:       Aus den bekannten Nachbarpunkten des Randpunkts wird die Höhe der Fläche entlang der Richtung zum
            Unbekannten angepasst, h(s) = c1*s + c2*s² (s = Weg vom Rand, h = Höhe über der Tangentialebene).
            Das Ziel liegt auf dieser Kurve (s zufällig in PRED_REACH), die Blickrichtung ist deren Normale an dieser
            Stelle, nur noch um höchstens PRED_TILT_DEG zufällig gekippt. So schaut die Kamera eher senkrecht auf
            die Fläche, die erwartet wird (steiler Einfall = genauer, Kante wird besser getroffen).
Ideen aus der Literatur (Chen & Li 2005, Kriegel 2011: Fläche hinter dem Rand aus dem Rand fortsetzen).
Ein Teil der Kandidaten (1 - PRED_FRAC) bleibt wie im Basisplaner, damit Ecken ("um die Ecke schauen") weiter
gefunden werden. Alles andere (Bewertung, Fahrbarkeit, Stopp-Regeln, Verdichtung) ist der Basisplaner.
Aufruf: run_auto_scan.py --planner=randvorhersage [--vorhersage-anteil=0.7 --vorhersage-kipp=25]
"""
import numpy as np
from scipy.spatial import cKDTree

from nbv_blind import BlindNBVPlanner


class RandvorhersagePlanner(BlindNBVPlanner):
    PRED_FRAC     = 0.7                  # Anteil der Randkandidaten mit Vorhersage (Rest wie Basisplaner)
    PRED_RADIUS   = 0.005                # Nachbarn für die Anpassung: so weit um den Randpunkt (m)
    PRED_MIN_NB   = 8                    # mindestens so viele Nachbarn, sonst Basisverhalten
    PRED_MIN_SPAN = 0.0006               # Nachbarn müssen sich entlang s so weit (Streuung, m) verteilen
    PRED_REACH    = (-0.002, 0.003)      # Ziel entlang s relativ zum Rand (m): bis 2 mm ins Bekannte, 3 mm ins Unbekannte
    PRED_MAX_SLOPE = 2.7                 # |c1| (tan 70°)
    PRED_MAX_CURV  = 150.0               # |c2| (1/m): engster Krümmungsradius ca. 3,3 mm
    PRED_TILT_DEG = 25.0                 # Kippen der Blickrichtung um die vorhergesagte Normale (höchstens so viele Grad)
    PRED_TILT_MODE = "zufall"            # zufall: Kipprichtung zufällig (wie bisher) | unbekannt: gezielt Richtung Unbekanntes
                                         # entlang der vorhergesagten Fläche ("um die Ecke schauen", wie der Basisplaner, aber um
                                         # die vorhergesagte statt der gemessenen Normalen; sinnvoll mit Kippen bis ca. 75°)

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.n_pred = 0                  # Kandidaten mit Vorhersage
        self.n_pred_fallback = 0         # Vorhersage nicht möglich (zu wenig Nachbarn) -> Basisverhalten
        self._tree = None
        self._tree_key = None

    def _nbrs(self, p, pts):
        key = (id(pts), len(pts))
        if self._tree_key != key:
            self._tree = cKDTree(pts)
            self._tree_key = key
        return self._tree.query_ball_point(p, self.PRED_RADIUS)

    def _front_target(self, p, n, away, pts):
        rng = self.rng
        if rng.random() >= self.PRED_FRAC:
            return super()._front_target(p, n, away, pts)
        t = away - float(away @ n) * n
        nt = np.linalg.norm(t)
        idx = self._nbrs(p, pts) if nt > 1e-6 else []
        if nt <= 1e-6 or len(idx) < self.PRED_MIN_NB:
            self.n_pred_fallback += 1
            return super()._front_target(p, n, away, pts)
        t = t / nt
        rel = pts[idx] - p
        s, h = rel @ t, rel @ n
        if np.std(s) < self.PRED_MIN_SPAN:
            self.n_pred_fallback += 1
            return super()._front_target(p, n, away, pts)
        w = rel @ np.cross(n, t)                         # seitlich zur Randrichtung: krümmt die Fläche auch, gehört nicht in c1/c2
        A = np.stack([s, s * s, w, w * w], axis=1)
        (c1, c2, _, _), *_ = np.linalg.lstsq(A, h, rcond=None)
        c1 = float(np.clip(c1, -self.PRED_MAX_SLOPE, self.PRED_MAX_SLOPE))
        c2 = float(np.clip(c2, -self.PRED_MAX_CURV, self.PRED_MAX_CURV))
        d = rng.uniform(*self.PRED_REACH)
        tgt = p + t * d + n * (c1 * d + c2 * d * d)
        slope = c1 + 2.0 * c2 * d                       # Steigung der Kurve an dieser Stelle
        nrm = n - slope * t                             # Normale der vorhergesagten Fläche (zeigt wie n nach außen)
        nrm /= np.linalg.norm(nrm) + 1e-12
        if self.PRED_TILT_MODE == "unbekannt":
            u = t + slope * n                           # Tangente der vorhergesagten Fläche Richtung Unbekanntes (steht senkrecht auf nrm)
        else:
            u = np.cross(nrm, rng.normal(size=3))
        u /= np.linalg.norm(u) + 1e-12
        a = np.radians(rng.uniform(0.0, self.PRED_TILT_DEG))
        view_n = np.cos(a) * nrm + np.sin(a) * u
        view_n /= np.linalg.norm(view_n) + 1e-12
        self.n_pred += 1
        return tgt, view_n