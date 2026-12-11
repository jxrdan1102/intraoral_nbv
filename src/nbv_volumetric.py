"""
nbv_volumetric.py — zweite Planer-Variante: NBV auf einer Volumenkarte (TSDF + Freiraum)

Alles wie beim Baseline-Planer (nbv_blind.py) – gleiche Startposen, Kandidatenerzeugung, Fahrbarkeitsprüfung,
Randklassifikation (Gewebe / außerhalb / aufgegeben / unerreichbar) und Stoppregeln. Ausgetauscht sind nur
die Karte und die Bewertung:

                      Baseline (Voxelkarte)                    Volumen (volume_map.py)
  Karte               1-mm-Zellen mit Messpunkt                TSDF + Zustand unbekannt/frei/belegt
  Oberfläche          Zellmitten                               Nullstelle der TSDF (sub-mm)
  Normalen            aus Nachbarpunkten geschätzt (PCA)       Gradient der TSDF, zeigt immer zur Luft
  offener Rand        Nachbarschaft eines Punkts einseitig     unbekannte Zellen an Luft neben der Oberfläche
  Überlappung (ICP)   bekannte Punkte ins Bild projiziert      Strahlen, die an bekannter Oberfläche enden
  Gewinn              Randpunkte im Messfeld (ohne Verdeckung) Randpunkte mit freier Sichtlinie
                      + Anteil ohne bekannte Punkte            + Anteil Strahlen, die Unbekanntes durchlaufen

Score = RIM_WEIGHT * (sichtbarer offener Rand / RIM_NORM) + (1 - RIM_WEIGHT) * (Strahlen mit Unbekanntem)
Kandidaten mit weniger als MIN_OVERLAP_MM2 bekannter Fläche im Messfeld bekommen 0 (ICP).
"""

import numpy as np

from nbv_blind import BlindNBVPlanner
from volume_map import VolumeMap


class VolumetricNBVPlanner(BlindNBVPlanner):
    NAME = "volumen"
    KARTE = "voxel"          # eigene Karte (Volumenkarte); der --karte-Schalter der anderen Planer gilt hier nicht

    def __init__(self, scene, scanner, tsdf_map, seed=None):
        super().__init__(scene, scanner, tsdf_map, seed)
        self.volume = VolumeMap(scanner, scene.bbox_min, scene.bbox_max)
        tsdf_map.volume = self.volume                 # Registrierung trägt jeden angenommenen Scan auch hier ein
        self._cast_cache = {}

    # ── Oberfläche + offener Rand aus der Volumenkarte ────────────────────────

    def _known_cloud(self):
        key = (self.tsdf_map.scan_count, len(self.scan_positions), getattr(self.tsdf_map, "map_version", 0))
        if self._kc_key == key:
            return self._kc
        self._cast_cache = {}
        pts, nrm, vox, fscore, away = self.volume.surface_and_frontier()
        self._record_growth(len(pts))
        if len(pts) < 30:
            self._kc_key, self._kc = key, None
            return None
        open_mask, keys, probes = self._classify_frontier(pts, vox, fscore, away)
        self._kc_key, self._kc = key, (pts, nrm, fscore, away, open_mask)
        self._prev_open = (keys[open_mask], probes[open_mask], pts[open_mask])
        self._open_probes = probes[open_mask]
        return self._kc

    # ── Bewertung per Strahlverfolgung durch die Volumenkarte ─────────────────

    def _cast(self, cam_pos, target_pos):
        k = (tuple(np.round(cam_pos, 6)), tuple(np.round(target_pos, 6)))
        if k not in self._cast_cache:
            self._cast_cache[k] = self.volume.cast(cam_pos, target_pos, self.GRID)
        return self._cast_cache[k]

    def _covered_grid(self, cam_pos, target_pos):
        """Raster über das Messfeld: True = Strahl endet an schon bekannter Kieferoberfläche."""
        if self._known_cloud() is None:
            return np.zeros(self.GRID[::-1], bool)
        return self._cast(cam_pos, target_pos)[0]

    def score_candidate(self, cam_pos, target_pos):
        empty = (np.zeros((0, 3), dtype=np.float32), np.zeros(0, dtype=np.int32))
        if self._known_cloud() is None:
            return 0.0, *empty
        ends_surface, sees_unknown = self._cast(cam_pos, target_pos)
        overlap = float(ends_surface.mean())
        self.last_overlap = overlap
        known_mm2 = overlap * self.scanner.FIELD_MM[0] * self.scanner.FIELD_MM[1]
        if self.MIN_OVERLAP_MM2 and self.scan_positions and known_mm2 < self.MIN_OVERLAP_MM2:
            return 0.0, *empty
        rim = 0.0
        op = getattr(self, "_open_probes", None)
        if op is not None and len(op):
            _, _, ok = self.scanner.project(op, cam_pos, target_pos)
            if ok.any():
                vis = self.volume.visible(cam_pos, target_pos, op[ok])
                rim = min(1.0, vis.sum() / self.RIM_NORM)
        self.last_rim = rim
        return float(self.RIM_WEIGHT * rim + (1 - self.RIM_WEIGHT) * sees_unknown.mean()), *empty