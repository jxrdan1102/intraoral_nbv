"""
Bewertungs-Ablation: Baseline-Ablauf, aber der Gewinn eines Kandidaten kommt aus einem Literatur-Verfahren.

Frage: Bringt die Bewertungsfunktion der Literatur etwas, wenn alles andere gleich bleibt?

Wie die Baseline (nbv_blind.py) bleiben:
  • Kandidaten (Randkandidaten am offenen Rand), Erreichbarkeits- und Fahrbarkeitsprüfung,
  • Überlappungsfilter (Mindestüberlappung für ICP), Fahrkosten (--fahrkosten, Standard wie Baseline),
  • Stopp-Regeln (kein offener Rand mehr, Notbremse), Verdichtungs- und Lückenphase,
  • die bekannte Fläche der Baseline (Voxelkarte).
Ersetzt wird nur der Gewinn je Kandidat:
  naazare   G_f  unbekanntes Volumen im Messfeld (Naazare et al. 2022, Gl. 2-4; G_v entfällt, die Baseline sperrt Wiederholungen schon)
  isler     Informationsgewinn aus der Entropie entlang der Strahlen (Isler et al. 2016, --isler-variante, Standard rse; ohne den
            eigenen Kostenterm, die Fahrkosten sind die der Baseline)
  vasquez   sur(v): unbekannte Zellen, die die Strahlen zuerst treffen, per HRT (Vasquez-Gomez et al. 2013, Gl. 3/4; ohne den eigenen
            Abstandsterm dist(v), die Fahrkosten sind die der Baseline)
Dafür läuft zusätzlich das Belegungsgitter (--karte=belegung, Standard) oder die TSDF-Karte (--karte=tsdf) mit; die Registrierung
trägt jeden Scan dort ein. Skalierung: der Gewinn wird je Runde durch den größten Gewinn der Runde geteilt (Score 0..1), die
Fahrkosten werden danach wie in der Baseline abgezogen. Die Rand-Bedingung der Baseline (nur Kandidaten mit Sicht auf offenen Rand)
gilt weiter, sie ist Teil der Kandidaten/Stopp-Logik, nicht der Bewertung.

Aufruf: run_auto_scan.py --planner=voxel --bewertung=naazare|isler|vasquez [--karte=belegung|tsdf]
"""
import numpy as np

from nbv_blind import BlindNBVPlanner
from nbv_literatur import NaazarePlanner, IslerPlanner, VasquezPlanner


class _Bewertung:
    """Mischt in einen Literatur-Planer den Ablauf der Baseline: nur diese Methoden und Schalter gelten (steht in der MRO vorn)."""
    REQUIRE_RIM_VIEW = BlindNBVPlanner.REQUIRE_RIM_VIEW        # fertig, wenn kein offener Rand mehr gesehen wird (Baseline)
    MOTION_PENALTY   = BlindNBVPlanner.MOTION_PENALTY          # Fahrkosten wie Baseline (run_auto_scan.py überschreibt per --fahrkosten)
    KARTE            = "voxel"                                 # bekannte Fläche wie Baseline; das Belegungsgitter dient nur dem Gewinn

    generate_candidates = BlindNBVPlanner.generate_candidates  # Randkandidaten der Baseline
    select_nbv          = BlindNBVPlanner.select_nbv           # Auswahl + Fahrbarkeit + zweiter Versuch der Baseline

    def _bew_gain(self, cam_pos, target_pos, r):
        raise NotImplementedError

    def score_candidate(self, cam_pos, target_pos):
        s, a, b = BlindNBVPlanner.score_candidate(self, cam_pos, target_pos)   # Überlappungsfilter, Rand (last_rim) wie Baseline
        if s <= 0:
            return s, a, b
        r = self._rays(cam_pos, target_pos)
        g = float(self._bew_gain(cam_pos, target_pos, r))
        self.last_gain = g
        return max(g, 1e-9), a, b          # gültige Kandidaten bleiben gültig, auch bei Gewinn 0

    def _rank(self, scored):
        """Gewinn je Runde auf 0..1 normieren, danach Fahrkosten der Baseline abziehen."""
        if scored:
            gmax = max(x[0] for x in scored)
            scored = [(x[0] / gmax, x[1], x[2], x[3], x[0] / gmax - x[5][2], x[5]) for x in scored]
        scored.sort(key=lambda x: -x[4])
        for x in scored[:1]:
            self.gain_log.append(float(x[0]))
        return scored


class BewertungNaazare(_Bewertung, NaazarePlanner):
    NAME = "bewertung_naazare"

    def _bew_gain(self, cam_pos, target_pos, r):
        return self._gf(r)


class BewertungIsler(_Bewertung, IslerPlanner):
    NAME = "bewertung_isler"

    def _bew_gain(self, cam_pos, target_pos, r):
        return IslerPlanner.gain(self, cam_pos, target_pos, r)


class BewertungVasquez(_Bewertung, VasquezPlanner):
    NAME = "bewertung_vasquez"

    def _bew_gain(self, cam_pos, target_pos, r):
        return self.hrt(r["E"])


BEW_PLANNERS = {"naazare": BewertungNaazare, "isler": BewertungIsler, "vasquez": BewertungVasquez}
