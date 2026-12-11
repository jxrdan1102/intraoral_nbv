"""
nbv_literatur.py — die drei Literatur-Verfahren des Proposals auf der gemeinsamen Basis der eigenen Planer

    NaazarePlanner   regelbasiert, gewichtete Summe       Naazare et al. 2022 (WG-NBVP, Erkundungsmodus)
    IslerPlanner     Unsicherheit / Informationsgewinn    Isler et al. 2016 (Entropie entlang der Strahlen)
    VasquezPlanner   Stichprobe + Strahlverfolgung        Vasquez-Gomez et al. 2013 (Hierarchical Ray Tracing)

Gemeinsame Basis (identisch zu den eigenen Planern, nbv_blind.py): Startposen, Kollisions-/Erreichbarkeitsprüfung
(find_reachable_view + Fahrt-Validator), Registrierung (ICP), Rekonstruktion, Auswertung und Stoppregeln (kein offener
Rand mehr / Wachstumsbremse / Budget). Pro Verfahren sind nur die Karte (Belegungsgitter, occupancy_map.py), die
Kandidatenerzeugung (Stichprobe statt Rand) und die Bewertung ausgetauscht. Die Voxelkarte der Baseline läuft
nebenher mit, sie liefert nur die Stoppregeln und den Ankerpunkt für die Stichprobe (bekannte Oberfläche).

Gemeinsame Pflicht für alle drei (Eigenschaft des Systems, nicht der Verfahren): ein Kandidat muss mindestens
MIN_OVERLAP_MM2 bereits gemessene Oberfläche im Messfeld sehen, sonst kann ICP ihn nicht anlegen (Gewinn 0).
Bei Vasquez-Gomez entspricht das dem Faktor reg(v).

Abweichungen von den Papers (auch in QUELLEN.md / Arbeit zu nennen):
  • Kandidaten: Isler und Vasquez-Gomez ziehen Posen gleichverteilt um das Objekt; hier gleichverteilt über die
    bekannte Oberfläche (Blick bis CAND_TILT_DEG gekippt), weil im Mund nur Posen in Reichweite des Scanners
    (4-12 mm) und mit Überlappung für ICP brauchbar sind. Naazare nutzt einen RRT; hier Zufallspositionen, die
    Ausrichtung je Position wird wie im Paper gewählt (maximales unbekanntes Volumen).
  • Erreichbarkeit/Kollision kommt vom gemeinsamen Anatomiemodell, nicht aus der Karte (pos(v) bei Vasquez-Gomez).
  • Naazares Messwertkarte (Gm) entfällt, wie im Erkundungsmodus des Papers.
  • Parameter, die die Papers nicht angeben (Schwellen, Strahlzahl, Stoppschwelle), sind als Klassenkonstanten
    gesetzt und per Kommandozeile änderbar.
"""

import numpy as np

from nbv_blind import BlindNBVPlanner
from occupancy_map import OccupancyMap, UNKNOWN, OCCUPIED


class LiteraturPlanner(BlindNBVPlanner):
    KARTE            = "voxel"   # (Blind-Schalter) hier nicht benutzt: der Planer hat seine eigene Karte (MAP_CLASS)
    NAME             = "literatur"
    VOID_FREE        = True      # Strahlen ohne Treffer tragen den Messbereich als frei ein (Isler: False)
    MOTION_PENALTY   = 0.0       # Fahrkosten wie bei den eigenen Planern gibt es hier nicht (Isler hat einen eigenen Kostenterm, siehe dort)
    REQUIRE_RIM_VIEW = False     # kennen keinen "offenen Rand"
    N_CANDS          = 150       # Kandidaten pro Runde
    CAND_TILT_DEG    = 75.0      # Blick höchstens so weit von der Flächennormalen gekippt (gleich wie Randkandidaten)
    MAX_TRIES_FACTOR = 8         # höchstens so viele Ziehungen je gewünschtem Kandidaten (Erreichbarkeit)
    MAP_CLASS        = OccupancyMap   # Karte: Belegungsgitter (Standard) oder TSDFBelegung (tsdf_belegung.py, --karte=tsdf)

    def __init__(self, scene, scanner, tsdf_map, seed=None):
        super().__init__(scene, scanner, tsdf_map, seed)
        self.occ = self.MAP_CLASS(scanner, scene.bbox_min, scene.bbox_max, void_free=self.VOID_FREE)
        tsdf_map.volume = self.occ                    # Registrierung trägt jeden angenommenen Scan auch hier ein
        self._xy = self.occ.image_rays(self.GRID)
        self._rc = {}
        self._rc_version = -1
        self.last_gain = 0.0
        self.gain_log = []

    # ── Strahlen eines Kandidaten (einmal je Pose und Kartenstand) ────────────

    def _rays(self, cam_pos, target_pos):
        if self._rc_version != self.occ.version:
            self._rc, self._rc_version = {}, self.occ.version
        k = (tuple(np.round(cam_pos, 6)), tuple(np.round(target_pos, 6)))
        if k not in self._rc:
            E = self.scanner.get_extrinsic(cam_pos, target_pos)
            idx, new, zs = self.occ.cells_along(E, self._xy)
            ok = idx >= 0
            safe = np.where(ok, idx, 0)
            pyr = self.occ.pyramid()[1]
            blocked = ok & pyr["blocked"][safe]
            has = blocked.any(axis=1)
            first = blocked.argmax(axis=1)
            rows = np.arange(len(idx))
            meas_hit = has & pyr["meas"][safe[rows, first]]
            self._rc[k] = dict(E=E, idx=idx, new=new, zs=zs, ok=ok, safe=safe, blocked=blocked,
                               has=has, first=first, overlap=float(meas_hit.mean()))
        return self._rc[k]

    def _gate(self, r):
        """Gemeinsame ICP-Pflicht: genug schon gemessene Oberfläche im Messfeld."""
        self.last_overlap = r["overlap"]
        known_mm2 = r["overlap"] * self.scanner.FIELD_MM[0] * self.scanner.FIELD_MM[1]
        return not (self.MIN_OVERLAP_MM2 and self.scan_positions and known_mm2 < self.MIN_OVERLAP_MM2)

    def gain(self, cam_pos, target_pos, r):
        raise NotImplementedError

    def score_candidate(self, cam_pos, target_pos):
        empty = (np.zeros((0, 3), dtype=np.float32), np.zeros(0, dtype=np.int32))
        self.last_rim = 0.0
        if self._known_cloud() is None:
            return 0.0, *empty
        r = self._rays(cam_pos, target_pos)
        if not self._gate(r):
            return 0.0, *empty
        g = float(self.gain(cam_pos, target_pos, r))
        self.last_gain = g
        return g, *empty

    # ── Kandidaten: gleichverteilte Stichprobe über die bekannte Oberfläche ───

    def _cap_dir(self, n, tilt_deg):
        """Zufallsrichtung gleichverteilt in der Kappe um n (bis tilt_deg)."""
        rng = self.rng
        c = rng.uniform(np.cos(np.radians(tilt_deg)), 1.0)
        s = np.sqrt(1 - c * c)
        ph = rng.uniform(0, 2 * np.pi)
        a = np.cross(n, rng.normal(size=3))
        a /= np.linalg.norm(a) + 1e-12
        b = np.cross(n, a)
        return c * n + s * (np.cos(ph) * a + np.sin(ph) * b)

    def _sample_views(self, n):
        """n erreichbare Posen: Ziel = zufälliger Punkt der bekannten Oberfläche, Kamera im Abstand DIST_RANGE
        in zufälliger Richtung (bis CAND_TILT_DEG zur Normalen)."""
        from oral_cavity import find_reachable_view
        kc = self._known_cloud()
        if kc is None:
            print("  [Literatur] noch keine Karte -> Kandidaten aus Startroute")
            return [(c, t) for c, t, _ in self.get_fixed_route()]
        pts, nrm = kc[0], kc[1]
        rng = self.rng
        out, tries, blocked = [], 0, 0
        while len(out) < n and tries < n * self.MAX_TRIES_FACTOR:
            tries += 1
            i = int(rng.integers(len(pts)))
            cam = pts[i] + self._cap_dir(nrm[i], self.CAND_TILT_DEG) * rng.uniform(*self.DIST_RANGE)
            ok, cam, _ = find_reachable_view(cam.tolist(), pts[i].tolist())
            if ok:
                out.append((cam, pts[i].tolist()))
            else:
                blocked += 1
        if blocked:
            print(f"  [{blocked}/{tries} Ziehungen durch Mundraum-Constraints gefiltert]")
        return out

    def generate_candidates(self, n=100):
        return self._sample_views(self.N_CANDS if n == 100 else n)

    def select_nbv(self, candidates, _retry=False):
        res = super().select_nbv(candidates, _retry=True)
        if res[0] is None and not _retry and not self.stop_reason:
            more = self.generate_candidates(3 * self.N_CANDS)         # eine zweite, größere Runde
            print(f"  keine gültige Pose – zweiter Versuch mit {len(more)} zusätzlichen Kandidaten")
            res = super().select_nbv(candidates + more, _retry=True)
        if res[0] is not None:
            self.gain_log.append(float(res[2]))
        return res


# ══════════════════════════════════════════════════════════════════════════════
#  Naazare et al. 2022 — regelbasiert, gewichtete Summe (WG-NBVP, Erkundungsmodus)
# ══════════════════════════════════════════════════════════════════════════════

class NaazarePlanner(LiteraturPlanner):
    """G(q) = w_f · G_f + w_v · G_v   (Gl. 1; G_m entfällt im Erkundungsmodus)

    G_f  unbekanntes Volumen im Messfeld (Gl. 2-4, Selin et al. 2019): Strahlen ab dem Sensor bis zum Treffer
         (belegte Zelle) bzw. bis zur maximalen Reichweite; jede unbekannte Zelle trägt das Volumenelement
         dV = (2 r² Δr + Δr³/6) · Δθ · sin φ · sin(Δφ/2)  bei (Gl. 3).
    G_v  -1, wenn die Pose schon einmal angefahren wurde, sonst 0 (Gl. 5).
    Ohne Fahrkosten (Paper: besser als mit). Gewichte aus Tab. II des Papers: w_f = 5, w_v = 500.
    Gf wird hier in mm³ gerechnet (nur Maßstab, die Rangfolge der Kandidaten ändert das nicht; w_v verbietet
    Wiederholung ohnehin).
    Kandidaten (Paper: RRT-Knoten, Ausrichtung = Richtung mit dem meisten unbekannten Volumen): Zufallspositionen
    wie bei den anderen Verfahren; je Position werden ORIENT_TRIES Blickrichtungen probiert, die mit dem größten G_f
    bleibt.
    """
    NAME         = "naazare"
    W_F          = 5.0
    W_V          = 500.0
    GV_RADIUS    = 0.003        # "dieselbe Pose" = Kamera näher als 3 mm an einer früheren (wie die Basis-Sperre)
    ORIENT_TRIES = 8            # Blickrichtungen je Position
    N_CANDS      = 80           # Positionen (je ORIENT_TRIES Richtungen bewertet)

    def _wedge_weights(self):
        """dV je Abtastschritt entlang der Strahlen (Gl. 3), in m³, Form (Strahlen, Abtastwerte)."""
        if getattr(self, "_dv", None) is None:
            sc = self.scanner
            xy = self._xy
            zs = np.arange(sc.z_near, sc.z_far + 1e-9, self.occ.SAMPLE)
            ah = 2 * np.arctan(sc.img_width / (2 * sc.fx))
            av = 2 * np.arctan(sc.img_height / (2 * sc.fy))
            dth, dph = ah / self.GRID[0], av / self.GRID[1]
            elev = np.arctan2(xy[:, 1], np.sqrt(1 + xy[:, 0] ** 2))
            sin_phi = np.cos(elev)                                      # φ vom Zenit, Horizont = Blickrichtung
            rr = zs[None, :] * np.sqrt(1 + xy[:, 0] ** 2 + xy[:, 1] ** 2)[:, None]      # Abstand zum Sensor
            dr = self.occ.SAMPLE
            self._dv = (2 * rr ** 2 * dr + dr ** 3 / 6.0) * dth * sin_phi[:, None] * np.sin(dph / 2)
        return self._dv

    def _gf(self, r):
        unk = self.occ.pyramid()[1]["unknown"]
        before = np.arange(r["idx"].shape[1])[None, :] < np.where(r["has"], r["first"], r["idx"].shape[1])[:, None]
        u = r["ok"] & unk[r["safe"]] & before
        return float((self._wedge_weights() * u).sum() * 1e9)         # m³ -> mm³

    def gain(self, cam_pos, target_pos, r):
        gv = 0.0
        if self.scan_positions:
            d = np.linalg.norm(np.asarray(self.scan_positions) - np.asarray(cam_pos), axis=1)
            if (d < self.GV_RADIUS).any():
                gv = -1.0
        self.last_gain_parts = (self._gf(r), gv)
        return self.W_F * self.last_gain_parts[0] + self.W_V * gv

    def generate_candidates(self, n=100):
        from oral_cavity import find_reachable_view
        n = self.N_CANDS if n == 100 else n
        kc = self._known_cloud()
        if kc is None:
            return self._sample_views(n)
        pts, nrm = kc[0], kc[1]
        rng = self.rng
        out, tries = [], 0
        while len(out) < n and tries < n * self.MAX_TRIES_FACTOR:
            tries += 1
            i = int(rng.integers(len(pts)))
            dist = rng.uniform(*self.DIST_RANGE)
            cam = pts[i] + nrm[i] * dist
            tries_o = []
            for _ in range(self.ORIENT_TRIES):
                look = -self._cap_dir(nrm[i], self.CAND_TILT_DEG)       # Blickrichtung (bis 75° gekippt)
                tgt = cam + look * dist
                tries_o.append((self._gf(self._rays(cam.tolist(), tgt.tolist())), tgt))
            best = None
            for g, tgt in sorted(tries_o, key=lambda x: -x[0]):         # meistes unbekanntes Volumen zuerst, erste erreichbare
                ok, c2, _ = find_reachable_view(cam.tolist(), tgt.tolist())
                if ok:
                    best = (c2, tgt.tolist())
                    break
            if best is not None:
                out.append(best)
        return out


# ══════════════════════════════════════════════════════════════════════════════
#  Isler et al. 2016 — Informationsgewinn aus der Entropie entlang der Strahlen
# ══════════════════════════════════════════════════════════════════════════════

class IslerPlanner(LiteraturPlanner):
    """Isler et al. 2016, Abschnitt II-IV (Volltext gelesen).

    Gewinn eines Kandidaten (Gl. 1):  G_v = Σ_Strahlen Σ_Zellen auf dem Strahl  I(x)
    Entropie je Zelle (Gl. 2)         I_o = -P ln P - (1-P) ln(1-P), P = Belegungswahrscheinlichkeit
    Sichtbarkeit (Gl. 3, 4)           I_v = P_v · I_o,   P_v(x_n) = Π_{i<n} (1 - P_o(x_i))
    Varianten von I(x):
        oa    Occlusion Aware         I_v
        uv    Unobserved Voxel        I_k = I_u · I_v   (nur unbekannte Zellen, Gl. 5, 6)
        rsv   Rear Side Voxel         I_b = 1 für unbekannte Zellen direkt hinter einer belegten Zelle auf dem Strahl (Gl. 7)
        rse   Rear Side Entropy       I_n = I_b · I_v, mit I_b = 1 für ALLE unbekannten Zellen hinter einer belegten (Gl. 8)
        comb  Combined (Gl. 10)       1·oa + 20·uv + 10·rsv + 10·rse (die Gewichte der Realexperimente im Paper)
    Standard hier: rse (im Paper in den Realexperimenten gemeinsam mit Combined am besten).
    Nutzen (Gl. 11, 12):  U_v = G_v / Σ_v G  -  C_v / Σ_v C,  gewählt wird das Maximum. C_v = Weg der Fenstermitte
    zur letzten Pose (Paper: zurückgelegte Euklidische Strecke); mit COST = False nur der Gewinn.
    Besuchte Ansichten werden nicht erneut gewählt (Basis-Sperre, wie im Paper).
    Zustände aus P: belegt >= 0,8, frei <= 0,2, sonst unbekannt (Abschnitt IV); nur Zellen im Interessequader
    zählen, Weichgewebe ist als belegt vorbelegt. Strahlen ohne Treffer ändern die Karte nicht (VOID_FREE = False,
    wie bei Isler), sie laufen bis zur Reichweite des Scanners.
    Nicht umgesetzt: Proximity Count (Gl. 9). Abweichungen: 1-mm-Gitter statt 1 cm; Kandidaten aus der gemeinsamen
    Stichprobe statt Zylinder/Kugel um das Objekt; P_hit/P_miss sind im Paper nicht angegeben.
    """
    NAME      = "isler"
    VOID_FREE = False
    VARIANT   = "rse"
    COST      = True
    W_COMB    = (1.0, 20.0, 10.0, 10.0)        # w_o, w_u, w_b, w_n (Paper, Realexperimente)

    def gain(self, cam_pos, target_pos, r):
        occ = self.occ
        p = occ.prob()
        codes = occ.codes()
        safe, ok, new = r["safe"], r["ok"], r["new"]
        Po = np.where(ok, np.minimum(p[safe], 0.999), 0.0)
        logv = np.log1p(-Po) * new
        Pv = np.exp(np.cumsum(logv, axis=1) - logv)                    # Gl. 4: Produkt über die Zellen davor
        roi = ok & occ.roi[safe] & new
        Iv = Pv * occ.entropy(p)[safe] * roi                           # Gl. 3
        unknown = roi & (codes[safe] == UNKNOWN)
        occ_cell = ok & new & (codes[safe] == OCCUPIED)
        prev_occ = np.zeros_like(occ_cell)
        prev_occ[:, 1:] = (ok & (codes[safe] == OCCUPIED))[:, :-1]     # Zelle davor auf dem Strahl belegt
        behind = (np.cumsum(occ_cell, axis=1) - occ_cell) > 0          # irgendwo davor eine belegte Zelle
        terms = {
            "oa":  lambda: Iv.sum(),
            "uv":  lambda: (Iv * unknown).sum(),                       # Gl. 6
            "rsv": lambda: float((unknown & prev_occ).sum()),          # Gl. 7
            "rse": lambda: (Iv * (unknown & behind)).sum(),            # Gl. 8
        }
        v = self.VARIANT
        if v == "comb":
            return sum(w * terms[k]() for w, k in zip(self.W_COMB, ("oa", "uv", "rsv", "rse")))
        return float(terms[v]())

    def _rank(self, scored):
        """Gl. 11: U = G/ΣG - C/ΣC über alle bewerteten Kandidaten."""
        if self.COST and scored:
            G = np.array([x[0] for x in scored])
            C = np.array([self.motion_estimate(x[1], x[2])[0] for x in scored])
            U = G / max(G.sum(), 1e-12) - C / max(C.sum(), 1e-12)
            scored = [(*x[:4], float(u), x[5]) for x, u in zip(scored, U)]
        scored.sort(key=lambda x: -x[4])
        return scored


# ══════════════════════════════════════════════════════════════════════════════
#  Vasquez-Gomez et al. 2013 — Stichprobe + hierarchische Strahlverfolgung
# ══════════════════════════════════════════════════════════════════════════════

class VasquezPlanner(LiteraturPlanner):
    """u(v) = pos(v) · reg(v) · sur(v) · dist(v)      (Gl. 1)

    pos  Erreichbarkeit/Kollisionsfreiheit  -> gemeinsame Prüfung (find_reachable_view + Fahrt-Validator)
    reg  Überlappung für die Registrierung  -> gemeinsame ICP-Pflicht (MIN_OVERLAP_MM2), Gl. 2
    sur  Zahl unbekannter Zellen im Interessequader, die die Strahlen des Kandidaten als erste nicht freie Zelle treffen
         (Gl. 3/4), per Hierarchical Ray Tracing (Algorithmus 2): Strahlbaum über drei Stufen (Zellkante 4, 2, 1 mm),
         Strahlabstand arcsin(l/d); trifft ein Strahl auf einer groben Stufe auf belegt/Gewebe, wird er verfeinert, trifft er
         auf unbekannt, zählt er die Blätter unter sich (lf) und wird nicht weiter unterteilt. Grobe Zellen = Maximum der
         Kinder (konservativ).
    dist 1 / (1 + ρ)  (Gl. 5), ρ = Abstand im Konfigurationsraum zur letzten Pose; hier SI-Einheiten:
         ρ = sqrt(Weg² [m²] + Drehwinkel² [rad²])
    Stopp, wenn der beste Kandidat weniger als SUR_MIN unbekannte Strahlen sieht (Paper: 50 Zellen bei 2 cm Auflösung;
    Zahl hier an die Strahlzahl angepasst).
    Kandidaten: gleichverteilt (Paper: 320 Ikosaeder-Ansichten bzw. 1500 Zufallsposen).
    """
    NAME    = "vasquez"
    SUR_MIN = 5          # Stoppschwelle in Blattstrahlen (Strahlen auf der feinsten Stufe)

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._tree = self._build_ray_tree()

    def _build_ray_tree(self):
        """Strahlen je Stufe (grob -> fein), Elternzeiger zur gröberen Stufe, Blattzahl lf (Gl. 6)."""
        from scipy.spatial import cKDTree
        sc = self.scanner
        ah = 2 * np.arctan(sc.img_width / (2 * sc.fx))
        av = 2 * np.arctan(sc.img_height / (2 * sc.fy))
        d = sc.z_far
        tree, dirs_prev = [], None
        for f in sorted(OccupancyMap.LEVELS, reverse=True):
            delta = np.arcsin(f * 1e-3 / d)
            nk, nj = max(1, int(round(ah / delta))), max(1, int(round(av / delta)))
            al = (np.arange(nk) - (nk - 1) / 2) * delta
            be = (np.arange(nj) - (nj - 1) / 2) * delta
            A, B = np.meshgrid(al, be)
            x, y, z = np.cos(B) * np.sin(A), np.sin(B), np.cos(B) * np.cos(A)
            xy = np.column_stack([(x / z).ravel(), (y / z).ravel()])
            keep = (np.abs(xy[:, 0]) <= sc.img_width / (2 * sc.fx) + 1e-9) & (np.abs(xy[:, 1]) <= sc.img_height / (2 * sc.fy) + 1e-9)
            xy = xy[keep]
            dirs = np.column_stack([xy, np.ones(len(xy))])
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            parent = None if dirs_prev is None else cKDTree(dirs_prev).query(dirs)[1]
            tree.append({"f": f, "xy": xy, "parent": parent, "lf": np.zeros(len(xy))})
            dirs_prev = dirs
        tree[-1]["lf"][:] = 1
        for i in range(len(tree) - 1, 0, -1):                     # Blätter von unten nach oben aufsummieren
            np.add.at(tree[i - 1]["lf"], tree[i]["parent"], tree[i]["lf"])
        print("  Strahlbaum (HRT): " + ", ".join(f"{t['f']} mm: {len(t['xy'])} Strahlen" for t in tree))
        return tree

    def hrt(self, E):
        """sur(v): Summe der Blätter unter allen Strahlen, die zuerst auf eine unbekannte Zelle treffen."""
        uno, active = 0.0, None
        for li, lv in enumerate(self._tree):
            if li == 0:
                active = np.arange(len(lv["xy"]))
            else:
                active = np.where(np.isin(lv["parent"], active))[0]
            if len(active) == 0:
                break
            st, _ = self.occ.first_nonfree(E, lv["xy"][active], lv["f"])
            uno += float(lv["lf"][active[st == 1]].sum())
            active = active[st == 2]                                   # belegt/Gewebe: nächstfeinere Stufe
        return uno

    def gain(self, cam_pos, target_pos, r):
        sur = self.hrt(r["E"])
        if sur < self.SUR_MIN:
            return 0.0
        d_mm, ang = self.motion_estimate(cam_pos, target_pos)
        rho = float(np.hypot(d_mm * 1e-3, np.radians(ang)))
        self.last_gain_parts = (sur, 1.0 / (1.0 + rho))
        return sur / (1.0 + rho)