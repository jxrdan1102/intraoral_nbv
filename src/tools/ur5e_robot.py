"""
ur5e_robot.py — UR5e mit Omnicam-Handstück: Kinematik (PyBullet), Fahrtplanung im Mund, Fahrtprüfung, Wege

Benutzt von run_auto_scan.py (ohne Anzeige) und open3d_nbv_vis.py (mit Anzeige). PyBullet läuft ohne Fenster
und nur für die Kinematik (inverse Kinematik, Gliedpositionen); es wird nichts physikalisch simuliert.

  robot = UR5e(urdf_path, base_pos)
  robot.motion_ok(cam, tgt)        Fahrt zur neuen Scanpose planen und komplett prüfen (vor der Auswahl)
  robot.execute(cam, tgt, name)    geprüfte Fahrt ausführen und Weg messen (on_frame: Anzeige je Zwischenpose)
  robot.path_summary()             Wege und Zeiten aller Fahrten

Fahrtarten, in dieser Reihenfolge probiert (die erste, die alle Prüfungen besteht, wird gefahren):
  1. direkt      im Mund bleiben: Fenstermitte geradlinig, Orientierung gleichmäßig (Slerp) zur neuen Pose
  2. Drehpunkt   Schaft um einen Punkt in der Mundöffnung kippen/neigen/drehen (wie ein Zahnarzt an der
                 Lippe), dabei die Eintauchtiefe anpassen; ggf. vorher ein Stück (15/30 mm) zurückziehen
  3. raus        entlang des Schafts aus dem Mund ziehen, vor dem Mund umsetzen, entlang des neuen Schafts
                 einfahren (der sichere Rückfall; bei jeder Scanpose vorab geprüft: ACCESS_PATH_CHECK)
  Vorgemerkt, nicht gebaut: Bahnplanung im Gelenkraum (RRT-Connect), falls alle drei scheitern.

Prüfungen je Fahrt:
  • Geometrie (1. und 2.): jede Zwischenpose im Abstand <= 2 mm / 2° mit oral_cavity.pose_collision
    (gleiche Regeln wie für Scanposen: Kopf darf Gewebe leicht eindrücken, Körper hält Abstand, Zähne 1 mm)
  • Roboter (alle): Zwischenposen alle <= 5 mm / 5° per IK anfahren; Abweichung <= 3 mm / 3°, Eindringen ins
    Gewebe Kopf <= 2,5 mm / Griff <= 1 mm (tatsächlich erreichte Pose), im Mund kein Gelenksprung > 45°

Begriffe: "cam" = Mitte des Scanfensters (Weltkoordinaten, m), "orn" = Orientierung des Handstücks als
Quaternion [x, y, z, w]; die z-Achse zeigt entlang des Schafts vom Flansch zur Spitze.
"""

import os
import numpy as np
import pybullet as p

import oral_cavity

_PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
URDF_PATH = os.path.join(_PROJECT_DIR, "models", "ur5e", "ur5e.urdf")
# Roboterbasis: 70 cm vor dem Kopf, 20 cm unter dem Kiefer. Getestet mit der UR5e-URDF und dem nachgemessenen
# Handstück: 31/31 Fahrten (Startposen + zufällige Scanposen, inkl. Umsetzen vor dem Mund) ohne Abweichung.
BASE_POS = [-0.2, -0.7, -0.2]

SPEED_MM_S  = 50.0     # angenommene Fahrgeschwindigkeit der Fenstermitte (für die geschätzte Fahrzeit)
SPEED_DEG_S = 30.0     # angenommene Drehgeschwindigkeit des Handstücks


def slerp(q0, q1, a):
    """Kugel-Interpolation zwischen zwei Quaternionen (a = 0..1)."""
    q0, q1 = np.array(q0, float), np.array(q1, float)
    d = np.dot(q0, q1)
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
    else:
        th = np.arccos(d)
        q = (np.sin((1 - a) * th) * q0 + np.sin(a * th) * q1) / np.sin(th)
    return (q / np.linalg.norm(q)).tolist()


def smooth(a):
    """Sanftes Anfahren/Abbremsen (0..1 -> 0..1)."""
    return a * a * (3 - 2 * a)


def q2R(q):
    return np.array(p.getMatrixFromQuaternion(q)).reshape(3, 3)


def _angle_deg(R0, R1):
    return float(np.degrees(np.arccos(np.clip((np.trace(R0.T @ R1) - 1) / 2, -1, 1))))


class Leg:
    """Ein Fahrabschnitt: pose(a) liefert für a = 0..1 (Fenstermitte, Quaternion).
    linear:  Fenstermitte geradlinig, Orientierung per Slerp
    pivot:   Drehpunkt P (bewegt sich von P0 nach P1) bleibt auf der Schaftachse; das Handstück dreht sich
             um P, der Abstand P -> Fenstermitte (im Handstück gemessen) ändert sich gleichmäßig"""

    def __init__(self, kind, c0, q0, c1, q1, P0=None, P1=None, outside=False):
        self.kind = kind
        self.outside = outside          # Abschnitt vor dem Mund: Gelenke dürfen umgreifen (siehe _robot_ok)
        self.c0, self.c1 = np.asarray(c0, float), np.asarray(c1, float)
        self.q0, self.q1 = list(q0), list(q1)
        if kind == "pivot":
            self.P0, self.P1 = np.asarray(P0, float), np.asarray(P1, float)
            self.l0 = q2R(q0).T @ (self.c0 - self.P0)
            self.l1 = q2R(q1).T @ (self.c1 - self.P1)
        n = 40
        poses = [self.pose(a) for a in np.linspace(0, 1, n + 1)]
        self.length_mm = sum(np.linalg.norm(poses[i + 1][0] - poses[i][0]) for i in range(n)) * 1e3
        self.rot_deg = _angle_deg(q2R(q0), q2R(q1))

    def pose(self, a):
        q = slerp(self.q0, self.q1, a)
        if self.kind == "pivot":
            P = (1 - a) * self.P0 + a * self.P1
            return P + q2R(q) @ ((1 - a) * self.l0 + a * self.l1), q
        return (1 - a) * self.c0 + a * self.c1, q

    def n_steps(self, mm, deg, minimum=2):
        return int(max(minimum, np.ceil(self.length_mm / mm), np.ceil(self.rot_deg / deg)))

    def frames(self, mm, deg, eased=False, minimum=2):
        n = self.n_steps(mm, deg, minimum)
        return [self.pose(smooth(t / n) if eased else t / n) for t in range(1, n + 1)]


class UR5e:
    HOME = [0, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0]   # Ausgangsstellung (rad)

    # Fahrtprüfung (Roboter): so viel darf die tatsächlich erreichte Pose von der gewünschten abweichen
    MAX_POS_DEV_MM  = 3.0
    MAX_ORI_DEV_DEG = 3.0
    MAX_HEAD_PEN_MM = 2.5     # Kopf darf bis zur Gewebetoleranz eindrücken (+ Messunschärfe)
    MAX_BODY_PEN_MM = 1.0     # Griff/Körper
    MAX_JOINT_STEP_DEG = 45.0 # größere Gelenkänderung zwischen zwei nahen Zwischenposen = IK springt um
    IK_STEP = (5.0, 5.0)      # Zwischenposen für die IK-Prüfung alle 5 mm / 5°
    GEO_STEP = (2.0, 2.0)     # Zwischenposen für die Geometrieprüfung alle 2 mm / 2°

    # Fahrtarten
    PIVOT_MAX_OFF_MM = 25.0           # Drehpunkt nur, wenn beide Schaftachsen so nah an der Mundmitte vorbeigehen
    PIVOT_RETRACT_MM = (0.0, 15.0, 30.0)
    KIND_NAMES = {"direkt": "direkt", "drehpunkt": "Drehpunkt", "raus": "raus/rein", "anfahrt": "Anfahrt"}

    def __init__(self, urdf_path=URDF_PATH, base_pos=BASE_POS):
        self.client = p.connect(p.DIRECT)
        self.id = p.loadURDF(urdf_path, basePosition=base_pos, useFixedBase=True, physicsClientId=self.client)
        n = p.getNumJoints(self.id, physicsClientId=self.client)
        info = [p.getJointInfo(self.id, i, physicsClientId=self.client) for i in range(n)]
        self.joints = [i for i in range(n) if info[i][2] == p.JOINT_REVOLUTE]     # die 6 Drehgelenke
        self.ee_link = n - 1                                                       # Flansch (tool0)
        self.lo = np.array([info[i][8] for i in self.joints])                      # Gelenkgrenzen (URDF)
        self.hi = np.array([info[i][9] for i in self.joints])
        self.base_pos = np.asarray(base_pos, float)
        self.scanner_len = oral_cavity.scanner_flange_offset_m()                   # Flansch -> Fenstermitte
        self.current = None                                                        # (cam, orn, tgt) nach dem letzten Scan
        self.log = []                                                              # ausgeführte Fahrten
        self.n_checked = 0
        self._plans = {}                                                           # geprüfte Fahrten je Zielpose
        self.set_joints(self.HOME)

    # ── Gelenke ───────────────────────────────────────────────────────────────

    def set_joints(self, q):
        for i, j in enumerate(self.joints):
            p.resetJointState(self.id, j, q[i], physicsClientId=self.client)

    def get_joints(self):
        return [p.getJointState(self.id, j, physicsClientId=self.client)[0] for j in self.joints]

    def fit_to_limits(self, q, ref=None):
        """PyBullet-IK hält die Gelenkgrenzen nicht ein und gibt Winkel ohne Bezug zur alten Stellung zurück.
        Jeder Winkel wird um volle Umdrehungen (±360°, ±720°) verschoben – das ist dieselbe Stellung – und zwar
        so, dass er in die URDF-Grenzen passt und (wenn ref gegeben ist) möglichst nah am bisherigen Winkel
        liegt. Sonst sähe es wie ein Sprung um 360° aus, obwohl sich am Roboter nichts ändert. Passt keine
        Variante, wird auf die Grenze geklemmt; die Pose weicht dann ab und die Fahrtprüfung verwirft sie."""
        out = []
        for i, (v, lo, hi) in enumerate(zip(q, self.lo, self.hi)):
            opts = [v + k * 2 * np.pi for k in (0, -1, 1, -2, 2) if lo <= v + k * 2 * np.pi <= hi]
            if not opts:
                v = min(max(v, lo), hi)
            elif ref is not None:
                v = min(opts, key=lambda w: abs(w - ref[i]))
            else:
                v = opts[0]
            out.append(float(v))
        return out

    # ── Posen ─────────────────────────────────────────────────────────────────

    def ee_pose(self):
        """Flansch: Position (m) und Quaternion."""
        st = p.getLinkState(self.id, self.ee_link, computeForwardKinematics=True, physicsClientId=self.client)
        return np.array(st[4]), st[5]

    def scanner_pose(self):
        """Tatsächliche Fenstermitte und Drehmatrix des Handstücks aus der aktuellen Gelenkstellung."""
        ee_p, ee_q = self.ee_pose()
        R = q2R(ee_q)
        return ee_p + R[:, 2] * self.scanner_len, R

    def link_positions(self):
        """Positionen der Glieder (für die Anzeige als Zylinderkette), Basis zuerst."""
        pts = [self.base_pos.copy()]
        for i in range(p.getNumJoints(self.id, physicsClientId=self.client)):
            pt = np.array(p.getLinkState(self.id, i, computeForwardKinematics=True,
                                         physicsClientId=self.client)[0])
            if np.linalg.norm(pt - pts[-1]) > 0.003:
                pts.append(pt)
        return pts

    @staticmethod
    def orientation_for(cam, tgt):
        """Kollisionsfreie Handstück-Orientierung für Fenstermitte cam mit Blick auf tgt (Quaternion)."""
        R, _ = oral_cavity.scanner_pose(cam, tgt)
        if R is not None:
            return oral_cavity.rot_to_quat(R)
        # Notlösung (sollte nicht vorkommen, Kandidaten sind vorher geprüft): Schaft entlang der Blickachse
        fwd = np.asarray(tgt, float) - np.asarray(cam, float)
        fwd /= np.linalg.norm(fwd) + 1e-8
        return p.getQuaternionFromEuler([np.pi - np.arcsin(fwd[2]), 0, np.arctan2(fwd[0], fwd[1])])

    def move_to(self, cam, orn):
        """Gelenke per IK so stellen, dass die Fenstermitte bei cam mit Orientierung orn liegt.
        Ein einzelner IK-Aufruf ist oft cm-ungenau, deshalb bis zu 30-mal nachlösen (je 300 Iterationen)."""
        ee_pos = np.asarray(cam, float) - q2R(orn)[:, 2] * self.scanner_len       # Flanschpunkt
        q = q_ref = self.get_joints()
        for _ in range(30):
            q = p.calculateInverseKinematics(self.id, self.ee_link, ee_pos.tolist(), orn,
                                             maxNumIterations=300, residualThreshold=1e-6,
                                             physicsClientId=self.client)
            q = self.fit_to_limits(q[:6], ref=q_ref)
            self.set_joints(q)
            if np.linalg.norm(self.ee_pose()[0] - ee_pos) < 2e-4:
                break
        return q

    def pose_error(self, cam_cmd, orn_cmd):
        """Abweichung der erreichten von der gewünschten Pose und Eindringen ins Gewebe:
        (Position mm, Winkel °, Kopf im Gewebe mm, Griff im Gewebe mm)."""
        tip, R = self.scanner_pose()
        dpos = np.linalg.norm(tip - np.asarray(cam_cmd)) * 1e3
        head, body = oral_cavity.pose_penetration(tip, R)
        return dpos, _angle_deg(q2R(orn_cmd), R), head, body

    # ── Fahrten planen ────────────────────────────────────────────────────────

    def plan_options(self, cam, tgt):
        """Mögliche Fahrten zur neuen Pose in der Reihenfolge, in der sie probiert werden: [(Art, [Leg])]."""
        cam = np.asarray(cam, float)
        q1 = self.orientation_for(cam, tgt)
        R1 = q2R(q1)
        out1 = oral_cavity.retract_point(cam, tgt, R=R1)
        if self.current is None:                       # erster Anflug aus der Ausgangsstellung
            c0, R0 = self.scanner_pose()
            q0 = oral_cavity.rot_to_quat(R0)
            return [("anfahrt", [Leg("linear", c0, q0, out1, q1, outside=True), Leg("linear", out1, q1, cam, q1)])]

        c0, q0, t0 = self.current
        R0 = q2R(q0)
        opts = [("direkt", [Leg("linear", c0, q0, cam, q1)])]

        M = oral_cavity.mouth_center_m()
        z0, z1 = R0[:, 2], R1[:, 2]
        P0 = c0 + z0 * np.dot(M - c0, z0)              # Punkt der alten Schaftachse an der Mundöffnung
        P1 = cam + z1 * np.dot(M - cam, z1)
        if max(np.linalg.norm(P0 - M), np.linalg.norm(P1 - M)) * 1e3 < self.PIVOT_MAX_OFF_MM:
            for d in self.PIVOT_RETRACT_MM:
                c0b, c1b = c0 - z0 * d * 1e-3, cam - z1 * d * 1e-3     # ein Stück entlang des Schafts zurück
                legs = [Leg("linear", c0, q0, c0b, q0)] if d else []
                legs.append(Leg("pivot", c0b, q0, c1b, q1, P0, P1))
                if d:
                    legs.append(Leg("linear", c1b, q1, cam, q1))
                opts.append(("drehpunkt", legs))

        out0 = oral_cavity.retract_point(c0, t0, R=R0)
        opts.append(("raus", [Leg("linear", c0, q0, out0, q0), Leg("linear", out0, q0, out1, q1, outside=True),
                              Leg("linear", out1, q1, cam, q1)]))
        return opts

    def _geometry_ok(self, legs):
        """Handstück an jeder Zwischenpose (<= 2 mm / 2°) gegen Gewebe und Zähne prüfen."""
        for leg in legs:
            for c, q in leg.frames(*self.GEO_STEP):
                hit = oral_cavity.pose_collision(c, q2R(q))
                if hit:
                    return hit
        return None

    def _robot_ok(self, legs):
        """Zwischenposen per IK anfahren und prüfen (Abweichung, Gewebe, Gelenksprung). Gelenke danach zurück.
        Vor dem Mund (Umsetzen bei raus/rein, erster Anflug) zählt ein Gelenksprung nicht: dort ist Platz, und
        ein Roboter würde einfach im Gelenkraum umgreifen. Im Mund ist ein Sprung dagegen ein Ausschlussgrund."""
        saved = self.get_joints()
        why = None
        try:
            q_prev = np.array(saved)
            for leg in legs:
                for c, o in leg.frames(*self.IK_STEP):
                    q = np.array(self.move_to(c, o))
                    dpos, dori, h, b = self.pose_error(c, o)
                    jump = np.degrees(np.abs(q - q_prev).max())
                    q_prev = q
                    if dpos > self.MAX_POS_DEV_MM or dori > self.MAX_ORI_DEV_DEG:
                        why = f"IK-Abweichung {dpos:.0f} mm / {dori:.0f}°"
                    elif h > self.MAX_HEAD_PEN_MM or b > self.MAX_BODY_PEN_MM:
                        why = f"Gewebe: Kopf {h:.1f} mm, Griff {b:.1f} mm"
                    elif not leg.outside and jump > self.MAX_JOINT_STEP_DEG:
                        why = f"Gelenksprung {jump:.0f}°"
                    if why:
                        return why
        finally:
            self.set_joints(saved)
        return None

    def plan(self, cam, tgt, verbose=False):
        """Erste Fahrtart, die alle Prüfungen besteht: (Art, legs) oder (None, Gründe)."""
        reasons = []
        for kind, legs in self.plan_options(cam, tgt):
            if kind in ("direkt", "drehpunkt"):
                hit = self._geometry_ok(legs)
                if hit:
                    reasons.append(f"{kind}: {hit}")
                    continue
            why = self._robot_ok(legs)
            if why:
                reasons.append(f"{kind}: {why}")
                continue
            return kind, legs
        return None, reasons

    def motion_ok(self, cam, tgt, verbose=True, **_):
        """Fahrt zur Pose planen und komplett prüfen (für den Planer). Die gefundene Fahrt wird gemerkt und
        von execute() gefahren."""
        self.n_checked += 1
        kind, legs = self.plan(cam, tgt)
        if kind is None:
            if verbose:
                print(f"    Fahrt verworfen: {'; '.join(legs[-2:])}")
            return False
        self._plans[self._key(cam, tgt)] = (kind, legs)
        return True

    @staticmethod
    def _key(cam, tgt):
        return tuple(np.round(np.r_[cam, tgt], 6))

    # ── Fahren + Weg messen ───────────────────────────────────────────────────

    def execute(self, cam, tgt, name="", on_frame=None, frame_step=(2.0, 2.0)):
        """Geprüfte Fahrt zur Pose ausführen (Zwischenposen alle frame_step mm/°, sanft beschleunigt) und den
        Weg messen. on_frame(): wird nach jeder Zwischenpose aufgerufen (Anzeige); False bricht ab."""
        plan = self._plans.pop(self._key(cam, tgt), None)
        if plan is None:
            kind, legs = self.plan(cam, tgt)
            if kind is None:                       # nichts geprüft-fahrbar: sicheren Rückfall fahren
                kind, legs = self.plan_options(cam, tgt)[-1]
        else:
            kind, legs = plan
        self._plans.clear()
        worst = np.zeros(4)
        joint_rad = 0.0
        q_prev = np.array(self.get_joints())
        for leg in legs:
            for c, o in leg.frames(*frame_step, eased=True, minimum=6):
                q = np.array(self.move_to(c, o))
                joint_rad += float(np.abs(q - q_prev).sum())
                q_prev = q
                worst = np.maximum(worst, self.pose_error(c, o))
                if on_frame is not None and on_frame() is False:
                    return None
        self.current = (np.asarray(cam, float), legs[-1].q1, list(tgt))
        st = {
            "name": name, "art": kind,
            "weg_mm": float(sum(l.length_mm for l in legs)),
            "drehung_grad": float(sum(l.rot_deg for l in legs)),
            "gelenkweg_rad": joint_rad,
            "zeit_s": float(sum(max(l.length_mm / SPEED_MM_S, l.rot_deg / SPEED_DEG_S) for l in legs)),
            "max_pos_mm": float(worst[0]), "max_ori_grad": float(worst[1]),
            "kopf_gewebe_mm": float(worst[2]), "griff_gewebe_mm": float(worst[3]),
        }
        self.log.append(st)
        return st

    @classmethod
    def format_move(cls, st):
        flag = "  <-- prüfen" if (st["max_pos_mm"] > 5 or st["max_ori_grad"] > 3 or st["kopf_gewebe_mm"] > 2.0
                                  or st["griff_gewebe_mm"] > 0.5) else ""
        return (f"Fahrt {st['name']} ({cls.KIND_NAMES[st['art']]}): {st['weg_mm']:.0f} mm, {st['drehung_grad']:.0f}°, "
                f"Gelenke {st['gelenkweg_rad']:.2f} rad, ~{st['zeit_s']:.1f} s | Abw. max {st['max_pos_mm']:.1f} mm / "
                f"{st['max_ori_grad']:.1f}°, im Gewebe: Kopf {st['kopf_gewebe_mm']:.1f} mm, "
                f"Griff {st['griff_gewebe_mm']:.1f} mm{flag}")

    def path_summary(self):
        """Wege aller Fahrten nach dem ersten Anflug (der hängt nur von der Ausgangsstellung ab) + Anflug extra."""
        moves = [m for m in self.log if m["art"] != "anfahrt"]
        first = [m for m in self.log if m["art"] == "anfahrt"]
        s = {
            "fahrten": len(moves),
            "fahrten_je_art": {k: sum(m["art"] == k for m in moves) for k in ("direkt", "drehpunkt", "raus")},
            "ausfahrten_aus_dem_mund": sum(m["art"] == "raus" for m in moves),
            "weg_mm": sum(m["weg_mm"] for m in moves),
            "drehung_grad": sum(m["drehung_grad"] for m in moves),
            "gelenkweg_rad": sum(m["gelenkweg_rad"] for m in moves),
            "fahrzeit_s": sum(m["zeit_s"] for m in moves),
            "anflug_weg_mm": sum(m["weg_mm"] for m in first),
            "max_pos_abw_mm": max([m["max_pos_mm"] for m in self.log] or [0.0]),
            "max_kopf_gewebe_mm": max([m["kopf_gewebe_mm"] for m in self.log] or [0.0]),
            "max_griff_gewebe_mm": max([m["griff_gewebe_mm"] for m in self.log] or [0.0]),
            "geschwindigkeit_annahme": [SPEED_MM_S, SPEED_DEG_S],
        }
        n = max(s["fahrten"], 1)
        s["weg_mm_pro_fahrt"] = s["weg_mm"] / n
        s["fahrzeit_s_pro_fahrt"] = s["fahrzeit_s"] / n
        return s

    @staticmethod
    def format_summary(s):
        k = s["fahrten_je_art"]
        n = max(s["fahrten"], 1)
        return [
            f"Fahrten nach dem ersten Anflug: {s['fahrten']} (direkt {k['direkt']}, Drehpunkt {k['drehpunkt']}, "
            f"raus/rein {k['raus']}) -> {s['ausfahrten_aus_dem_mund']}x aus dem Mund",
            f"Fahrweg Scanner (Fenstermitte): {s['weg_mm']:.0f} mm gesamt, Ø {s['weg_mm_pro_fahrt']:.0f} mm pro Fahrt; "
            f"Drehung {s['drehung_grad']:.0f}° gesamt (Ø {s['drehung_grad'] / n:.0f}°)",
            f"Gelenkweg (Summe aller 6 Gelenke): {s['gelenkweg_rad']:.1f} rad gesamt, Ø {s['gelenkweg_rad'] / n:.2f} rad",
            f"Fahrzeit geschätzt ({s['geschwindigkeit_annahme'][0]:.0f} mm/s, {s['geschwindigkeit_annahme'][1]:.0f}°/s): "
            f"{s['fahrzeit_s']:.0f} s gesamt, Ø {s['fahrzeit_s_pro_fahrt']:.1f} s pro Fahrt (ohne Scanzeit)",
            f"Erster Anflug aus der Ausgangsstellung: {s['anflug_weg_mm']:.0f} mm",
            f"Größte Abweichung beim Fahren: {s['max_pos_abw_mm']:.1f} mm; im Gewebe max Kopf "
            f"{s['max_kopf_gewebe_mm']:.1f} mm, Griff {s['max_griff_gewebe_mm']:.1f} mm",
        ]

    def disconnect(self):
        p.disconnect(self.client)
