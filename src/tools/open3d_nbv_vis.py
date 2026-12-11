"""
open3d_nbv_vis.py — NBV mit UR5e und Live-3D-Ansicht (Baseline oder Volumen-Variante)

Ablauf: Szene, Scanner, Karte und Planer anlegen -> Roboter laden -> Fenster öffnen ->
Phase 1: Startposen anfahren und scannen -> Phase 2: NBV-Schleife, bis der Planer fertig meldet ->
Ergebnisse speichern -> Fenster bleibt offen.

Ausführen (aus src/):
    poetry run python tools/open3d_nbv_vis.py [Optionen]
Optionen:
    --ideal                exakte Pose (kein Rauschen, kein ICP)
    --no-icp               Pose-Rauschen ohne ICP (zeigt, was ICP bringt)
    --noise-mm=0.5         Pose-Rauschen Translation (σ, mm)
    --noise-deg=0.3        Pose-Rauschen Rotation (σ, Grad)
    --view-angle=60        Winkel zwischen Blickrichtung und Schaft des Handstücks (Grad)
    --planner=volumen      zweite Planer-Variante mit Volumenkarte (TSDF + Freiraum); Standard: voxel (Baseline)
    --ohne-ausgleich       kein Pose-Ausgleich gegen ICP-Drift (pose_graph.py)
    --fahrkosten=0.1       Abzug für lange Fahrten in der Kandidaten-Reihenfolge (0 = aus)
    --mund=mund_spalt20    anderes Mundmodell aus models/<name>/ (z. B. Lippen/Wangen abgehalten)
    --snapshots            nach jedem Scan eine STL der getroffenen Fläche speichern (viel Platz)

Anzeige: Kiefer im Kopf (ungescannt dunkel, gescannt blau -> grün, neuester Scan gelb), rechts daneben
wächst die gescannte Fläche. Taste T blendet das Weichgewebe aus.
Der Roboter fährt im Mund direkt oder kippt um die Lippe als Drehpunkt; nur wenn beides nicht geht, fährt
er aus dem Mund und wieder hinein (ur5e_robot.py). Jede Fahrt wird mit Weg und Zeit protokolliert.
Ergebnisse in src/results/scan_progress/baseline/ (bzw. .../volumen/):
    rekonstruktion.stl   Endmodell aus den registrierten Scans (mm)
    scan_final.stl/.ply  nur zur Ansicht: getroffene Dreiecke der Original-STL (mm)

Hilfsdateien: ur5e_robot.py (Kinematik + Fahrtprüfung), vis_geometry.py (Zeichnen),
scan_progress.py (Einfärben + Export).
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import time
import numpy as np
import open3d as o3d
o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)   # z. B. Warnungen bei minimiertem Fenster

import oral_cavity

# ── Optionen ──────────────────────────────────────────────────────────────────
def _opt(name, default):
    for a in sys.argv[1:]:
        if a.startswith(f"--{name}="):
            v = a.split("=", 1)[1]
            return v if isinstance(default, str) else float(v)
    return default

IDEAL_POSE  = "--ideal" in sys.argv        # exakte Pose (kein Rauschen, kein ICP)
USE_ICP     = "--no-icp" not in sys.argv and not IDEAL_POSE
NOISE_T_MM  = 0.0 if IDEAL_POSE else _opt("noise-mm", 0.5)
NOISE_R_DEG = 0.0 if IDEAL_POSE else _opt("noise-deg", 0.3)
SNAPSHOTS   = "--snapshots" in sys.argv
PLANNER     = _opt("planner", "voxel")       # voxel (Baseline) oder volumen
GLOBAL_OPT  = "--ohne-ausgleich" not in sys.argv
FAHRKOSTEN  = _opt("fahrkosten", -1.0)          # < 0 = Standardwert aus nbv_blind.py
MUND        = _opt("mund", "")
oral_cavity.set_mouth(MUND)
oral_cavity.OMNI_VIEW_ANGLE_DEG = _opt("view-angle", oral_cavity.OMNI_VIEW_ANGLE_DEG)   # vor allem anderen setzen

# ── Pfade und feste Einstellungen ─────────────────────────────────────────────
_SRC_DIR     = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
_PROJECT_DIR = os.path.abspath(os.path.join(_SRC_DIR, ".."))
STL_PATH     = os.path.join(_PROJECT_DIR, "models", "_UpperJaw.stl")
EXPORT_DIR   = os.path.join(_SRC_DIR, "results", "scan_progress",
                            ("baseline" if PLANNER == "voxel" else PLANNER) + ("_" + MUND if MUND else ""))

FRAME_STEP = (2.0, 2.0)         # Animation: ein Bild alle 2 mm / 2° der Scannerbewegung
SLEEP = 0.012                   # Pause pro Bild (s)
MAX_ROUNDS = 200                # Sicherung; normalerweise stoppt der Planer vorher (MAX_SCANS = 150)
RESULT_OFFSET = np.array([0.15, 0.0, 0.0])   # Ergebnis-Ansicht 15 cm rechts neben dem Kopf
GROUND_Z = -0.095               # Bodengitter unter dem Kopf

# ── Szene, Scanner, Karte, Planer, Roboter ────────────────────────────────────
from scene import Scene
from scanner import VirtualScanner
from registration import RegisteringTSDFMap
from nbv_blind import BlindNBVPlanner
from nbv_volumetric import VolumetricNBVPlanner
from scan_progress import ScanProgress
from ur5e_robot import UR5e, URDF_PATH, BASE_POS
import vis_geometry as geo

scene = Scene(STL_PATH)
scanner = VirtualScanner(scene)
tsdf = RegisteringTSDFMap(scanner, voxel_size=0.001, reference_mesh=scene.mesh,
                          noise_t_mm=NOISE_T_MM, noise_r_deg=NOISE_R_DEG, use_icp=USE_ICP, global_opt=GLOBAL_OPT)
planner = (VolumetricNBVPlanner if PLANNER == "volumen" else BlindNBVPlanner)(scene, scanner, tsdf)
if FAHRKOSTEN >= 0:
    planner.MOTION_PENALTY = FAHRKOSTEN
if not USE_ICP:
    planner.MIN_OVERLAP_MM2 = 0.0      # ohne ICP braucht es keine Überlappung

robot = UR5e(URDF_PATH, BASE_POS)
planner.motion_validator = robot.motion_ok   # der Planer prüft seine besten Kandidaten auf Fahrbarkeit
# (gefahren wird hier in animate_to, damit jede Zwischenpose gezeichnet werden kann)

# ── Fenster und feste Geometrie ───────────────────────────────────────────────
scan_prog = ScanProgress(scene.mesh)          # gleiche Dreiecks-Reihenfolge wie scene.mesh
jaw_mesh = o3d.geometry.TriangleMesh(scene.mesh)
jaw_mesh.vertex_colors = o3d.utility.Vector3dVector(scan_prog.colors())   # anfangs alles dunkel

os.makedirs(EXPORT_DIR, exist_ok=True)
for _f in os.listdir(EXPORT_DIR):             # alte Läufe aufräumen
    if _f.startswith("scan_") and _f.endswith((".stl", ".ply")):
        os.remove(os.path.join(EXPORT_DIR, _f))

vis = o3d.visualization.VisualizerWithKeyCallback()
vis.create_window("NBV — " + ("Baseline" if PLANNER == "voxel" else "Volumenkarte"), width=1280, height=720)
opt = vis.get_render_option()
opt.background_color = np.array([0.12, 0.12, 0.18])
opt.light_on = True
opt.mesh_show_back_face = True

vis.add_geometry(jaw_mesh)
vis.add_geometry(geo.ground(GROUND_Z))
tissue_meshes = [m for m, _ in oral_cavity.get_o3d_meshes()]
for m in tissue_meshes:
    m.compute_vertex_normals()
    vis.add_geometry(m)

_tissue_visible = [True]
def _toggle_tissue(v):                        # Taste T: Weichgewebe ein-/ausblenden
    for m in tissue_meshes:
        if _tissue_visible[0]:
            v.remove_geometry(m, reset_bounding_box=False)
        else:
            v.add_geometry(m, reset_bounding_box=False)
    _tissue_visible[0] = not _tissue_visible[0]
    return False
vis.register_key_callback(ord("T"), _toggle_tissue)

_box = o3d.geometry.LineSet.create_from_axis_aligned_bounding_box(scene.mesh.get_axis_aligned_bounding_box())
_box.translate(RESULT_OFFSET)                 # Rahmen = Größe des Kiefers, darin wächst das Ergebnis
_box.paint_uniform_color([0.40, 0.40, 0.50])
vis.add_geometry(_box)

vc = vis.get_view_control()
vc.set_zoom(0.5)
vc.set_front([0.4, -0.8, 0.45])
vc.set_up([0, 0, 1])
vc.set_lookat([0.065, -0.03, -0.01])

dyn_geoms, result_geoms = [], []              # Arm + Scanner / wachsendes Ergebnis

def _replace(geoms, new_list):
    for g in geoms:
        vis.remove_geometry(g, reset_bounding_box=False)
    geoms.clear()
    for g in new_list:
        vis.add_geometry(g, reset_bounding_box=False)
        geoms.append(g)

def _draw_robot():
    cam, R = robot.scanner_pose()             # tatsächlich erreichte Pose, nicht die gewünschte
    _replace(dyn_geoms, geo.arm(robot.link_positions()) + geo.scanner(cam, R))

# ── Fahren (mit Anzeige) ──────────────────────────────────────────────────────
def animate_to(cam, tgt, name):
    """Scanner sichtbar zur Pose fahren (geprüfte Fahrt aus robot.motion_ok: direkt, um den Drehpunkt an der
    Lippe oder raus/rein) und Weg + Abweichungen protokollieren."""
    def frame():
        if not vis.poll_events():
            return False
        _draw_robot()
        vis.update_renderer()
        time.sleep(SLEEP)
    st = robot.execute(cam, tgt, name, on_frame=frame, frame_step=FRAME_STEP)
    if st is None:                            # Fenster geschlossen
        return False
    print("    " + robot.format_move(st))
    return True

# ── Ein Scan ──────────────────────────────────────────────────────────────────
def do_scan(cam, tgt, name, color):
    """Scannen, in die Karte einfügen (Rauschen + ICP), Anzeige aktualisieren."""
    print(f"  Scan: {name}")
    pts, depth, extrinsic, tids = scanner.scan(cam, tgt)
    tsdf.integrate(pts, depth, extrinsic, tids, any_depth=scanner.last_any_depth)
    planner.scan_positions.append(cam)
    print("  " + tsdf.last_report())

    n_new = scan_prog.register(tids, len(planner.scan_positions) - 1) if tsdf.last_accepted else 0
    jaw_mesh.vertex_colors = o3d.utility.Vector3dVector(scan_prog.colors())
    vis.update_geometry(jaw_mesh)
    result = scan_prog.submesh(highlight_latest=True)
    result.translate(RESULT_OFFSET)
    _replace(result_geoms, [result])
    print(f"  Karte: {len(tsdf.known_voxels):,} bekannte Voxel   "
          f"(Anzeige: +{n_new:,} Dreiecke, {100 * scan_prog.seen_fraction:.1f} % der Kiefer-STL getroffen)")
    if PLANNER == "volumen":
        v = planner.volume.stats()
        print(f"  Volumenkarte: {v['oberflaeche']:,} Oberfläche, {v['frei']:,} frei, {v['unbekannt']:,} unbekannt")
    if SNAPSHOTS:
        scan_prog.export(os.path.join(EXPORT_DIR, f"scan_step_{len(planner.scan_positions):02d}.stl"))

    vis.add_geometry(geo.ray(np.array(cam), np.array(tgt), color), reset_bounding_box=False)
    vis.add_geometry(geo.sphere(np.array(tgt), 0.0015, color), reset_bounding_box=False)
    vis.update_renderer()

# ── Phase 1: Startposen ───────────────────────────────────────────────────────
print("\nStarte NBV-Visualisierung…")
_draw_robot()
print("\n=== Phase 1: Startposen ===")
for cam, tgt, name in planner.start_route():    # nur anfahrbare Startposen (sonst Ersatz für denselben Kiefer)
    if not vis.poll_events():
        break
    if not animate_to(cam, tgt, name):
        break
    do_scan(cam, tgt, name, color=[0.0, 0.8, 1.0])
    time.sleep(0.8)

# ── Phase 2: NBV-Schleife ─────────────────────────────────────────────────────
print("\n=== Phase 2: NBV-Schleife ===")
for i in range(MAX_ROUNDS):
    if not vis.poll_events():
        break
    done, why = planner.check_complete()
    if done:
        print(f"\nAutomatisch fertig: {why}")
        break
    print(f"\n--- NBV {i + 1} ---")
    cam, tgt, score, _ = planner.select_nbv(planner.generate_candidates())
    if cam is None or score < 1e-4:
        print(f"\nAutomatisch fertig: {planner.stop_reason or 'kein fahrbarer Kandidat mit Gewinn mehr'}")
        break
    d_mm, ang, pen = planner.last_motion
    print(f"  Gewählt: Score {score:.2f}, Fahrkosten -{pen:.2f} (geschätzt {d_mm:.0f} mm, {ang:.0f}°)")
    if not animate_to(cam, tgt, f"NBV-{i + 1}"):
        break
    do_scan(cam, tgt, f"NBV-{i + 1}", color=[1.0, 0.6, 0.0])
    time.sleep(0.8)

# ── Ergebnis ──────────────────────────────────────────────────────────────────
print("\nFahrten:")
for line in robot.format_summary(robot.path_summary()):
    print("  " + line)
print(f"\nRegistrierung gesamt: {len(tsdf.reg_log)} Scans, {tsdf.n_rejected} verworfen, "
      f"Punktfehler RMS {tsdf.mean_point_error_mm():.2f} mm, "
      f"Modellfehler (Abstand zur Oberfläche) {tsdf.model_error_mm():.2f} mm")

if scan_prog.export(os.path.join(EXPORT_DIR, "scan_final.stl"), os.path.join(EXPORT_DIR, "scan_final.ply")):
    print(f"\nGespeichert in {EXPORT_DIR}:")
    print("  scan_final.stl / .ply  (getroffene Dreiecke der Original-STL, nur Ansicht)")
if tsdf._frames:
    rec = tsdf.reconstruct()                 # macht vorher den letzten Pose-Ausgleich
    if tsdf.opt_log:
        print(f"  Punktfehler nach Pose-Ausgleich {tsdf.current_point_error_mm():.2f} mm "
              f"(beim Einfügen {tsdf.mean_point_error_mm():.2f} mm, nur Simulation)")
    rec.scale(1000.0, center=[0, 0, 0])      # Meter -> mm, gleiches Koordinatensystem wie die Kiefer-STLs
    rec.compute_triangle_normals()
    o3d.io.write_triangle_mesh(os.path.join(EXPORT_DIR, "rekonstruktion.stl"), rec)
    print("  rekonstruktion.stl     (Endmodell aus den registrierten Scans, mm)")

print(f"\nFertig! {len(planner.scan_positions)} Scans. Fenster schließen zum Beenden.")
while vis.poll_events():
    vis.update_renderer()
    time.sleep(0.05)
vis.destroy_window()
robot.disconnect()
