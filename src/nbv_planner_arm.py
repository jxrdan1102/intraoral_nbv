import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "tools"))

import numpy as np
import open3d as o3d
import time
from nbv_planner import NBVPlanner
from robot_arm import UR5eArm


class NBVPlannerArm(NBVPlanner):
    """
    NBV-Planner mit UR5e Roboterarm + CEREC Omnicam.

    Ergänzt NBVPlanner um:
    - Kinematik-basierter Erreichbarkeitscheck (IK)
    - Scanner-Kollisionserkennung
    - Echte Arm-Trajektorienlänge als Metrik
    """

    def __init__(self, scene, scanner, tsdf_map,
                 base_position=[-0.2, -0.5, 0]):
        super().__init__(scene, scanner, tsdf_map)

        print("Initialisiere UR5e Arm...")
        self.arm = UR5eArm(
            base_position=base_position,
            gui=False
        )
        self.arm_trajectory_length = 0.0
        self._prev_arm_pos         = None
        print(f"Arm-Basis: {base_position}")

    # ── FESTE STARTROUTE MIT ARM ───────────────────────────────────────────────

    def run_fixed_route(self):
        """Feste Startroute mit Kinematik-Check und Arm-Bewegung."""
        print("\n=== Feste Startroute (UR5e Arm) ===\n")
        route = self.get_fixed_route()

        for cam_pos, target_pos, name in route:
            t_start = time.time()
            print(f"Scan: {name}")

            # Kinematik-Check
            if not self.arm.is_reachable(cam_pos, target_pos):
                print(f"  ✗ nicht erreichbar, überspringe\n")
                continue

            # Arm bewegen und Trajektorie messen
            self.arm.move_to(cam_pos, target_pos)
            arm_pos, _ = self.arm.get_ee_pose()
            if self._prev_arm_pos is not None:
                self.arm_trajectory_length += np.linalg.norm(
                    arm_pos - self._prev_arm_pos
                )
            self._prev_arm_pos = arm_pos.copy()

            pts, depth, extrinsic, tids = self.scanner.scan(cam_pos, target_pos)
            print(f"  Punkte: {len(pts)}")
            self.tsdf_map.integrate(pts, depth, extrinsic, tids)
            self.scan_positions.append(cam_pos)

            t_elapsed = time.time() - t_start
            self.timing.append(t_elapsed)

            cov = self.tsdf_map.get_coverage(self.reachable_triangles)
            print(f"  Coverage: {cov:.1f}%, "
                  f"Trajektorie: {self.arm_trajectory_length*1000:.0f}mm, "
                  f"Zeit: {t_elapsed:.1f}s\n")

        print(f"Startroute fertig — "
              f"Coverage: "
              f"{self.tsdf_map.get_coverage(self.reachable_triangles):.1f}%, "
              f"Trajektorie: {self.arm_trajectory_length*1000:.0f}mm\n")

    # ── SCORE-FUNKTION ────────────────────────────────────────────────────────

    def score_candidate(self, cam_pos, target_pos):
        """
        Verbesserte Bewertung: neue Dreiecke statt neue Voxel.
        Normiert auf die noch nicht gesehenen erreichbaren Dreiecke,
        damit der Score am Ende der Scan-Session stabil bleibt.
        """
        pts, _, _, tids = self.scanner.scan(cam_pos, target_pos)
        if len(pts) == 0:
            return 0, pts, tids

        new_tids = set(tids[tids >= 0].tolist()) - self.tsdf_map.hit_triangles
        remaining = self.reachable_triangles - self.tsdf_map.hit_triangles
        if len(remaining) == 0:
            return 0, pts, tids

        score = len(new_tids & remaining) / len(remaining)
        return score, pts, tids

    # ── KANDIDATENGENERIERUNG MIT VARIABLEM ABSTAND ───────────────────────────

    def generate_candidates(self, n=400):
        """
        Kandidaten mit zufälligem Scan-Abstand aus [10mm, 25mm].
        Kontinuierliches Sampling vermeidet blinde Flecken zwischen
        festen Abstandslevels und nutzt den vollen Omnicam-Arbeitsbereich.
        """
        rng = np.random.default_rng(seed=None)  # nicht-deterministisch

        ref_pcd = self.scene.mesh.sample_points_uniformly(
            number_of_points=n
        )
        points  = np.asarray(ref_pcd.points)
        normals = np.asarray(ref_pcd.normals)

        # Zufälliger Abstand pro Kandidat: gleichverteilt in [10mm, 25mm]
        dists = rng.uniform(0.010, 0.025, size=n)

        candidates = []
        for pt, normal, dist in zip(points, normals, dists):
            n_vec      = normal / (np.linalg.norm(normal) + 1e-8)
            cam_pos    = (pt + n_vec * dist).tolist()
            target_pos = pt.tolist()
            candidates.append((cam_pos, target_pos))

        return candidates

    # ── NBV KANDIDATEN MIT ARM ─────────────────────────────────────────────────

    def select_nbv(self, candidates):
        """
        Besten Kandidaten auswählen.
        Filtert zuerst nach kinematischer Erreichbarkeit.
        """
        best_score  = -1
        best_pos    = None
        best_target = None
        best_pts    = None

        reachable_count = 0
        total_count     = 0

        print(f"Bewerte {len(candidates)} Kandidaten "
              f"(mit Kinematik-Check)...")

        for i, (cam_pos, target_pos) in enumerate(candidates):
            total_count += 1

            # Bereits besuchte Positionen überspringen
            too_close = any(
                np.linalg.norm(np.array(cam_pos) - np.array(v)) < 0.005
                for v in self.scan_positions
            )
            if too_close:
                continue

            # Kinematik-Check
            if not self.arm.is_reachable(cam_pos, target_pos):
                continue

            reachable_count += 1

            score, pts, _ = self.score_candidate(cam_pos, target_pos)

            if score > best_score:
                best_score  = score
                best_pos    = cam_pos
                best_target = target_pos
                best_pts    = pts

            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{len(candidates)}, "
                      f"erreichbar: {reachable_count}, "
                      f"bester Score: {best_score:.4f}")

        print(f"  Erreichbar: {reachable_count}/{total_count}")
        return best_pos, best_target, best_score, best_pts

    # ── NBV LOOP MIT ARM ──────────────────────────────────────────────────────

    def run_nbv(self, max_scans=40, min_gain=0.001, target_coverage=90.0):
        """NBV-Loop mit Arm-Bewegung und Trajektorienmessung."""
        print(f"\n=== NBV Loop mit UR5e Arm "
              f"(max {max_scans} Scans, Ziel: {target_coverage}%) ===\n")
        coverage_history = []

        for scan_nr in range(max_scans):
            print(f"--- NBV Iteration {scan_nr + 1} ---")
            t_start = time.time()

            candidates = self.generate_candidates()
            best_pos, best_target, score, _ = self.select_nbv(candidates)

            if best_pos is None:
                print("Kein erreichbarer Kandidat gefunden, stoppe.")
                break
            if score < min_gain:
                print(f"Score zu niedrig ({score:.6f} < {min_gain}), stoppe.")
                break

            # Arm bewegen
            self.arm.move_to(best_pos, best_target)
            arm_pos, _ = self.arm.get_ee_pose()
            if self._prev_arm_pos is not None:
                self.arm_trajectory_length += np.linalg.norm(
                    arm_pos - self._prev_arm_pos
                )
            self._prev_arm_pos = arm_pos.copy()

            # Scan aufnehmen
            pts, depth, extrinsic, tids = self.scanner.scan(best_pos, best_target)
            self.tsdf_map.integrate(pts, depth, extrinsic, tids)
            self.scan_positions.append(best_pos)

            t_elapsed = time.time() - t_start
            self.timing.append(t_elapsed)

            cov = self.tsdf_map.get_coverage(self.reachable_triangles)
            coverage_history.append(cov)
            print(f"Coverage: {cov:.1f}%, "
                  f"Arm-Trajektorie: {self.arm_trajectory_length*1000:.0f}mm, "
                  f"Zeit: {t_elapsed:.1f}s\n")

            if cov >= target_coverage:
                print(f"Ziel {target_coverage}% erreicht!")
                break

        return coverage_history

    def disconnect(self):
        try:
            self.arm.disconnect()
        except Exception:
            pass
        try:
            self.scene.disconnect()
        except Exception:
            pass


if __name__ == "__main__":
    from scene import Scene
    from scanner import VirtualScanner
    from tsdf_map import TSDFMap
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    o3d.utility.random.seed(42)

    scene   = Scene("models/_UpperJaw.stl")
    scanner = VirtualScanner(scene)
    scanner.voxel_size = 0.001
    tsdf    = TSDFMap(scanner, voxel_size=0.001)

    planner = NBVPlannerArm(
        scene, scanner, tsdf,
        base_position=[-0.2, -0.5, 0]
    )

    coverage_history = planner.run(
        fixed_scans=5,
        nbv_scans=40,
        min_gain=0.001,
        target_coverage=90.0
    )

    print(f"\n=== Ergebnis ===")
    print(f"Scans:           {len(planner.scan_positions)}")
    print(f"Coverage:        {coverage_history[-1]:.1f}%")
    print(f"Arm-Trajektorie: {planner.arm_trajectory_length*1000:.0f}mm")
    avg_t = np.mean(planner.timing) if planner.timing else 0
    print(f"Ø Zeit/Scan:     {avg_t:.2f}s")

    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(coverage_history)+1),
             coverage_history, 'b-o', linewidth=2)
    plt.axvline(x=5.5, color='r', linestyle='--', label='Ende Startroute')
    plt.axhline(y=90, color='gray', linestyle=':', label='Ziel: 90%')
    plt.xlabel("Anzahl Scans")
    plt.ylabel("Surface Coverage (%)")
    plt.title("NBV mit UR5e Arm (Baseline)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("results/coverage_arm.png", dpi=150)
    print("Plot gespeichert: results/coverage_arm.png")

    planner.disconnect()