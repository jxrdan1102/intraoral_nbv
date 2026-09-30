import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "tools"))

import numpy as np
from robot_arm import UR5eArm


class ArmMixin:
    """
    Mixin für kinematik-bewusste NBV-Planung mit UR5e + Omnicam.
    Kombiniere mit beliebiger NBVPlanner-Subklasse:
        class MyMethodArm(ArmMixin, MyMethod): pass
    ArmMixin muss links stehen (MRO).
    """

    def __init__(self, *args, base_position=[-0.2, -0.5, 0], **kwargs):
        super().__init__(*args, **kwargs)
        print("Initialisiere UR5e Arm...")
        self.arm = UR5eArm(base_position=base_position, gui=False)
        self.arm_trajectory_length = 0.0
        self._prev_arm_pos = None
        print(f"Arm-Basis: {base_position}")

    def generate_candidates(self, n=400):
        """Zufälliger Abstand [10–25mm], IK-Check erst in select_nbv."""
        rng = np.random.default_rng(seed=None)
        ref_pcd = self.scene.mesh.sample_points_uniformly(number_of_points=n)
        points  = np.asarray(ref_pcd.points)
        normals = np.asarray(ref_pcd.normals)
        dists   = rng.uniform(0.010, 0.025, size=n)

        candidates = []
        for pt, normal, dist in zip(points, normals, dists):
            n_vec      = normal / (np.linalg.norm(normal) + 1e-8)
            cam_pos    = (pt + n_vec * dist).tolist()
            target_pos = pt.tolist()
            candidates.append((cam_pos, target_pos))
        return candidates

    def select_nbv(self, candidates):
        """Wie Basisklasse, aber mit IK-Check vor dem Scoring."""
        best_score  = -1
        best_pos    = None
        best_target = None
        best_pts    = None
        reachable_count = 0

        print(f"Bewerte {len(candidates)} Kandidaten (mit Kinematik-Check)...")

        for i, (cam_pos, target_pos) in enumerate(candidates):
            too_close = any(
                np.linalg.norm(np.array(cam_pos) - np.array(v)) < 0.005
                for v in self.scan_positions
            )
            if too_close:
                continue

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

        print(f"  Erreichbar: {reachable_count}/{len(candidates)}")
        return best_pos, best_target, best_score, best_pts

    def _move_arm_and_track(self, cam_pos, target_pos):
        """Arm bewegen + Trajektorie akkumulieren."""
        self.arm.move_to(cam_pos, target_pos)
        arm_pos, _ = self.arm.get_ee_pose()
        if self._prev_arm_pos is not None:
            self.arm_trajectory_length += np.linalg.norm(
                arm_pos - self._prev_arm_pos
            )
        self._prev_arm_pos = arm_pos.copy()

    def run_fixed_route(self):
        """Startroute mit IK-Check und Arm-Bewegung."""
        print("\n=== Feste Startroute (UR5e Arm) ===\n")
        import time
        route = self.get_fixed_route()

        for cam_pos, target_pos, name in route:
            t_start = time.time()
            print(f"Scan: {name}")

            if not self.arm.is_reachable(cam_pos, target_pos):
                print(f"  ✗ nicht erreichbar, überspringe\n")
                continue

            self._move_arm_and_track(cam_pos, target_pos)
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

    def run_nbv(self, max_scans=40, min_gain=0.001, target_coverage=90.0):
        """NBV-Loop mit Arm-Bewegung."""
        print(f"\n=== NBV Loop mit UR5e Arm "
              f"(max {max_scans} Scans, Ziel: {target_coverage}%) ===\n")
        import time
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

            self._move_arm_and_track(best_pos, best_target)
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