import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "tools"))

import numpy as np
import oral_cavity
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
        """70% aus ungesehenen Dreiecken, 30% zufällig — IK-Check erst in select_nbv."""
        rng = np.random.default_rng(seed=None)
        all_triangles = np.asarray(self.scene.mesh.triangles)
        all_vertices  = np.asarray(self.scene.mesh.vertices)
        all_normals   = np.asarray(self.scene.mesh.triangle_normals)

        seen = self.tsdf_map.hit_triangles
        all_ids = np.arange(len(all_triangles))
        unseen_ids = np.setdiff1d(all_ids, list(seen)) if seen else all_ids

        n_unseen = int(n * 0.7) if len(unseen_ids) > 0 else 0
        n_random = n - n_unseen

        def sample_from_ids(ids, count):
            chosen = rng.choice(ids, size=min(count, len(ids)), replace=True)
            tris = all_triangles[chosen]
            # Zufälliger Punkt im Dreieck (barycentric)
            r1 = rng.random(len(chosen)); r2 = rng.random(len(chosen))
            mask = r1 + r2 > 1; r1[mask] = 1 - r1[mask]; r2[mask] = 1 - r2[mask]
            v0 = all_vertices[tris[:, 0]]
            v1 = all_vertices[tris[:, 1]]
            v2 = all_vertices[tris[:, 2]]
            pts = v0 + r1[:, None] * (v1 - v0) + r2[:, None] * (v2 - v0)
            norms = all_normals[chosen]
            return pts, norms

        points_list, normals_list = [], []
        if n_unseen > 0:
            p, nm = sample_from_ids(unseen_ids, n_unseen)
            points_list.append(p); normals_list.append(nm)
        if n_random > 0:
            p, nm = sample_from_ids(all_ids, n_random)
            points_list.append(p); normals_list.append(nm)

        points  = np.vstack(points_list)
        normals = np.vstack(normals_list)
        dists   = rng.uniform(0.010, 0.025, size=len(points))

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

            ok, cam_pos, _ = oral_cavity.find_reachable_view(cam_pos, target_pos)   # ggf. gekippt (MAX_TILT_DEG)
            if not ok:
                continue  # Scanner kollidiert mit Mundraum/Zähnen
            if not self.arm.is_reachable(cam_pos, target_pos):
                continue
            if oral_cavity.arm_pose_collides(self.arm):
                continue  # Scanner/Arm in der IK-Pose kollidiert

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

            if not oral_cavity.is_reachable(cam_pos, target_pos)[0]:
                continue  # Scanner kollidiert mit Mundraum/Zähnen
            if not self.arm.is_reachable(cam_pos, target_pos):
                print(f"  ✗ nicht erreichbar, überspringe\n")
                continue
            if oral_cavity.arm_pose_collides(self.arm):
                print(f"  ✗ Scanner/Arm kollidiert, überspringe\n")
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