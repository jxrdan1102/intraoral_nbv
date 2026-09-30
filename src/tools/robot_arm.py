import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pybullet as p
import pybullet_data
import time


class UR5eArm:
    SCANNER_LENGTH = 0.108
    SCANNER_WIDTH  = 0.016
    SCANNER_MASS   = 0.313

    def __init__(self, base_position=[0, -0.5, 0], gui=False):
        if gui:
            self.client = p.connect(p.GUI)
        else:
            self.client = p.connect(p.DIRECT)

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.loadURDF("plane.urdf")

        urdf_path = os.path.join(
            os.path.dirname(__file__), "../../models/ur5e/ur5e.urdf"
        )
        self.robot_id = p.loadURDF(
            urdf_path,
            basePosition=base_position,
            baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
            useFixedBase=True,
            flags=p.URDF_USE_SELF_COLLISION
        )

        # Farben explizit setzen
        num_links = p.getNumJoints(self.robot_id)
        colors = [
            [0.3, 0.3, 0.3, 1],  # base
            [0.2, 0.4, 0.8, 1],  # shoulder
            [0.3, 0.3, 0.3, 1],  # upper arm
            [0.3, 0.3, 0.3, 1],  # forearm
            [0.2, 0.4, 0.8, 1],  # wrist1
            [0.3, 0.3, 0.3, 1],  # wrist2
            [0.2, 0.4, 0.8, 1],  # wrist3
        ]
        p.changeVisualShape(self.robot_id, -1, rgbaColor=colors[0])
        for i in range(min(num_links, len(colors)-1)):
            p.changeVisualShape(self.robot_id, i, rgbaColor=colors[i+1])

        # Gelenk-Informationen
        self.num_joints    = p.getNumJoints(self.robot_id)
        self.joint_indices = []
        self.joint_names   = []
        self.joint_limits  = []

        for i in range(self.num_joints):
            info = p.getJointInfo(self.robot_id, i)
            if info[2] == p.JOINT_REVOLUTE:
                self.joint_indices.append(i)
                self.joint_names.append(info[1].decode('utf-8'))
                self.joint_limits.append((info[8], info[9]))

        self.ee_link = self.num_joints - 1
        self.scanner_id = self._attach_scanner()

        self.home_position = [0, -np.pi/2, np.pi/2, -np.pi/2, -np.pi/2, 0]
        self.reset_to_home()

        if gui:
            p.resetDebugVisualizerCamera(
                cameraDistance=1.2,
                cameraYaw=45,
                cameraPitch=-30,
                cameraTargetPosition=base_position
            )

        print(f"UR5e + Omnicam initialisiert")
        print(f"  Basis: {base_position}")
        print(f"  {len(self.joint_indices)} Gelenke")

    def _attach_scanner(self):
        col_shape = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[self.SCANNER_WIDTH/2, self.SCANNER_WIDTH/2, self.SCANNER_LENGTH/2]
        )
        vis_shape = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[self.SCANNER_WIDTH/2, self.SCANNER_WIDTH/2, self.SCANNER_LENGTH/2],
            rgbaColor=[0.2, 0.2, 0.8, 0.9]
        )
        scanner_id = p.createMultiBody(
            baseMass=self.SCANNER_MASS,
            baseCollisionShapeIndex=col_shape,
            baseVisualShapeIndex=vis_shape,
            basePosition=[0, 0, 0]
        )
        p.createConstraint(
            parentBodyUniqueId=self.robot_id,
            parentLinkIndex=self.ee_link,
            childBodyUniqueId=scanner_id,
            childLinkIndex=-1,
            jointType=p.JOINT_FIXED,
            jointAxis=[0, 0, 0],
            parentFramePosition=[0, 0, self.SCANNER_LENGTH/2],
            childFramePosition=[0, 0, 0]
        )
        return scanner_id

    def reset_to_home(self):
        for i, idx in enumerate(self.joint_indices):
            p.resetJointState(self.robot_id, idx, self.home_position[i])
        p.stepSimulation()
        self._update_scanner_pose()

    def _update_scanner_pose(self):
        for _ in range(10):
            p.stepSimulation()

    def get_ee_pose(self):
        state = p.getLinkState(self.robot_id, self.ee_link)
        return np.array(state[0]), np.array(state[1])

    def get_scanner_tip_pose(self):
        ee_pos, ee_orn = self.get_ee_pose()
        rot = np.array(p.getMatrixFromQuaternion(ee_orn)).reshape(3, 3)
        tip_pos = ee_pos + rot @ np.array([0, 0, self.SCANNER_LENGTH])
        return tip_pos, ee_orn

    def _compute_orientation(self, cam_pos, target_pos):
        forward = np.array(target_pos) - np.array(cam_pos)
        forward = forward / (np.linalg.norm(forward) + 1e-8)
        pitch = -np.arcsin(forward[2])
        yaw   = np.arctan2(forward[0], forward[1])
        return p.getQuaternionFromEuler([np.pi + pitch, 0, yaw])

    def solve_ik(self, cam_pos, target_pos=None):
        if target_pos is None:
            orn = p.getQuaternionFromEuler([np.pi, 0, 0])
        else:
            orn = self._compute_orientation(cam_pos, target_pos)
        rot    = np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3)
        look   = rot @ np.array([0, 0, 1])
        ee_pos = np.array(cam_pos) - look * self.SCANNER_LENGTH
        joint_poses = p.calculateInverseKinematics(
            self.robot_id, self.ee_link,
            ee_pos.tolist(), orn,
            maxNumIterations=200, residualThreshold=1e-5
        )
        if joint_poses is None:
            return None
        return list(joint_poses[:6])

    def is_reachable(self, cam_pos, target_pos=None, tolerance=0.015):
        joint_poses = self.solve_ik(cam_pos, target_pos)
        if joint_poses is None:
            return False
        for i, idx in enumerate(self.joint_indices):
            p.resetJointState(self.robot_id, idx, joint_poses[i])
        tip_pos, _ = self.get_scanner_tip_pose()
        dist = np.linalg.norm(np.array(cam_pos) - tip_pos)
        return dist < tolerance

    def move_to(self, cam_pos, target_pos=None):
        joint_poses = self.solve_ik(cam_pos, target_pos)
        if joint_poses is None:
            return False
        for i, idx in enumerate(self.joint_indices):
            p.resetJointState(self.robot_id, idx, joint_poses[i])
        self._update_scanner_pose()
        return True

    def get_trajectory_length(self, positions):
        total, prev_tip = 0.0, None
        for pos in positions:
            if not self.move_to(pos):
                continue
            tip, _ = self.get_scanner_tip_pose()
            if prev_tip is not None:
                total += np.linalg.norm(tip - prev_tip)
            prev_tip = tip.copy()
        self.reset_to_home()
        return total

    def check_scanner_collision(self, zahnbogen_id):
        return len(p.getContactPoints(self.scanner_id, zahnbogen_id)) > 0

    def disconnect(self):
        p.disconnect(self.client)


if __name__ == "__main__":
    arm = UR5eArm(base_position=[0, -0.4, 0], gui=True)

    print("\nSzene läuft — Fenster schließen zum Beenden")
    try:
        while p.isConnected():
            p.stepSimulation()
            time.sleep(1./240.)
    except:
        pass
    try:
        arm.disconnect()
    except:
        pass