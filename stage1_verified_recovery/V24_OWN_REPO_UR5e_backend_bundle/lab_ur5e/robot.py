# filepath: core/robot.py
import time
import pybullet as p
import numpy as np
from lab_ur5e.kinematics import compute_dls_step

class UR5eCobot:
    def __init__(self, urdf_path: str, base_pos: list, base_orn: list):
        self.id = p.loadURDF(urdf_path, base_pos, base_orn, useFixedBase=True)
        self.arm_joints = self._find_arm_joints()
        self.movable_joints = self._find_movable_joints()
        self.tcp_link = self._find_link("wrist_3")
        self.tcp_offset = [0.0, 0.24, 0.0]

    def _find_arm_joints(self):
        arm_ids = []
        for j in range(p.getNumJoints(self.id)):
            name = p.getJointInfo(self.id, j)[1].decode("utf-8")
            if any(k in name for k in ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]):
                arm_ids.append(j)
        return arm_ids[:6]

    def _find_movable_joints(self):
        return [
            j for j in range(p.getNumJoints(self.id))
            if p.getJointInfo(self.id, j)[2] in [p.JOINT_REVOLUTE, p.JOINT_PRISMATIC]
        ]

    def _find_link(self, substr: str):
        for j in range(p.getNumJoints(self.id)):
            info = p.getJointInfo(self.id, j)
            if substr in info[1].decode("utf-8") or substr in info[12].decode("utf-8"):
                return j
        return p.getNumJoints(self.id) - 1

    def move_tcp_dls(self, target_pos, target_quat, dt=1/240.0, tol_pos=0.006, tol_ori=0.04, max_steps=20):
        """
        Fast continuous trajectory tracker for dense Cartesian path slices.
        max_steps=20 ensures intermediate slices never stall the sim loop.
        """
        prev_err = float('inf')
        for _ in range(max_steps):
            q_next, pos_err, ori_err = compute_dls_step(
                self.id, self.movable_joints, self.arm_joints,
                self.tcp_link, self.tcp_offset, target_pos, target_quat,
                kp_pos=2.0, kp_ori=1.0, lam=0.30, max_dq=0.03
            )
            for jid, q in zip(self.arm_joints, q_next):
                p.setJointMotorControl2(
                    self.id, jid, p.POSITION_CONTROL,
                    targetPosition=float(q), force=250.0, maxVelocity=1.0
                )
            p.stepSimulation()
            time.sleep(dt)

            # Reached slice tolerance
            if pos_err < tol_pos and ori_err < tol_ori:
                return True, pos_err, ori_err

            # Stagnation break: if improvement is less than 0.05 mm, advance to next slice
            if abs(prev_err - pos_err) < 0.00005:
                return False, pos_err, ori_err
            prev_err = pos_err

        return False, pos_err, ori_err