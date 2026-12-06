import numpy as np
import pybullet as p


def quat_conjugate(q):
    return (-q[0], -q[1], -q[2], q[3])


def quat_multiply(q1, q2):
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return (
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    )


def orientation_error(current_q, target_q):
    q_err = quat_multiply(target_q, quat_conjugate(current_q))
    w = max(-1.0, min(1.0, q_err[3]))
    angle = 2.0 * np.arccos(w)
    s = np.sqrt(max(1e-12, 1.0 - w * w))
    axis = np.array(q_err[:3], dtype=float) / s
    if angle > np.pi:
        angle -= 2.0 * np.pi
        axis = -axis
    return axis * angle


def compute_dls_step(robot_id, movable_joints, arm_joints, tcp_link, tcp_offset,
                     target_pos, target_quat, kp_pos=2.0, kp_ori=1.0, lam=0.25, max_dq=0.03):
    """6-DoF Damped Least Squares IK step with exact joint-column mapping."""
    q_m = [p.getJointState(robot_id, j)[0] for j in movable_joints]
    v_m = [0.0] * len(movable_joints)
    a_m = [0.0] * len(movable_joints)

    # Current TCP state
    ls = p.getLinkState(robot_id, tcp_link, computeForwardKinematics=True)
    R = np.array(p.getMatrixFromQuaternion(ls[5])).reshape(3, 3)
    tcp_pos = np.array(ls[4]) + R @ np.array(tcp_offset)
    cur_quat = ls[5]

    pos_err = np.array(target_pos) - tcp_pos
    ori_err = orientation_error(cur_quat, target_quat)
    e = np.hstack([kp_pos * pos_err, kp_ori * ori_err]).reshape(6, 1)

    J_lin, J_ang = p.calculateJacobian(robot_id, tcp_link, list(tcp_offset), q_m, v_m, a_m)
    J_full = np.vstack([np.array(J_lin), np.array(J_ang)])

    # Filter to arm joint columns only
    arm_cols = [movable_joints.index(j) for j in arm_joints]
    J = J_full[:, arm_cols]

    # DLS solve: Delta_q = J^T (J J^T + lambda^2 I)^-1 e
    A = J @ J.T + (lam ** 2) * np.eye(6)
    dq = (J.T @ np.linalg.solve(A, e)).flatten()
    dq = np.clip(dq, -max_dq, max_dq)

    q_arm = np.array([p.getJointState(robot_id, j)[0] for j in arm_joints])
    return q_arm + dq, float(np.linalg.norm(pos_err)), float(np.linalg.norm(ori_err))