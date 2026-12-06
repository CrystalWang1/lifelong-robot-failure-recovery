r"""
experiments/research_v24_ur5e_workcell_transfer_OWN_REPO.py

Runs from:
    C:\robot_research\pybullet_failure_recover_mir250_ur5

This keeps the existing V6-V23 research repository and replaces only the
robot/workcell execution backend with the vendored Kristen UR5e + Robotiq
PyBullet implementation under:

    lab_ur5e/

Scientific test
---------------
Frozen V22 Adaptive XGB is evaluated in the UR5e + Robotiq workcell on
POST_PLAN_TARGET_DISPLACEMENT without retraining.

Expected learned recovery:
    REPLAN_ARM_TO_OBSERVED_OBJECT

The actual recovery motion is executed through Kristen's Cartesian planner and
closed-loop damped-least-squares controller.

Run:
    py experiments\research_v24_ur5e_workcell_transfer_OWN_REPO.py --trials 10 --seed 32027
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pybullet as p
import pybullet_data
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lab_ur5e.robot import UR5eCobot
from lab_ur5e.planner import CartesianPathPlanner


MODEL_PATH = ROOT / "models" / "open_world_v22_multiskill_adaptive_xgb.joblib"
ASSET_ROOT = ROOT / "lab_ur5e" / "assets"
URDF_PATH = ASSET_ROOT / "robots" / "urdf" / "ur5e_with_gripper.urdf"

RESULTS = ROOT / "results"
TRIALS_OUT = RESULTS / "research_v24_ur5e_transfer_trials.csv"
ATTEMPTS_OUT = RESULTS / "research_v24_ur5e_transfer_attempts.csv"
SUMMARY_OUT = RESULTS / "research_v24_ur5e_transfer_summary.csv"

ALLOWED_ACTIONS = [
    "REPLAN_BASE_PATH",
    "SEARCH_AND_REOBSERVE",
    "CORRECT_BASE_POSE",
    "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "RETRY_ARM_IK",
    "RETRY_MOTION",
]

SKILL_GUIDE = {
    "REPLAN_BASE_PATH": "Use when a mobile-base route is blocked.",
    "SEARCH_AND_REOBSERVE": "Use when perception is missing, uncertain, occluded, or contradictory.",
    "CORRECT_BASE_POSE": "Use when mobile-base localization or pose error is elevated.",
    "REPLAN_ARM_TO_OBSERVED_OBJECT": "Use when the object is confidently observed at a position different from the stale planned arm target.",
    "RETRY_ARM_IK": "Use when IK failed while the target observation remains valid.",
    "RETRY_MOTION": "Use when sensing and target position remain stable but a physical command produced no progress.",
}

HISTORY_DEFAULTS = {
    "no_progress_count": 0.0,
    "same_action_count": 0.0,
    "last_action_changed_state": 1.0,
    "state_change_magnitude": 0.10,
    "repeated_no_progress_flag": 0.0,
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--seed", type=int, default=32027)
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--progress-patience", type=int, default=3)
    ap.add_argument("--progress-epsilon", type=float, default=0.001)
    ap.add_argument("--hover-height", type=float, default=0.10)
    ap.add_argument("--verify-tolerance", type=float, default=0.015)
    ap.add_argument("--path-step", type=float, default=0.008)
    ap.add_argument("--model", type=str, default="qwen3:1.7b")
    ap.add_argument("--ollama-url", type=str, default="http://localhost:11434/api/chat")
    ap.add_argument("--ollama-timeout", type=int, default=180)
    ap.add_argument("--num-ctx", type=int, default=1024)
    ap.add_argument("--num-predict", type=int, default=180)
    ap.add_argument("--disable-llm-fallback", action="store_true")
    return ap.parse_args()


def load_v22():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing V22 model: {MODEL_PATH}")
    bundle = joblib.load(MODEL_PATH)
    inv = {int(v): str(k) for k, v in bundle["action_mapping"].items()}
    return bundle["model"], list(bundle["features"]), inv


def connect_world(gui):
    p.connect(p.GUI if gui else p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.resetSimulation()
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(1 / 240)
    p.loadURDF("plane.urdf")

    table_id = p.loadURDF(
        "table/table.urdf",
        [0.6, 0.0, 0.0],
        useFixedBase=True,
    )
    _, aabb_max = p.getAABB(table_id)
    return table_id, float(aabb_max[2])


def spawn_cell(table_top_z):
    size = (0.03, 0.07, 0.015)
    col = p.createCollisionShape(
        p.GEOM_BOX,
        halfExtents=[s / 2 for s in size],
    )
    vis = p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=[s / 2 for s in size],
        rgbaColor=[0.1, 0.8, 0.2, 1.0],
    )

    # Kristen baseline Cell 1: table base [0.6,0,0] + [0.40,0.20]
    pos = np.array([
        1.0,
        0.20,
        table_top_z + size[2] / 2,
    ], dtype=float)

    body = p.createMultiBody(
        baseMass=0.05,
        baseCollisionShapeIndex=col,
        baseVisualShapeIndex=vis,
        basePosition=pos.tolist(),
        baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
    )
    return body, pos


def spawn_robot(table_top_z):
    if not URDF_PATH.exists():
        raise FileNotFoundError(f"Missing vendored URDF: {URDF_PATH}")

    # Preserve the URDF's relative ../meshes/... structure.
    p.setAdditionalSearchPath(str(URDF_PATH.parent))
    p.setAdditionalSearchPath(str(ASSET_ROOT / "robots"))
    p.setAdditionalSearchPath(str(ASSET_ROOT))

    robot = UR5eCobot(
        str(URDF_PATH),
        [0.40, 0.0, table_top_z],
        p.getQuaternionFromEuler([0, 0, 0]),
    )

    pose_home = [
        -0.1323,
        -1.3228,
        1.6865,
        4.3652,
        -1.5212,
        0.0661,
    ]
    for jid, q in zip(robot.arm_joints, pose_home):
        p.resetJointState(robot.id, jid, q, 0.0)

    for _ in range(60):
        p.stepSimulation()

    return robot


def get_tcp(robot):
    ls = p.getLinkState(
        robot.id,
        robot.tcp_link,
        computeForwardKinematics=True,
    )
    R = np.array(
        p.getMatrixFromQuaternion(ls[5])
    ).reshape(3, 3)
    tcp = np.array(ls[4]) + R @ np.array(robot.tcp_offset)
    return tcp, ls[5]


def get_body_pos(body_id):
    pos, _ = p.getBasePositionAndOrientation(body_id)
    return np.asarray(pos, dtype=float)


def displace_cell(cell_id, rng):
    old_pos, old_orn = p.getBasePositionAndOrientation(cell_id)
    old_pos = np.asarray(old_pos, dtype=float)

    dx = float(rng.uniform(-0.08, 0.08))
    if abs(dx) < 0.045:
        dx = 0.055 if dx >= 0 else -0.055

    dy = float(rng.uniform(-0.08, 0.08))
    if abs(dy) < 0.045:
        dy = 0.055 if dy >= 0 else -0.055

    new_pos = old_pos.copy()
    new_pos[0] += dx
    new_pos[1] += dy

    p.resetBasePositionAndOrientation(
        cell_id,
        new_pos.tolist(),
        old_orn,
    )
    for _ in range(12):
        p.stepSimulation()

    return old_pos, get_body_pos(cell_id)


def execute_cartesian(robot, planner, target_pos, target_quat):
    start_tcp, _ = get_tcp(robot)
    dense = planner.generate_dense_path(
        [tuple(start_tcp), tuple(np.asarray(target_pos, dtype=float))]
    )

    reached = False
    pe = np.nan
    oe = np.nan

    for pt in dense:
        reached, pe, oe = robot.move_tcp_dls(
            pt,
            target_quat,
            dt=0.0,
            tol_pos=0.004,
            tol_ori=0.04,
            max_steps=160,
        )

    final_tcp, _ = get_tcp(robot)
    return {
        "dense_slices": len(dense),
        "controller_reached_last": int(bool(reached)),
        "controller_pos_err": float(pe),
        "controller_ori_err": float(oe),
        "final_tcp": final_tcp,
    }


def feature_state(features, shift_m, no_progress_count):
    s = {
        "front_min_clearance_m": 2.5,
        "front_blockage_fraction": 0.0,
        "lidar_best_heading_deg": 0.0,
        "lidar_heading_span_deg": 180.0,
        "lidar_best_margin_m": 1.85,
        "lidar_confidence": 1.0,
        "lidar_est_traversable": 1.0,
        "visibility_fraction": 1.0,
        "valid_depth_fraction": 1.0,
        "perception_confidence": 0.98,
        "object_detected": 1.0,
        "estimated_shift_m_filled": float(shift_m),
        "shift_measurement_available": 1.0,
        "movement_known": 1.0,
        "observed_base_error_m": 0.0,
        "ik_failed": 0.0,
        "no_progress_count": float(no_progress_count),
        "same_action_count": float(no_progress_count),
        "last_action_changed_state": 0.0,
        "state_change_magnitude": 0.0,
        "repeated_no_progress_flag": float(no_progress_count >= 2),
    }
    for f in features:
        s.setdefault(f, HISTORY_DEFAULTS.get(f, 0.0))
    return s


def predict(model, features, inv, state):
    X = pd.DataFrame(
        [[float(state.get(f, HISTORY_DEFAULTS.get(f, 0.0))) for f in features]],
        columns=features,
    )
    pred = int(model.predict(X)[0])
    confidence = np.nan
    if hasattr(model, "predict_proba"):
        confidence = float(np.max(model.predict_proba(X)[0]))
    return inv[pred], confidence


def guide_text():
    return "\n".join(f"- {a}: {SKILL_GUIDE[a]}" for a in ALLOWED_ACTIONS)


def call_llm(args, shift_m, no_progress_count, previous_action):
    prompt = f"""You are the exception-recovery reasoner for a UR5e robot.

The object remains clearly visible but has moved relative to the arm target
that was planned before execution. Repeated execution of the stale plan has
produced no task progress.

OBSERVABLE STATE:
{{
  "object_detected": 1,
  "perception_confidence": 0.98,
  "physical_target_shift_m": {shift_m:.5f},
  "no_progress_count": {no_progress_count},
  "previous_action": "{previous_action}",
  "ik_failed": 0
}}

RECOVERY SKILL GUIDE:
{guide_text()}

Choose exactly one allowed recovery action using only observable evidence.
Return ONLY:
{{"action":"ONE_ALLOWED_ACTION","reason":"one short sentence"}}
"""

    payload = {
        "model": args.model,
        "messages": [
            {
                "role": "system",
                "content": "Return only one complete JSON object. No markdown.",
            },
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "think": False,
        "format": "json",
        "keep_alive": "10m",
        "options": {
            "temperature": 0.0,
            "num_ctx": args.num_ctx,
            "num_predict": args.num_predict,
        },
    }

    t0 = time.perf_counter()
    try:
        r = requests.post(
            args.ollama_url,
            json=payload,
            timeout=args.ollama_timeout,
        )
        latency = time.perf_counter() - t0
        if not r.ok:
            return False, "", "", latency, f"HTTP {r.status_code}"
        raw = r.json()["message"]["content"]
        obj = json.loads(raw)
        action = str(obj.get("action", "")).strip().upper()
        reason = str(obj.get("reason", "")).strip()
        if action not in ALLOWED_ACTIONS:
            return False, action, reason, latency, "invalid action"
        return True, action, reason, latency, ""
    except Exception as exc:
        return False, "", "", time.perf_counter() - t0, str(exc)


def execute_recovery(action, robot, planner, quat, stale_hover, actual_hover):
    if action == "REPLAN_ARM_TO_OBSERVED_OBJECT":
        move = execute_cartesian(robot, planner, actual_hover, quat)
    elif action in ("RETRY_MOTION", "RETRY_ARM_IK"):
        move = execute_cartesian(robot, planner, stale_hover, quat)
    else:
        tcp, _ = get_tcp(robot)
        move = {
            "dense_slices": 0,
            "controller_reached_last": 0,
            "controller_pos_err": np.nan,
            "controller_ori_err": np.nan,
            "final_tcp": tcp,
        }

    move["task_error_m"] = float(
        np.linalg.norm(np.asarray(move["final_tcp"]) - actual_hover)
    )
    return move


def run_trial(trial, rng, args, model, features, inv):
    _, table_top_z = connect_world(args.gui)
    try:
        cell_id, initial_cell = spawn_cell(table_top_z)
        robot = spawn_robot(table_top_z)
        planner = CartesianPathPlanner(path_step=args.path_step)
        _, quat = get_tcp(robot)

        stale_hover = initial_cell + np.array([0.0, 0.0, args.hover_height])

        _, actual_cell = displace_cell(cell_id, rng)
        actual_hover = actual_cell + np.array([0.0, 0.0, args.hover_height])
        shift_m = float(np.linalg.norm(actual_cell[:2] - initial_cell[:2]))

        print(f"[Trial {trial:02d}] target shift={shift_m:.3f} m")

        attempts = []
        previous_error = None
        no_progress = 0
        stale_n = 0

        while no_progress < args.progress_patience:
            stale_n += 1
            move = execute_cartesian(robot, planner, stale_hover, quat)
            err = float(np.linalg.norm(move["final_tcp"] - actual_hover))

            if previous_error is None:
                improvement = np.nan
            else:
                improvement = previous_error - err
                if improvement <= args.progress_epsilon:
                    no_progress += 1
                else:
                    no_progress = 0

            attempts.append({
                "trial": trial,
                "phase": "STALE_PLAN",
                "attempt": stale_n,
                "action": "RETRY_STALE_PLAN",
                "target_shift_m": shift_m,
                "task_error_m": err,
                "improvement_m": improvement,
                "no_progress_count": no_progress,
            })

            print(
                f"  stale attempt {stale_n}: task_err={err:.4f} m | "
                f"no_progress={no_progress}"
            )

            previous_error = err
            if stale_n >= args.progress_patience + 3:
                break

        s = feature_state(features, shift_m, no_progress)
        action, confidence = predict(model, features, inv, s)

        print(f"  V22 action={action} | confidence={confidence:.3f}")

        transfer = execute_recovery(
            action, robot, planner, quat, stale_hover, actual_hover
        )
        v22_success = int(transfer["task_error_m"] <= args.verify_tolerance)

        attempts.append({
            "trial": trial,
            "phase": "V22_TRANSFER",
            "attempt": 1,
            "action": action,
            "target_shift_m": shift_m,
            "task_error_m": transfer["task_error_m"],
            "improvement_m": np.nan,
            "no_progress_count": no_progress,
        })

        llm_called = 0
        llm_action = ""
        llm_success = 0
        llm_latency = 0.0
        llm_reason = ""
        final_success = v22_success

        if not v22_success and not args.disable_llm_fallback:
            llm_called = 1
            ok, a, reason, latency, error = call_llm(
                args, shift_m, no_progress, action
            )
            llm_latency = latency
            llm_reason = reason if ok else error

            if ok:
                llm_action = a
                lr = execute_recovery(
                    a, robot, planner, quat, stale_hover, actual_hover
                )
                llm_success = int(lr["task_error_m"] <= args.verify_tolerance)
                final_success = llm_success

                attempts.append({
                    "trial": trial,
                    "phase": "LLM_FALLBACK",
                    "attempt": 1,
                    "action": a,
                    "target_shift_m": shift_m,
                    "task_error_m": lr["task_error_m"],
                    "improvement_m": np.nan,
                    "no_progress_count": no_progress,
                })

        final_tcp, _ = get_tcp(robot)
        final_error = float(np.linalg.norm(final_tcp - actual_hover))

        print(f"  final error={final_error:.4f} m | success={final_success}")

        row = {
            "trial": trial,
            "physical_target_shift_m": shift_m,
            "stale_attempts": stale_n,
            "no_progress_count_at_escalation": no_progress,
            "v22_action": action,
            "v22_confidence": confidence,
            "v22_success": v22_success,
            "llm_called": llm_called,
            "llm_action": llm_action,
            "llm_success": llm_success,
            "llm_latency_s": llm_latency,
            "llm_reason": llm_reason,
            "final_success": int(final_success),
            "final_task_error_m": final_error,
        }
        return row, attempts
    finally:
        p.disconnect()


def main():
    args = parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    model, features, inv = load_v22()
    rng = np.random.default_rng(args.seed)

    trial_rows = []
    attempt_rows = []

    for trial in range(1, args.trials + 1):
        row, rows = run_trial(
            trial, rng, args, model, features, inv
        )
        trial_rows.append(row)
        attempt_rows.extend(rows)

    trials = pd.DataFrame(trial_rows)
    attempts = pd.DataFrame(attempt_rows)

    trials.to_csv(TRIALS_OUT, index=False)
    attempts.to_csv(ATTEMPTS_OUT, index=False)

    summary = pd.DataFrame([{
        "n": len(trials),
        "mean_target_shift_m": trials["physical_target_shift_m"].mean(),
        "v22_replan_arm_rate": trials["v22_action"]
            .eq("REPLAN_ARM_TO_OBSERVED_OBJECT").mean(),
        "v22_transfer_success_rate": trials["v22_success"].mean(),
        "llm_fallback_rate": trials["llm_called"].mean(),
        "llm_success_rate_when_called": (
            trials.loc[trials["llm_called"].eq(1), "llm_success"].mean()
            if trials["llm_called"].sum() else np.nan
        ),
        "overall_verified_success_rate": trials["final_success"].mean(),
        "mean_final_task_error_m": trials["final_task_error_m"].mean(),
    }])

    summary.to_csv(SUMMARY_OUT, index=False)

    print()
    print("=" * 140)
    print("V24 OWN-REPO UR5e + ROBOTIQ TRANSFER SUMMARY")
    print("=" * 140)
    print(summary.to_string(index=False))

    print()
    print("V22 ACTION COUNTS")
    print("-" * 140)
    print(
        trials["v22_action"]
        .value_counts()
        .rename_axis("action")
        .reset_index(name="n")
        .to_string(index=False)
    )

    print()
    print("Saved:")
    print(f"  {TRIALS_OUT}")
    print(f"  {ATTEMPTS_OUT}")
    print(f"  {SUMMARY_OUT}")


if __name__ == "__main__":
    main()
