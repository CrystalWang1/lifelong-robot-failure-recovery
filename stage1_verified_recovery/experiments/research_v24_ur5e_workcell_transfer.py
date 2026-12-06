r"""
experiments/research_v24_ur5e_workcell_transfer.py

V24 RESEARCH: Cross-environment migration of learned failure recovery into
Kristen Hallas's lab-validated UR5e + Robotiq PyBullet workcell.

Purpose
-------
V22/V23 learned and validated this recovery skill in the proxy research
environment:

    POST_PLAN_TARGET_DISPLACEMENT
        -> REPLAN_ARM_TO_OBSERVED_OBJECT

V24 asks whether that learned recovery decision transfers into the more mature
UR5e + Robotiq workcell, where recovery is executed through the lab's actual
CartesianPathPlanner + closed-loop DLS controller.

This script uses the starter package's:
    core/sim_env.py
    core/robot.py
    core/scene_builder.py
    planning/planner.py

It loads the V22 distilled Adaptive XGB from the existing research repository.

Experimental loop
-----------------
1. Build the lab tabletop scene and UR5e + Robotiq robot.
2. Spawn Cell 1 and record its initially planned hover target.
3. Physically move Cell 1 in PyBullet AFTER planning.
4. Execute the stale Cartesian plan.
5. Repeat the stale plan until task-level no-progress reaches patience=3.
6. Convert the observed workcell state into the V22 Adaptive feature schema.
7. Ask the frozen V22 Adaptive XGB for a recovery action.
8. Execute the selected recovery in the lab workcell.
9. Verify the TCP against the physically moved target.
10. If the lightweight recovery fails, optionally invoke Qwen3:1.7B using the
    compact recovery skill guide and execute that constrained action.
11. Save trial-level and attempt-level results.

This is a cross-environment TRANSFER test. It does not retrain V22.

Recommended first run
---------------------
python -m experiments.research_v24_ur5e_workcell_transfer --trials 10 --seed 32027

GUI demonstration
-----------------
python -m experiments.research_v24_ur5e_workcell_transfer --trials 1 --seed 32027 --gui

Expected model path
-------------------
C:\robot_research\pybullet_failure_recover_mir250_ur5\models\open_world_v22_multiskill_adaptive_xgb.joblib

Outputs
-------
results/research_v24_ur5e_transfer_trials.csv
results/research_v24_ur5e_transfer_attempts.csv
results/research_v24_ur5e_transfer_summary.csv
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pybullet as p
import requests


# ---------------------------------------------------------------------
# Starter repository imports
# ---------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.sim_env import WorkcellEnvironment
from core.robot import UR5eCobot
from core.scene_builder import SceneBuilder
from planning.planner import CartesianPathPlanner


DEFAULT_RESEARCH_ROOT = Path(
    r"C:\robot_research\pybullet_failure_recover_mir250_ur5"
)
DEFAULT_V22_MODEL = (
    DEFAULT_RESEARCH_ROOT
    / "models"
    / "open_world_v22_multiskill_adaptive_xgb.joblib"
)

RESULTS_DIR = PROJECT_ROOT / "results"
TRIALS_OUT = RESULTS_DIR / "research_v24_ur5e_transfer_trials.csv"
ATTEMPTS_OUT = RESULTS_DIR / "research_v24_ur5e_transfer_attempts.csv"
SUMMARY_OUT = RESULTS_DIR / "research_v24_ur5e_transfer_summary.csv"


ALLOWED_ACTIONS = [
    "REPLAN_BASE_PATH",
    "SEARCH_AND_REOBSERVE",
    "CORRECT_BASE_POSE",
    "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "RETRY_ARM_IK",
    "RETRY_MOTION",
]

SKILL_GUIDE = {
    "REPLAN_BASE_PATH":
        "Use when a mobile-base route is physically blocked.",
    "SEARCH_AND_REOBSERVE":
        "Use when perception is missing, low-confidence, occluded, or contradictory.",
    "CORRECT_BASE_POSE":
        "Use when mobile-base localization or pose error is elevated.",
    "REPLAN_ARM_TO_OBSERVED_OBJECT":
        "Use when the object is confidently observed at a position different from the stale planned arm target.",
    "RETRY_ARM_IK":
        "Use when inverse kinematics failed while the target observation remains valid.",
    "RETRY_MOTION":
        "Use when sensing and target position remain stable but a physical command produced no progress.",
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

    ap.add_argument(
        "--v22-model",
        type=str,
        default=str(DEFAULT_V22_MODEL),
    )

    ap.add_argument("--progress-patience", type=int, default=3)
    ap.add_argument("--progress-epsilon", type=float, default=0.001)
    ap.add_argument("--hover-height", type=float, default=0.10)
    ap.add_argument("--verify-tolerance", type=float, default=0.015)
    ap.add_argument("--path-step", type=float, default=0.008)

    ap.add_argument("--model", type=str, default="qwen3:1.7b")
    ap.add_argument(
        "--ollama-url",
        type=str,
        default="http://localhost:11434/api/chat",
    )
    ap.add_argument("--ollama-timeout", type=int, default=180)
    ap.add_argument("--num-ctx", type=int, default=1024)
    ap.add_argument("--num-predict", type=int, default=180)

    ap.add_argument(
        "--disable-llm-fallback",
        action="store_true",
        help="Measure frozen V22 transfer only; do not invoke the LLM if V22 fails.",
    )

    return ap.parse_args()


def resolve_urdf():
    candidates = [
        PROJECT_ROOT / "assets" / "robots" / "urdf" / "ur5e_with_gripper.urdf",
        PROJECT_ROOT / "assets" / "urdf" / "ur5e_with_gripper.urdf",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not find ur5e_with_gripper.urdf. Checked:\n"
        + "\n".join(f"  {p}" for p in candidates)
    )


def load_adaptive_bundle(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            "V22 model not found:\n"
            f"  {path}\n\n"
            "Pass --v22-model with the full path to "
            "open_world_v22_multiskill_adaptive_xgb.joblib."
        )

    bundle = joblib.load(path)

    required = {"model", "features", "action_mapping"}
    missing = required - set(bundle)
    if missing:
        raise RuntimeError(
            f"V22 model bundle is missing keys: {sorted(missing)}"
        )

    inv = {
        int(v): str(k)
        for k, v in bundle["action_mapping"].items()
    }

    return bundle["model"], list(bundle["features"]), inv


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


def setup_workcell(gui):
    env = WorkcellEnvironment(gui=gui)
    scene = SceneBuilder(table_base=(0.6, 0.0, 0.0))

    # Cell 1 location from Kristen's baseline.
    cell_id, cell_pos = scene.spawn_battery_cell(
        [0.40, 0.20],
        color=(0.1, 0.8, 0.2),
    )

    urdf_path = resolve_urdf()

    p.setAdditionalSearchPath(str(urdf_path.parent))
    p.setAdditionalSearchPath(
        str(PROJECT_ROOT / "assets" / "robots")
    )
    p.setAdditionalSearchPath(
        str(PROJECT_ROOT / "assets")
    )

    robot = UR5eCobot(
        str(urdf_path),
        [0.40, 0.0, scene.table_top_z],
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
        if gui:
            time.sleep(1 / 240)

    tcp, target_quat = get_tcp(robot)

    return env, scene, robot, cell_id, cell_pos, tcp, target_quat


def displace_cell(cell_id, rng):
    """
    Physically move the cell after the stale target has already been planned.

    Magnitudes are intentionally moderate so both old and new target locations
    remain within the UR5e tabletop workspace.
    """
    old_pos, old_orn = p.getBasePositionAndOrientation(cell_id)
    old_pos = np.asarray(old_pos, dtype=float)

    dx = float(rng.uniform(-0.08, 0.08))
    if abs(dx) < 0.045:
        dx = 0.055 if dx >= 0 else -0.055

    dy = float(rng.uniform(-0.08, 0.08))
    if abs(dy) < 0.045:
        dy = -0.055 if dy >= 0 else 0.055

    new_pos = old_pos.copy()
    new_pos[0] += dx
    new_pos[1] += dy

    p.resetBasePositionAndOrientation(
        cell_id,
        new_pos.tolist(),
        old_orn,
    )

    # Let contact settle.
    for _ in range(12):
        p.stepSimulation()

    actual = get_body_pos(cell_id)

    return old_pos, actual


def execute_cartesian_target(
    robot,
    planner,
    target_pos,
    target_quat,
    path_step_label="",
):
    """
    Execute a lab-controller Cartesian move using Kristen's dense-path planner
    and UR5e closed-loop DLS controller.
    """
    start_tcp, _ = get_tcp(robot)

    dense = planner.generate_dense_path(
        [tuple(start_tcp), tuple(np.asarray(target_pos, dtype=float))]
    )

    reached_last = False
    pe = np.nan
    oe = np.nan

    for pt in dense:
        reached_last, pe, oe = robot.move_tcp_dls(
            pt,
            target_quat,
            dt=1 / 240.0,
            tol_pos=0.004,
            tol_ori=0.04,
            max_steps=160,
        )

    final_tcp, _ = get_tcp(robot)

    return {
        "dense_slices": len(dense),
        "controller_reached_last": int(bool(reached_last)),
        "controller_pos_err": float(pe),
        "controller_ori_err": float(oe),
        "final_tcp": final_tcp,
    }


def make_v22_feature_state(
    features,
    physical_shift_m,
    no_progress_count,
    state_change_magnitude,
):
    """
    Translate the lab workcell observation into the same structured feature
    representation used by the frozen V22 Adaptive policy.

    These values deliberately describe a healthy observation:
      - object is visible/detected
      - perception is high-confidence
      - base/navigation is not the issue
      - IK is not flagged
      - the object-plan shift is directly measured from PyBullet geometry
      - repeated task-level no-progress is observed
    """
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

        "estimated_shift_m_filled": float(physical_shift_m),
        "shift_measurement_available": 1.0,
        "movement_known": 1.0,
        "observed_base_error_m": 0.0,
        "ik_failed": 0.0,

        "no_progress_count": float(no_progress_count),
        "same_action_count": float(no_progress_count),
        "last_action_changed_state": 0.0,
        "state_change_magnitude": float(state_change_magnitude),
        "repeated_no_progress_flag": float(
            no_progress_count >= 2
        ),
    }

    for f in features:
        s.setdefault(f, HISTORY_DEFAULTS.get(f, 0.0))

    return s


def predict_adaptive(model, features, inv, state):
    X = pd.DataFrame(
        [[float(state.get(f, HISTORY_DEFAULTS.get(f, 0.0))) for f in features]],
        columns=features,
    )

    pred = int(model.predict(X)[0])

    confidence = np.nan
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        confidence = float(np.max(probs))

    return inv[pred], confidence


def skill_guide_text():
    return "\n".join(
        f"- {a}: {SKILL_GUIDE[a]}"
        for a in ALLOWED_ACTIONS
    )


def call_llm_recovery(
    args,
    physical_shift_m,
    no_progress_count,
    previous_action,
):
    prompt = f"""You are the exception-recovery reasoner for a UR5e robot.

The robot planned an arm target before execution. The object is still clearly
visible, but the observed object position is now different from the planned
target. Repeated execution of the stale plan has produced no task progress.

OBSERVABLE STATE:
{{
  "object_detected": 1,
  "perception_confidence": 0.98,
  "physical_target_shift_m": {physical_shift_m:.5f},
  "no_progress_count": {no_progress_count},
  "previous_action": "{previous_action}",
  "ik_failed": 0
}}

RECOVERY SKILL GUIDE:
{skill_guide_text()}

Choose exactly one allowed recovery action. Use only the observable evidence.
Do not output coordinates.

Return ONLY:
{{"action":"ONE_ALLOWED_ACTION","reason":"one short sentence"}}
"""

    payload = {
        "model": args.model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a robot recovery planner. "
                    "Return only one complete JSON object. "
                    "No markdown. No chain-of-thought."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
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
    except requests.RequestException as exc:
        return {
            "ok": False,
            "action": "",
            "reason": "",
            "latency_s": time.perf_counter() - t0,
            "error": str(exc),
        }

    latency = time.perf_counter() - t0

    if not r.ok:
        return {
            "ok": False,
            "action": "",
            "reason": "",
            "latency_s": latency,
            "error": f"HTTP {r.status_code}: {r.text}",
        }

    try:
        raw = r.json()["message"]["content"]
        obj = json.loads(raw)
        action = str(obj.get("action", "")).strip().upper()
        reason = str(obj.get("reason", "")).strip()
    except Exception as exc:
        return {
            "ok": False,
            "action": "",
            "reason": "",
            "latency_s": latency,
            "error": f"JSON parse error: {exc}",
        }

    if action not in ALLOWED_ACTIONS:
        return {
            "ok": False,
            "action": action,
            "reason": reason,
            "latency_s": latency,
            "error": f"Invalid action: {action}",
        }

    return {
        "ok": True,
        "action": action,
        "reason": reason,
        "latency_s": latency,
        "error": "",
    }


def execute_recovery_action(
    action,
    robot,
    planner,
    target_quat,
    planned_hover,
    actual_hover,
):
    """
    Map the shared recovery ontology to actions meaningful in the fixed-arm lab
    workcell.

    Only arm-relevant actions can solve this fixed-arm target-displacement
    experiment. Base-navigation actions are deliberately no-ops here.
    """
    if action == "REPLAN_ARM_TO_OBSERVED_OBJECT":
        result = execute_cartesian_target(
            robot,
            planner,
            actual_hover,
            target_quat,
        )

    elif action in ("RETRY_MOTION", "RETRY_ARM_IK"):
        result = execute_cartesian_target(
            robot,
            planner,
            planned_hover,
            target_quat,
        )

    elif action == "SEARCH_AND_REOBSERVE":
        tcp, _ = get_tcp(robot)
        result = {
            "dense_slices": 0,
            "controller_reached_last": 1,
            "controller_pos_err": 0.0,
            "controller_ori_err": 0.0,
            "final_tcp": tcp,
        }

    else:
        # REPLAN_BASE_PATH and CORRECT_BASE_POSE are not applicable in this
        # fixed-arm workcell and therefore cause no arm motion.
        tcp, _ = get_tcp(robot)
        result = {
            "dense_slices": 0,
            "controller_reached_last": 0,
            "controller_pos_err": np.nan,
            "controller_ori_err": np.nan,
            "final_tcp": tcp,
        }

    task_error = float(
        np.linalg.norm(
            np.asarray(result["final_tcp"])
            - np.asarray(actual_hover)
        )
    )

    result["task_error_to_actual_hover_m"] = task_error
    return result


def run_trial(
    trial_id,
    rng,
    args,
    adaptive_model,
    adaptive_features,
    adaptive_inv,
):
    env = None

    try:
        (
            env,
            scene,
            robot,
            cell_id,
            initial_cell_pos,
            tcp_start,
            target_quat,
        ) = setup_workcell(args.gui)

        planner = CartesianPathPlanner(
            path_step=args.path_step
        )

        planned_hover = (
            np.asarray(initial_cell_pos, dtype=float)
            + np.array([0.0, 0.0, args.hover_height])
        )

        # ---------------------------------------------------------
        # Failure injection: target moves AFTER planning.
        # ---------------------------------------------------------
        old_pos, actual_cell_pos = displace_cell(
            cell_id,
            rng,
        )

        actual_hover = (
            np.asarray(actual_cell_pos, dtype=float)
            + np.array([0.0, 0.0, args.hover_height])
        )

        physical_shift = float(
            np.linalg.norm(
                np.asarray(actual_cell_pos[:2])
                - np.asarray(initial_cell_pos[:2])
            )
        )

        print(
            f"[Trial {trial_id:02d}] "
            f"target shift={physical_shift:.3f} m"
        )

        # ---------------------------------------------------------
        # Execute stale plan once, then keep trying stale plan until
        # task-level no-progress reaches calibrated patience.
        # ---------------------------------------------------------
        attempt_rows = []
        no_progress_count = 0
        same_action_count = 0
        previous_task_error = None

        stale_attempt = 0

        while no_progress_count < args.progress_patience:
            stale_attempt += 1
            same_action_count += 1

            move = execute_cartesian_target(
                robot,
                planner,
                planned_hover,
                target_quat,
            )

            task_error = float(
                np.linalg.norm(
                    np.asarray(move["final_tcp"])
                    - actual_hover
                )
            )

            if previous_task_error is None:
                improvement = np.nan
                # First execution establishes the stale-plan result.
                changed = 1
            else:
                improvement = float(
                    previous_task_error - task_error
                )
                changed = int(
                    improvement > args.progress_epsilon
                )

                if changed:
                    no_progress_count = 0
                else:
                    no_progress_count += 1

            attempt_rows.append({
                "trial": trial_id,
                "phase": "STALE_PLAN",
                "attempt": stale_attempt,
                "action": "RETRY_STALE_PLAN",
                "physical_target_shift_m": physical_shift,
                "task_error_to_actual_hover_m": task_error,
                "task_error_improvement_m": improvement,
                "no_progress_count": no_progress_count,
                "controller_pos_err": move["controller_pos_err"],
                "controller_ori_err": move["controller_ori_err"],
                "dense_slices": move["dense_slices"],
            })

            print(
                f"  stale attempt {stale_attempt}: "
                f"task_err={task_error:.4f} m | "
                f"no_progress={no_progress_count}"
            )

            previous_task_error = task_error

            # Safety guard. With a deterministic stale target, this should
            # normally require patience + 1 total stale executions.
            if stale_attempt >= args.progress_patience + 3:
                break

        # ---------------------------------------------------------
        # Frozen V22 Adaptive policy transfer.
        # ---------------------------------------------------------
        feature_state = make_v22_feature_state(
            adaptive_features,
            physical_shift_m=physical_shift,
            no_progress_count=no_progress_count,
            state_change_magnitude=0.0,
        )

        v22_action, v22_conf = predict_adaptive(
            adaptive_model,
            adaptive_features,
            adaptive_inv,
            feature_state,
        )

        print(
            f"  V22 transfer action: {v22_action} "
            f"(confidence={v22_conf:.3f})"
        )

        v22_result = execute_recovery_action(
            v22_action,
            robot,
            planner,
            target_quat,
            planned_hover,
            actual_hover,
        )

        v22_success = int(
            v22_result["task_error_to_actual_hover_m"]
            <= args.verify_tolerance
        )

        attempt_rows.append({
            "trial": trial_id,
            "phase": "V22_TRANSFER",
            "attempt": 1,
            "action": v22_action,
            "physical_target_shift_m": physical_shift,
            "task_error_to_actual_hover_m":
                v22_result["task_error_to_actual_hover_m"],
            "task_error_improvement_m": np.nan,
            "no_progress_count": no_progress_count,
            "controller_pos_err": v22_result["controller_pos_err"],
            "controller_ori_err": v22_result["controller_ori_err"],
            "dense_slices": v22_result["dense_slices"],
        })

        llm_called = False
        llm_action = ""
        llm_success = False
        llm_latency = 0.0
        llm_reason = ""
        final_success = bool(v22_success)

        # ---------------------------------------------------------
        # Optional LLM fallback if cross-environment transfer fails.
        # ---------------------------------------------------------
        if (
            not final_success
            and not args.disable_llm_fallback
        ):
            llm_called = True

            proposal = call_llm_recovery(
                args,
                physical_shift_m=physical_shift,
                no_progress_count=no_progress_count,
                previous_action=v22_action,
            )

            llm_latency = float(proposal["latency_s"])

            if proposal["ok"]:
                llm_action = proposal["action"]
                llm_reason = proposal["reason"]

                llm_result = execute_recovery_action(
                    llm_action,
                    robot,
                    planner,
                    target_quat,
                    planned_hover,
                    actual_hover,
                )

                llm_success = bool(
                    llm_result[
                        "task_error_to_actual_hover_m"
                    ]
                    <= args.verify_tolerance
                )

                attempt_rows.append({
                    "trial": trial_id,
                    "phase": "LLM_FALLBACK",
                    "attempt": 1,
                    "action": llm_action,
                    "physical_target_shift_m": physical_shift,
                    "task_error_to_actual_hover_m":
                        llm_result[
                            "task_error_to_actual_hover_m"
                        ],
                    "task_error_improvement_m": np.nan,
                    "no_progress_count": no_progress_count,
                    "controller_pos_err":
                        llm_result["controller_pos_err"],
                    "controller_ori_err":
                        llm_result["controller_ori_err"],
                    "dense_slices": llm_result["dense_slices"],
                })

                final_success = llm_success

            else:
                llm_reason = proposal["error"]

        final_tcp, _ = get_tcp(robot)
        final_error = float(
            np.linalg.norm(
                final_tcp - actual_hover
            )
        )

        print(
            f"  verified final error={final_error:.4f} m | "
            f"success={int(final_success)}"
        )

        trial_row = {
            "trial": trial_id,
            "physical_target_shift_m": physical_shift,
            "stale_attempts": stale_attempt,
            "no_progress_count_at_escalation": no_progress_count,

            "v22_action": v22_action,
            "v22_confidence": v22_conf,
            "v22_success": v22_success,

            "llm_called": int(llm_called),
            "llm_action": llm_action,
            "llm_success": int(llm_success),
            "llm_latency_s": llm_latency,
            "llm_reason": llm_reason,

            "final_success": int(final_success),
            "final_task_error_m": final_error,
        }

        return trial_row, attempt_rows

    finally:
        try:
            p.disconnect()
        except Exception:
            pass


def main():
    args = parse_args()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    adaptive_model, adaptive_features, adaptive_inv = (
        load_adaptive_bundle(args.v22_model)
    )

    rng = np.random.default_rng(args.seed)

    trial_rows = []
    attempt_rows = []

    for trial in range(1, args.trials + 1):
        row, attempts = run_trial(
            trial,
            rng,
            args,
            adaptive_model,
            adaptive_features,
            adaptive_inv,
        )

        trial_rows.append(row)
        attempt_rows.extend(attempts)

    trials = pd.DataFrame(trial_rows)
    attempts = pd.DataFrame(attempt_rows)

    trials.to_csv(
        TRIALS_OUT,
        index=False,
    )
    attempts.to_csv(
        ATTEMPTS_OUT,
        index=False,
    )

    summary = pd.DataFrame([{
        "n": len(trials),
        "mean_target_shift_m":
            trials["physical_target_shift_m"].mean(),

        "v22_replan_arm_rate":
            trials["v22_action"]
            .eq("REPLAN_ARM_TO_OBSERVED_OBJECT")
            .mean(),

        "v22_transfer_success_rate":
            trials["v22_success"].mean(),

        "llm_fallback_rate":
            trials["llm_called"].mean(),

        "llm_success_rate_when_called": (
            trials.loc[
                trials["llm_called"].eq(1),
                "llm_success",
            ].mean()
            if trials["llm_called"].sum()
            else np.nan
        ),

        "overall_verified_success_rate":
            trials["final_success"].mean(),

        "mean_final_task_error_m":
            trials["final_task_error_m"].mean(),
    }])

    summary.to_csv(
        SUMMARY_OUT,
        index=False,
    )

    print()
    print("=" * 150)
    print("V24 UR5e + ROBOTIQ WORKCELL TRANSFER SUMMARY")
    print("=" * 150)
    print(summary.to_string(index=False))

    print()
    print("V22 TRANSFER ACTION COUNTS")
    print("-" * 150)
    print(
        trials["v22_action"]
        .value_counts()
        .rename_axis("action")
        .reset_index(name="n")
        .to_string(index=False)
    )

    print()
    print("INTERPRETATION")
    print("-" * 150)
    print(
        "The strongest V24 result is high frozen-V22 recovery success with "
        "REPLAN_ARM_TO_OBSERVED_OBJECT in Kristen's UR5e + Robotiq workcell, "
        "because the recovery is now executed through the lab's Cartesian "
        "planner and closed-loop DLS controller rather than the earlier proxy "
        "recovery executor. LLM fallback is secondary and should be reported "
        "separately rather than counted as frozen-policy transfer."
    )

    print()
    print("Saved:")
    print(f"  {TRIALS_OUT}")
    print(f"  {ATTEMPTS_OUT}")
    print(f"  {SUMMARY_OUT}")


if __name__ == "__main__":
    main()
