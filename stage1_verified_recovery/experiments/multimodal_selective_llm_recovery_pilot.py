r"""
experiments/multimodal_selective_llm_recovery_pilot.py

Multimodal sensor-grounded recovery pilot.

This study combines:
  1) LiDAR-derived local traversability
  2) RGB-D-derived visibility / target displacement uncertainty
  3) noisy odometry-like base-pose error
  4) IK execution outcome

It compares:
  - LIGHTWEIGHT: a fast threshold/rule policy using derived sensor state
  - SELECTIVE_LLM: same lightweight policy for routine cases, but Qwen3:8B
    receives richer raw evidence for ambiguous cases and may choose one action.

Important:
The LiDAR and RGB-D sub-scenes are generated sequentially within one logical
episode. They are both physically grounded in PyBullet, but this is still a
fusion benchmark rather than a single photorealistic integrated workcell.

Pilot:
  py experiments\multimodal_selective_llm_recovery_pilot.py --episodes 24 --max-llm-calls 8 --seed 2027

Larger:
  py experiments\multimodal_selective_llm_recovery_pilot.py --episodes 80 --max-llm-calls 30 --seed 2027

Requires:
  experiments/lidar_conservative_occupancy_study.py
  experiments/rgbd_occlusion_sensor_grounding_study_v3.py
  Ollama running locally with qwen3:8b
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import pandas as pd
import pybullet as p
import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

LIDAR_PATH = EXPERIMENTS_DIR / "lidar_conservative_occupancy_study.py"
RGBD_PATH = EXPERIMENTS_DIR / "rgbd_occlusion_sensor_grounding_study_v3.py"

EPISODES_PATH = DATA_DIR / "multimodal_selective_llm_episodes.csv"
SUMMARY_PATH = RESULTS_DIR / "multimodal_selective_llm_summary.csv"
LLM_PATH = DATA_DIR / "multimodal_selective_llm_calls.csv"


ACTIONS = [
    "REPLAN_BASE_PATH",
    "SEARCH_AND_REOBSERVE",
    "CORRECT_BASE_POSE",
    "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "RETRY_ARM_IK",
    "RETRY_MOTION",
]

ACTION_DESCRIPTIONS = {
    "REPLAN_BASE_PATH":
        "Replan mobile-base navigation because current local route is not safely traversable.",
    "SEARCH_AND_REOBSERVE":
        "Acquire a new observation before acting because target perception is unreliable or movement is unresolved.",
    "CORRECT_BASE_POSE":
        "Correct mobile-base localization/pose error before manipulation.",
    "REPLAN_ARM_TO_OBSERVED_OBJECT":
        "Replan arm motion to the newly observed target position.",
    "RETRY_ARM_IK":
        "Retry inverse kinematics after the scene and base pose are otherwise acceptable.",
    "RETRY_MOTION":
        "Retry/continue the current motion when no higher-priority recovery is indicated.",
}


def load_module(path: Path, name: str):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found:\n  {path}")

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# =============================================================================
# OLLAMA
# =============================================================================

def extract_action(text: str):
    upper = text.upper()

    # Prefer JSON if present.
    m = re.search(r'"action"\s*:\s*"([A-Z_]+)"', upper)
    if m and m.group(1) in ACTIONS:
        return m.group(1)

    # Otherwise accept a single known action appearing in text.
    found = [a for a in ACTIONS if a in upper]
    if len(found) == 1:
        return found[0]

    return None


def ask_qwen(evidence: dict, model="qwen3:8b", timeout_s=300):
    action_text = "\n".join(
        f"- {a}: {ACTION_DESCRIPTIONS[a]}"
        for a in ACTIONS
    )

    prompt = f"""
You are choosing ONE immediate recovery action for a mobile manipulator.

Use the sensor evidence itself. Do not assume that a noisy estimate is ground truth.
Prefer re-observation when perception evidence is too weak to justify manipulation.
Prefer a safe navigation response when corridor evidence is marginal.
Do not invent actions outside the allowed list.

Allowed actions:
{action_text}

Sensor evidence:
NAVIGATION / LIDAR
- estimated traversable: {evidence['lidar_est_traversable']}
- best feasible heading: {evidence['lidar_best_heading_deg']:.1f} deg
- feasible heading span: {evidence['lidar_heading_span_deg']:.1f} deg
- best corridor margin: {evidence['lidar_best_margin_m']:.3f} m
- LiDAR confidence: {evidence['lidar_confidence']:.3f}
- front minimum clearance: {evidence['front_min_clearance_m']:.3f} m
- front blockage fraction: {evidence['front_blockage_fraction']:.3f}

VISION / RGB-D
- target detected: {evidence['object_detected']}
- target visibility fraction: {evidence['visibility_fraction']:.3f}
- valid depth fraction: {evidence['valid_depth_fraction']:.3f}
- perception confidence: {evidence['perception_confidence']:.3f}
- estimated target shift: {evidence['estimated_shift_text']}
- movement status: {evidence['movement_status_text']}

ROBOT STATE
- observed base pose error: {evidence['observed_base_error_m']:.3f} m
- IK attempt failed: {evidence['ik_failed']}

Return ONLY compact JSON:
{{"action":"ACTION_NAME","reason":"brief reason"}}
""".strip()

    payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "stream": False,
        "think": False,
        "options": {
            "temperature": 0
        },
    }

    t0 = time.perf_counter()

    r = requests.post(
        "http://localhost:11434/api/chat",
        json=payload,
        timeout=timeout_s,
    )
    r.raise_for_status()

    elapsed_s = time.perf_counter() - t0

    data = r.json()
    text = data.get("message", {}).get("content", "").strip()
    action = extract_action(text)

    return action, text, elapsed_s


# =============================================================================
# POLICY LOGIC
# =============================================================================

def lightweight_policy(e):
    """
    Fast routine policy using only derived sensor state.
    """
    if e["lidar_est_traversable"] == 0:
        return "REPLAN_BASE_PATH"

    if (
        e["object_detected"] == 0
        or e["perception_confidence"] < 0.65
        or e["movement_known"] == 0
    ):
        return "SEARCH_AND_REOBSERVE"

    if e["observed_base_error_m"] >= 0.06:
        return "CORRECT_BASE_POSE"

    if e["object_shifted"] == 1:
        return "REPLAN_ARM_TO_OBSERVED_OBJECT"

    if e["ik_failed"] == 1:
        return "RETRY_ARM_IK"

    return "RETRY_MOTION"


def expert_action(e):
    """
    Evaluation-only action using privileged physical ground truth.

    Priority:
      1) unreliable target observation -> reobserve
      2) physically non-traversable local route -> replan base
      3) true base-pose error -> correct pose
      4) true target movement -> replan arm
      5) true IK failure -> retry IK
      6) otherwise continue/retry motion
    """
    if e["true_perception_confident"] == 0:
        return "SEARCH_AND_REOBSERVE"

    if e["lidar_true_traversable"] == 0:
        return "REPLAN_BASE_PATH"

    if e["true_base_error_m"] >= 0.06:
        return "CORRECT_BASE_POSE"

    if e["true_object_shifted"] == 1:
        return "REPLAN_ARM_TO_OBSERVED_OBJECT"

    if e["ik_failed"] == 1:
        return "RETRY_ARM_IK"

    return "RETRY_MOTION"


def is_ambiguous(e):
    """
    Escalation gate based on uncertainty / near-threshold evidence.
    """
    near_corridor_boundary = abs(e["lidar_best_margin_m"]) < 0.08
    narrow_heading_support = (
        e["lidar_est_traversable"] == 1
        and e["lidar_heading_span_deg"] < 14.0
    )

    near_pose_threshold = abs(
        e["observed_base_error_m"] - 0.06
    ) < 0.015

    return bool(
        e["lidar_confidence"] < 0.65
        or near_corridor_boundary
        or narrow_heading_support
        or e["object_detected"] == 0
        or e["perception_confidence"] < 0.65
        or e["movement_known"] == 0
        or near_pose_threshold
    )


# =============================================================================
# ONE LOGICAL MULTIMODAL EPISODE
# =============================================================================

def generate_episode(rng, lidar_mod, rgbd_mod, args):
    """
    Generate two PyBullet-grounded observations sequentially and fuse them into
    one logical recovery state.
    """
    prev = lidar_mod.load_previous()
    lidar_base = prev.load_base()
    env = lidar_base.load_env()

    # -------------------------------------------------------------------------
    # LiDAR physical scene
    # -------------------------------------------------------------------------
    world, lidar_scene, obstacle_ids = lidar_base.randomize_obstacle_scene(
        env,
        rng,
    )

    raw_scan = lidar_base.simulate_lidar(
        world.base_id
    )

    scan = prev.noisy_scan(
        raw_scan,
        rng,
        sigma_m=args.range_noise,
        dropout_prob=args.lidar_dropout,
    )

    robot_length, robot_width = prev.robot_footprint_from_aabb(
        world.base_id
    )

    required_width = (
        robot_width
        + 2.0 * args.safety_margin
    )

    points = prev.scan_to_local_points(
        scan
    )

    est_feasible, margins, _ = lidar_mod.evaluate_headings(
        points=points,
        robot_length_m=robot_length,
        required_width_m=required_width,
        horizon_m=args.horizon,
        heading_limit_deg=args.heading_limit,
        heading_step_deg=args.heading_step,
        occupancy_padding_m=args.occupancy_padding,
    )

    true_feasible = prev.geometry_feasible_headings(
        base_id=world.base_id,
        obstacle_ids=obstacle_ids,
        required_width_m=required_width,
        horizon_m=args.horizon,
        heading_limit_deg=args.heading_limit,
        heading_step_deg=args.heading_step,
    )

    est_traversable = int(len(est_feasible) > 0)
    true_traversable = int(len(true_feasible) > 0)

    heading_span = prev.contiguous_span_deg(
        est_feasible,
        args.heading_step,
    )

    best_h, best_margin = prev.best_heading(
        est_feasible,
        margins,
    )

    lidar_confidence = prev.compute_confidence(
        estimated_available=est_traversable,
        feasible_headings=est_feasible,
        heading_span_deg=heading_span,
        best_margin_m=best_margin,
        num_points=len(points),
        required_width_m=required_width,
    )

    lidar_features = lidar_base.extract_lidar_features(
        scan
    )

    # -------------------------------------------------------------------------
    # RGB-D physical scene
    # Note: build_random_scene resets PyBullet. LiDAR evidence is already saved.
    # -------------------------------------------------------------------------
    vision_scene = rgbd_mod.build_random_scene(
        rng
    )

    obs = rgbd_mod.observe_target_rgbd(
        camera_xyz=vision_scene["camera_xyz"],
        target_id=vision_scene["target_id"],
        target_center=vision_scene["target_xyz"],
        target_half_extents=vision_scene["target_half"],
        rng=rng,
        depth_noise_sigma=args.depth_noise,
        depth_dropout_prob=args.depth_dropout,
    )

    perception = rgbd_mod.derive_perception_state(
        obs,
        nominal_target_xyz=vision_scene["nominal_target_xyz"],
        target_half_extents=vision_scene["target_half"],
    )

    truth = rgbd_mod.derive_truth(
        vision_scene
    )

    # -------------------------------------------------------------------------
    # Odometry-like and IK evidence
    # -------------------------------------------------------------------------
    true_base_error_m = rng.uniform(
        0.0,
        0.11,
    )

    observed_base_error_m = max(
        0.0,
        true_base_error_m
        + rng.gauss(
            0.0,
            0.010,
        ),
    )

    # IK failure is more likely when target moved or base error is substantial,
    # but still stochastic to mimic execution variability.
    ik_prob = 0.10

    if truth["true_object_shifted"] == 1:
        ik_prob += 0.25

    if true_base_error_m >= 0.06:
        ik_prob += 0.25

    ik_prob = min(
        0.80,
        ik_prob,
    )

    ik_failed = int(
        rng.random() < ik_prob
    )

    estimated_shift_m = perception[
        "estimated_shift_m"
    ]

    if math.isnan(
        estimated_shift_m
    ):
        estimated_shift_text = "unknown"
    else:
        estimated_shift_text = f"{estimated_shift_m:.3f} m"

    movement_status_text = (
        "UNKNOWN"
        if perception["movement_known"] == 0
        else (
            "MOVED"
            if perception["object_shifted"] == 1
            else "NOT_MOVED"
        )
    )

    return {
        "lidar_scene": lidar_scene,
        "vision_scene": vision_scene["scene"],

        "lidar_true_traversable": true_traversable,
        "lidar_est_traversable": est_traversable,
        "lidar_best_heading_deg": best_h,
        "lidar_heading_span_deg": heading_span,
        "lidar_best_margin_m": best_margin,
        "lidar_confidence": lidar_confidence,

        "front_min_clearance_m": lidar_features[
            "front_min_clearance_m"
        ],
        "front_blockage_fraction": lidar_features[
            "front_blockage_fraction"
        ],

        "object_detected": perception[
            "object_detected"
        ],
        "perception_confidence": perception[
            "perception_confidence"
        ],
        "movement_known": perception[
            "movement_known"
        ],
        "object_shifted": perception[
            "object_shifted"
        ],
        "estimated_shift_m": estimated_shift_m,
        "estimated_shift_text": estimated_shift_text,
        "movement_status_text": movement_status_text,

        "visibility_fraction": obs[
            "visibility_fraction"
        ],
        "valid_depth_fraction": obs[
            "valid_depth_fraction"
        ],

        "true_perception_confident": truth[
            "true_perception_confident"
        ],
        "true_object_shifted": truth[
            "true_object_shifted"
        ],

        "true_base_error_m": true_base_error_m,
        "observed_base_error_m": observed_base_error_m,

        "ik_failed": ik_failed,
    }


# =============================================================================
# MAIN
# =============================================================================

def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument("--episodes", type=int, default=24)
    ap.add_argument("--max-llm-calls", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2027)

    ap.add_argument("--model", type=str, default="qwen3:8b")

    ap.add_argument("--safety-margin", type=float, default=0.06)
    ap.add_argument("--occupancy-padding", type=float, default=0.10)
    ap.add_argument("--horizon", type=float, default=1.05)
    ap.add_argument("--heading-limit", type=float, default=50.0)
    ap.add_argument("--heading-step", type=float, default=2.0)

    ap.add_argument("--range-noise", type=float, default=0.015)
    ap.add_argument("--lidar-dropout", type=float, default=0.01)

    ap.add_argument("--depth-noise", type=float, default=0.010)
    ap.add_argument("--depth-dropout", type=float, default=0.03)

    return ap.parse_args()


def main():
    args = parse_args()

    lidar_mod = load_module(
        LIDAR_PATH,
        "multimodal_lidar",
    )

    rgbd_mod = load_module(
        RGBD_PATH,
        "multimodal_rgbd",
    )

    rng = random.Random(
        args.seed
    )

    client = p.connect(
        p.DIRECT
    )

    if client < 0:
        raise RuntimeError(
            "Could not connect to PyBullet."
        )

    rows = []
    llm_rows = []
    llm_calls = 0

    print()
    print("=" * 122)
    print("MULTIMODAL SENSOR-GROUNDED SELECTIVE-LLM RECOVERY PILOT")
    print("=" * 122)
    print(
        f"Episodes={args.episodes} | "
        f"max LLM calls={args.max_llm_calls} | "
        f"model={args.model}"
    )
    print()

    try:
        for ep in range(
            1,
            args.episodes + 1,
        ):
            evidence = generate_episode(
                rng,
                lidar_mod,
                rgbd_mod,
                args,
            )

            oracle = expert_action(
                evidence
            )

            light_action = lightweight_policy(
                evidence
            )

            ambiguous = is_ambiguous(
                evidence
            )

            selected_action = light_action
            used_llm = 0
            llm_valid = 0
            llm_latency_s = float("nan")
            llm_text = ""

            if (
                ambiguous
                and llm_calls < args.max_llm_calls
            ):
                llm_calls += 1
                used_llm = 1

                try:
                    action, text, latency_s = ask_qwen(
                        evidence,
                        model=args.model,
                    )

                    llm_text = text
                    llm_latency_s = latency_s

                    if action in ACTIONS:
                        selected_action = action
                        llm_valid = 1

                except Exception as ex:
                    llm_text = (
                        f"ERROR: {type(ex).__name__}: {ex}"
                    )

                llm_rows.append({
                    "episode": ep,
                    "oracle_action": oracle,
                    "lightweight_action": light_action,
                    "llm_action": selected_action if llm_valid else "",
                    "llm_valid": llm_valid,
                    "llm_latency_s": llm_latency_s,
                    "llm_raw_response": llm_text,
                })

            row = {
                "episode": ep,
                **{
                    k: v
                    for k, v in evidence.items()
                    if k not in {
                        "estimated_shift_text",
                        "movement_status_text",
                    }
                },
                "ambiguous": int(
                    ambiguous
                ),
                "oracle_action": oracle,
                "lightweight_action": light_action,
                "selective_action": selected_action,
                "used_llm": used_llm,
                "llm_valid": llm_valid,
                "llm_latency_s": llm_latency_s,
                "lightweight_correct": int(
                    light_action == oracle
                ),
                "selective_correct": int(
                    selected_action == oracle
                ),
            }

            rows.append(
                row
            )

            print(
                f"[{ep:>3}/{args.episodes}] "
                f"LIDAR={evidence['lidar_scene']:<15} "
                f"RGBD={evidence['vision_scene']:<27} | "
                f"amb={int(ambiguous)} | "
                f"oracle={oracle:<30} | "
                f"light={light_action:<30} | "
                f"select={selected_action:<30} | "
                f"LLM={'YES' if used_llm else 'no'}"
            )

    finally:
        p.disconnect()

    df = pd.DataFrame(
        rows
    )

    df.to_csv(
        EPISODES_PATH,
        index=False,
    )

    pd.DataFrame(
        llm_rows
    ).to_csv(
        LLM_PATH,
        index=False,
    )

    amb = df[
        df["ambiguous"] == 1
    ]

    routine = df[
        df["ambiguous"] == 0
    ]

    called = df[
        df["used_llm"] == 1
    ]

    summary = pd.DataFrame([
        {
            "policy": "LIGHTWEIGHT",
            "episodes": len(df),
            "overall_accuracy": df[
                "lightweight_correct"
            ].mean(),
            "ambiguous_accuracy": (
                amb[
                    "lightweight_correct"
                ].mean()
                if len(amb)
                else float("nan")
            ),
            "routine_accuracy": (
                routine[
                    "lightweight_correct"
                ].mean()
                if len(routine)
                else float("nan")
            ),
            "llm_calls": 0,
            "mean_llm_latency_s": float("nan"),
        },
        {
            "policy": "SELECTIVE_LLM",
            "episodes": len(df),
            "overall_accuracy": df[
                "selective_correct"
            ].mean(),
            "ambiguous_accuracy": (
                amb[
                    "selective_correct"
                ].mean()
                if len(amb)
                else float("nan")
            ),
            "routine_accuracy": (
                routine[
                    "selective_correct"
                ].mean()
                if len(routine)
                else float("nan")
            ),
            "llm_calls": len(called),
            "mean_llm_latency_s": (
                called[
                    "llm_latency_s"
                ].mean()
                if len(called)
                else float("nan")
            ),
        },
    ])

    summary.to_csv(
        SUMMARY_PATH,
        index=False,
    )

    print()
    print("=" * 122)
    print("MULTIMODAL SELECTIVE-LLM RESULTS")
    print("=" * 122)

    print(
        f"Ambiguous episodes: "
        f"{len(amb)}/{len(df)} "
        f"({len(amb)/len(df)*100:.2f}%)"
    )

    print(
        f"LLM calls actually used: "
        f"{len(called)}"
    )

    print(
        f"Lightweight overall accuracy: "
        f"{df['lightweight_correct'].mean()*100:.2f}%"
    )

    print(
        f"Selective-LLM overall accuracy: "
        f"{df['selective_correct'].mean()*100:.2f}%"
    )

    if len(amb):
        print(
            f"Lightweight ambiguous accuracy: "
            f"{amb['lightweight_correct'].mean()*100:.2f}%"
        )

        print(
            f"Selective-LLM ambiguous accuracy: "
            f"{amb['selective_correct'].mean()*100:.2f}%"
        )

    if len(routine):
        print(
            f"Routine lightweight accuracy: "
            f"{routine['lightweight_correct'].mean()*100:.2f}%"
        )

    if len(called):
        valid_rate = called[
            "llm_valid"
        ].mean()

        print(
            f"Valid LLM action rate: "
            f"{valid_rate*100:.2f}%"
        )

        print(
            f"Mean LLM latency: "
            f"{called['llm_latency_s'].mean():.2f} s"
        )

    print()
    print("Saved:")
    print(f"  {EPISODES_PATH}")
    print(f"  {LLM_PATH}")
    print(f"  {SUMMARY_PATH}")
    print()


if __name__ == "__main__":
    main()
