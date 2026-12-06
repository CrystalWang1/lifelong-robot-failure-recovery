r"""
experiments/diagnose_emergent_v5_failures.py

Failure-case diagnostic for the emergent randomized-world V5 benchmark.

Purpose
-------
Re-run the exact saved V5 episode specifications and diagnose why Atomic_XGB
and Hybrid_XGB fail while ORACLE succeeds.

For each unsuccessful learned-policy episode, report:
  - initial and final emergent failure signatures
  - full action sequence
  - oracle action at each step
  - whether learned action matched oracle
  - safety-shell overrides
  - execution failures
  - repeated-action loops
  - whether the sensed state materially changed after each action
  - likely failure mechanism

This script does NOT train a new model and does NOT call an LLM.

Run
---
py experiments\diagnose_emergent_v5_failures.py

Required
--------
data/emergent_v5_episode_specs.csv
models/integrated_v4_atomic_xgb.joblib
experiments/emergent_failure_randomized_world_study_v5.py

Outputs
-------
results/emergent_v5_failure_diagnostic_summary.csv
results/emergent_v5_failure_diagnostic_steps.csv
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pandas as pd
import pybullet as p


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

V5_PATH = EXPERIMENTS_DIR / "emergent_failure_randomized_world_study_v5.py"
SPEC_PATH = DATA_DIR / "emergent_v5_episode_specs.csv"

SUMMARY_OUT = RESULTS_DIR / "emergent_v5_failure_diagnostic_summary.csv"
STEPS_OUT = RESULTS_DIR / "emergent_v5_failure_diagnostic_steps.csv"


def load_module(path: Path, name: str):
    if not path.exists():
        raise FileNotFoundError(f"Missing required file:\n  {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def make_spec(v5, row):
    return v5.WorldSpec(
        episode=int(row["episode"]),
        obstacle_present=int(row["obstacle_present"]),
        obstacle_distance=float(row["obstacle_distance"]),
        obstacle_lateral=float(row["obstacle_lateral"]),
        obstacle_half_x=float(row["obstacle_half_x"]),
        obstacle_half_y=float(row["obstacle_half_y"]),
        occluder_present=int(row["occluder_present"]),
        occluder_fraction=float(row["occluder_fraction"]),
        occluder_lateral=float(row["occluder_lateral"]),
        occluder_half_x=float(row["occluder_half_x"]),
        occluder_half_y=float(row["occluder_half_y"]),
        occluder_half_z=float(row["occluder_half_z"]),
        base_dx=float(row["base_dx"]),
        base_dy=float(row["base_dy"]),
        base_yaw_deg=float(row["base_yaw_deg"]),
        object_dx=float(row["object_dx"]),
        object_dy=float(row["object_dy"]),
        ik_degradation=int(row["ik_degradation"]),
    )


def compact_state(s):
    return (
        round(float(s["front_min_clearance_m"]), 3),
        round(float(s["front_blockage_fraction"]), 3),
        round(float(s["perception_confidence"]), 3),
        round(float(s["estimated_shift_m_filled"]), 3),
        int(s["shift_measurement_available"]),
        round(float(s["physical_base_error_m"]), 3),
        int(s["ik_failed"]),
        int(s["lidar_est_traversable"]),
    )


def materially_changed(before, after):
    """
    Coarse state-change test. This is diagnostic, not a metric used by policy.
    """
    if int(before["lidar_est_traversable"]) != int(after["lidar_est_traversable"]):
        return True

    if int(before["object_detected"]) != int(after["object_detected"]):
        return True

    if int(before["movement_known"]) != int(after["movement_known"]):
        return True

    if int(before["ik_failed"]) != int(after["ik_failed"]):
        return True

    if abs(
        float(before["physical_base_error_m"])
        - float(after["physical_base_error_m"])
    ) >= 0.02:
        return True

    if (
        int(before["shift_measurement_available"]) == 1
        and int(after["shift_measurement_available"]) == 1
        and abs(
            float(before["estimated_shift_m_filled"])
            - float(after["estimated_shift_m_filled"])
        ) >= 0.02
    ):
        return True

    if abs(
        float(before["perception_confidence"])
        - float(after["perception_confidence"])
    ) >= 0.10:
        return True

    return False


def classify_failure(step_records, final_state, max_steps):
    actions = [r["executed_action"] for r in step_records]
    oracle_actions = [r["oracle_action"] for r in step_records]

    if any(int(r["execution_ok"]) == 0 for r in step_records):
        return "EXECUTION_FAILURE"

    if len(actions) >= 4:
        counts = pd.Series(actions).value_counts()
        if counts.iloc[0] / len(actions) >= 0.75:
            most = counts.index[0]
            return f"REPEATED_ACTION_LOOP:{most}"

    mismatch_rate = (
        sum(a != o for a, o in zip(actions, oracle_actions))
        / max(1, len(actions))
    )

    if mismatch_rate >= 0.50:
        return "DECISION_SEQUENCE_MISMATCH"

    no_change_rate = (
        sum(int(r["material_state_change"]) == 0 for r in step_records)
        / max(1, len(step_records))
    )

    if no_change_rate >= 0.50:
        return "ACTION_DID_NOT_RESOLVE_STATE"

    final_sig = step_records[-1]["post_failure_signature"] if step_records else "UNKNOWN"

    if len(step_records) >= max_steps:
        return f"MAX_STEPS:{final_sig}"

    return f"UNRESOLVED:{final_sig}"


def run_diagnostic_episode(
    policy,
    spec,
    v5,
    v3,
    env,
    model,
    features,
    inv,
    max_steps,
):
    world, occluder_id = v5.build_randomized_world(
        v3,
        env,
        spec,
    )

    rows = []
    overrides = 0

    initial_s = v3.sense(env, world)
    initial_sig = v5.emergent_failure_signature(initial_s)

    for step in range(1, max_steps + 1):
        before = v3.sense(env, world)

        if v5.task_complete(before):
            break

        oracle = v5.oracle_action(before)

        raw_action = v5.predict(
            model,
            features,
            inv,
            before,
        )

        action = raw_action
        reason = ""

        if policy == "Hybrid_XGB":
            action, reason = v5.apply_minimal_shell(
                before,
                raw_action,
            )
            if reason:
                overrides += 1

        ok, occluder_id = v5.execute_action(
            v3,
            env,
            world,
            occluder_id,
            action,
        )

        after = v3.sense(env, world)

        rows.append({
            "episode": spec.episode,
            "policy": policy,
            "step": step,
            "pre_failure_signature": v5.emergent_failure_signature(before),
            "post_failure_signature": v5.emergent_failure_signature(after),
            "oracle_action": oracle,
            "raw_action": raw_action,
            "executed_action": action,
            "matches_oracle": int(action == oracle),
            "override_reason": reason,
            "execution_ok": int(ok),
            "material_state_change": int(materially_changed(before, after)),

            "pre_front_clearance": before["front_min_clearance_m"],
            "pre_blockage_fraction": before["front_blockage_fraction"],
            "pre_perception_confidence": before["perception_confidence"],
            "pre_shift": before["estimated_shift_m_filled"],
            "pre_shift_available": before["shift_measurement_available"],
            "pre_base_error": before["physical_base_error_m"],
            "pre_ik_failed": before["ik_failed"],

            "post_front_clearance": after["front_min_clearance_m"],
            "post_blockage_fraction": after["front_blockage_fraction"],
            "post_perception_confidence": after["perception_confidence"],
            "post_shift": after["estimated_shift_m_filled"],
            "post_shift_available": after["shift_measurement_available"],
            "post_base_error": after["physical_base_error_m"],
            "post_ik_failed": after["ik_failed"],
        })

    final_state = v3.sense(env, world)
    success = int(v5.task_complete(final_state))

    diagnosis = (
        "SUCCESS"
        if success
        else classify_failure(rows, final_state, max_steps)
    )

    action_sequence = " -> ".join(
        r["executed_action"] for r in rows
    )

    oracle_sequence = " -> ".join(
        r["oracle_action"] for r in rows
    )

    return {
        "episode": spec.episode,
        "policy": policy,
        "initial_emergent_failure": initial_sig,
        "task_success": success,
        "steps": len(rows),
        "overrides": overrides,
        "final_emergent_failure": v5.emergent_failure_signature(final_state),
        "failure_diagnosis": diagnosis,
        "action_sequence": action_sequence,
        "oracle_sequence": oracle_sequence,
        "oracle_match_rate": (
            sum(r["matches_oracle"] for r in rows) / len(rows)
            if rows else 1.0
        ),
        "state_change_rate": (
            sum(r["material_state_change"] for r in rows) / len(rows)
            if rows else 1.0
        ),
        "execution_failures": sum(
            1 for r in rows if r["execution_ok"] == 0
        ),
    }, rows


def main():
    if not SPEC_PATH.exists():
        raise FileNotFoundError(
            f"Missing saved V5 specs:\n  {SPEC_PATH}"
        )

    v5 = load_module(
        V5_PATH,
        "failure_diag_v5",
    )

    v3 = load_module(
        v5.V3_PATH,
        "failure_diag_v3",
    )

    env = load_module(
        v3.ENV_PATH,
        "failure_diag_env",
    )

    model, features, inv = v5.load_atomic_xgb()

    specs_df = pd.read_csv(
        SPEC_PATH
    )

    specs = [
        make_spec(v5, row)
        for _, row in specs_df.iterrows()
    ]

    max_steps = 8

    p.connect(p.DIRECT)

    summaries = []
    all_steps = []

    print()
    print("=" * 132)
    print("EMERGENT V5 LEARNED-POLICY FAILURE DIAGNOSTIC")
    print("=" * 132)

    try:
        for policy in [
            "Atomic_XGB",
            "Hybrid_XGB",
        ]:
            for spec in specs:
                result, rows = run_diagnostic_episode(
                    policy,
                    spec,
                    v5,
                    v3,
                    env,
                    model,
                    features,
                    inv,
                    max_steps,
                )

                summaries.append(
                    result
                )

                all_steps.extend(
                    rows
                )

    finally:
        p.disconnect()

    summary_df = pd.DataFrame(
        summaries
    )

    steps_df = pd.DataFrame(
        all_steps
    )

    summary_df.to_csv(
        SUMMARY_OUT,
        index=False,
    )

    steps_df.to_csv(
        STEPS_OUT,
        index=False,
    )

    failed = summary_df[
        summary_df["task_success"] == 0
    ].copy()

    print()
    print("FAILED EPISODES")
    print("-" * 132)

    if len(failed):
        cols = [
            "policy",
            "episode",
            "initial_emergent_failure",
            "final_emergent_failure",
            "steps",
            "overrides",
            "oracle_match_rate",
            "state_change_rate",
            "failure_diagnosis",
            "action_sequence",
        ]

        print(
            failed[cols].to_string(
                index=False
            )
        )
    else:
        print("None")

    print()
    print("FAILURE-MECHANISM COUNTS")
    print("-" * 132)

    if len(failed):
        print(
            failed.groupby(
                [
                    "policy",
                    "failure_diagnosis",
                ]
            )
            .size()
            .sort_values(
                ascending=False
            )
            .to_string()
        )
    else:
        print("None")

    print()
    print("FAILED EPISODES — STEP-BY-STEP")
    print("-" * 132)

    for _, f in failed.iterrows():
        d = steps_df[
            (steps_df["policy"] == f["policy"])
            & (steps_df["episode"] == f["episode"])
        ]

        print()
        print(
            f"{f['policy']} episode {int(f['episode'])} | "
            f"initial={f['initial_emergent_failure']} | "
            f"final={f['final_emergent_failure']} | "
            f"diagnosis={f['failure_diagnosis']}"
        )

        show_cols = [
            "step",
            "pre_failure_signature",
            "oracle_action",
            "executed_action",
            "matches_oracle",
            "override_reason",
            "execution_ok",
            "material_state_change",
            "post_failure_signature",
        ]

        print(
            d[show_cols].to_string(
                index=False
            )
        )

    print()
    print("Saved:")
    print(f"  {SUMMARY_OUT}")
    print(f"  {STEPS_OUT}")


if __name__ == "__main__":
    main()
