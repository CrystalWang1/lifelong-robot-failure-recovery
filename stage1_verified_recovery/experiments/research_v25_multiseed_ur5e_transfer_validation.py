r"""
experiments/research_v25_multiseed_ur5e_transfer_validation.py

V25 RESEARCH: Larger multi-seed cross-environment validation of the frozen
V22 recovery policy in the UR5e + Robotiq workcell.

This experiment DOES NOT retrain V22 and DOES NOT use an LLM fallback.

Research question
-----------------
Does the recovery skill learned in the earlier proxy environment transfer
robustly to the UR5e + Robotiq workcell across multiple random seeds and a
broader range of physical post-plan target displacements?

Matched comparison
------------------
Each physical trial contains two conditions on the SAME displaced target:

    Baseline:
        repeat the stale pre-displacement plan until no-progress patience=3

    Frozen V22:
        observe the same failure state
        -> V22 Adaptive XGB
        -> execute selected recovery through Kristen's Cartesian planner + DLS
        -> verify TCP against the physically displaced target

The baseline and V22 therefore share the same:
    - robot
    - target displacement
    - controller
    - initial plan
    - task geometry

Only the recovery decision differs.

Recommended pilot
-----------------
py experiments\research_v25_multiseed_ur5e_transfer_validation.py --seeds 33027,34027,35027 --trials-per-seed 15

Publication-oriented run
------------------------
py experiments\research_v25_multiseed_ur5e_transfer_validation.py --seeds 33027,34027,35027,36027,37027 --trials-per-seed 25

Outputs
-------
data/research_v25_ur5e_multiseed_trials.csv
data/research_v25_ur5e_multiseed_attempts.csv

results/research_v25_ur5e_summary.csv
results/research_v25_ur5e_by_seed.csv
results/research_v25_ur5e_by_displacement.csv
results/research_v25_ur5e_action_counts.csv
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pybullet as p


ROOT = Path(__file__).resolve().parents[1]
V24_PATH = ROOT / "experiments" / "research_v24_ur5e_workcell_transfer_OWN_REPO.py"

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

TRIALS_OUT = DATA_DIR / "research_v25_ur5e_multiseed_trials.csv"
ATTEMPTS_OUT = DATA_DIR / "research_v25_ur5e_multiseed_attempts.csv"

SUMMARY_OUT = RESULTS_DIR / "research_v25_ur5e_summary.csv"
BY_SEED_OUT = RESULTS_DIR / "research_v25_ur5e_by_seed.csv"
BY_DISP_OUT = RESULTS_DIR / "research_v25_ur5e_by_displacement.csv"
ACTION_OUT = RESULTS_DIR / "research_v25_ur5e_action_counts.csv"


def load_v24():
    if not V24_PATH.exists():
        raise FileNotFoundError(
            "V25 requires the own-repository V24 file:\n"
            f"  {V24_PATH}"
        )

    spec = importlib.util.spec_from_file_location(
        "research_v25_v24",
        V24_PATH,
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["research_v25_v24"] = mod
    spec.loader.exec_module(mod)
    return mod


def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--seeds",
        type=str,
        default="33027,34027,35027,36027,37027",
        help="Comma-separated random seeds.",
    )
    ap.add_argument(
        "--trials-per-seed",
        type=int,
        default=25,
    )

    ap.add_argument(
        "--min-displacement",
        type=float,
        default=0.05,
        help="Minimum radial target displacement in meters.",
    )
    ap.add_argument(
        "--max-displacement",
        type=float,
        default=0.14,
        help="Maximum radial target displacement in meters.",
    )

    ap.add_argument("--progress-patience", type=int, default=3)
    ap.add_argument("--progress-epsilon", type=float, default=0.001)
    ap.add_argument("--hover-height", type=float, default=0.10)
    ap.add_argument("--verify-tolerance", type=float, default=0.015)
    ap.add_argument("--path-step", type=float, default=0.008)

    ap.add_argument("--gui", action="store_true")

    return ap.parse_args()


def parse_seeds(text):
    vals = [
        int(x.strip())
        for x in str(text).split(",")
        if x.strip()
    ]
    if not vals:
        raise ValueError("At least one seed is required.")
    return vals


def wilson_ci(successes, n, z=1.96):
    if n <= 0:
        return np.nan, np.nan

    phat = successes / n
    denom = 1.0 + z * z / n
    center = (
        phat + z * z / (2.0 * n)
    ) / denom
    half = (
        z
        * math.sqrt(
            phat * (1.0 - phat) / n
            + z * z / (4.0 * n * n)
        )
        / denom
    )
    return max(0.0, center - half), min(1.0, center + half)


def exact_mcnemar_p(b, c):
    """
    Exact two-sided McNemar/binomial p-value.

    b = baseline success, V22 failure
    c = baseline failure, V22 success
    """
    n = int(b + c)
    if n == 0:
        return 1.0

    k = int(min(b, c))
    tail = sum(
        math.comb(n, i)
        for i in range(k + 1)
    ) / (2 ** n)

    return min(1.0, 2.0 * tail)


def displacement_bin(x):
    if x < 0.08:
        return "SMALL_5_TO_8_CM"
    if x < 0.11:
        return "MEDIUM_8_TO_11_CM"
    return "LARGE_11_TO_14_CM"


def displace_cell_radial(
    cell_id,
    rng,
    min_disp,
    max_disp,
):
    """
    Broader, controlled radial displacement than V24.

    The displacement magnitude is sampled uniformly from [min_disp, max_disp]
    and direction uniformly over 360 degrees.

    We reject only obviously poor tabletop positions. This preserves random
    direction while keeping the object in a useful UR5e workspace region.
    """
    old_pos, old_orn = p.getBasePositionAndOrientation(cell_id)
    old_pos = np.asarray(old_pos, dtype=float)

    for _ in range(100):
        radius = float(
            rng.uniform(min_disp, max_disp)
        )
        theta = float(
            rng.uniform(-math.pi, math.pi)
        )

        new_pos = old_pos.copy()
        new_pos[0] += radius * math.cos(theta)
        new_pos[1] += radius * math.sin(theta)

        # Conservative tabletop/workspace bounds around Cell 1.
        if (
            0.84 <= new_pos[0] <= 1.14
            and 0.04 <= new_pos[1] <= 0.36
        ):
            p.resetBasePositionAndOrientation(
                cell_id,
                new_pos.tolist(),
                old_orn,
            )
            for _ in range(12):
                p.stepSimulation()

            actual = v24.get_body_pos(cell_id)
            measured = float(
                np.linalg.norm(
                    actual[:2] - old_pos[:2]
                )
            )
            return old_pos, actual, measured, theta

    raise RuntimeError(
        "Could not sample a valid target displacement after 100 attempts."
    )


def run_matched_trial(
    seed,
    trial_in_seed,
    global_trial,
    rng,
    args,
    model,
    features,
    inv,
):
    _, table_top_z = v24.connect_world(args.gui)

    try:
        cell_id, initial_cell = v24.spawn_cell(
            table_top_z
        )
        robot = v24.spawn_robot(
            table_top_z
        )
        planner = v24.CartesianPathPlanner(
            path_step=args.path_step
        )

        _, quat = v24.get_tcp(robot)

        stale_hover = (
            initial_cell
            + np.array([
                0.0,
                0.0,
                args.hover_height,
            ])
        )

        (
            _,
            actual_cell,
            shift_m,
            shift_angle,
        ) = displace_cell_radial(
            cell_id,
            rng,
            args.min_displacement,
            args.max_displacement,
        )

        actual_hover = (
            actual_cell
            + np.array([
                0.0,
                0.0,
                args.hover_height,
            ])
        )

        attempt_rows = []

        previous_error = None
        no_progress = 0
        stale_n = 0
        baseline_success = 0
        baseline_final_error = np.nan

        # ------------------------------------------------------
        # MATCHED BASELINE: stale plan only.
        # ------------------------------------------------------
        while no_progress < args.progress_patience:
            stale_n += 1

            move = v24.execute_cartesian(
                robot,
                planner,
                stale_hover,
                quat,
            )

            err = float(
                np.linalg.norm(
                    np.asarray(move["final_tcp"])
                    - actual_hover
                )
            )

            if previous_error is None:
                improvement = np.nan
            else:
                improvement = float(
                    previous_error - err
                )

                if improvement <= args.progress_epsilon:
                    no_progress += 1
                else:
                    no_progress = 0

            baseline_success = int(
                err <= args.verify_tolerance
            )
            baseline_final_error = err

            attempt_rows.append({
                "seed": seed,
                "trial_in_seed": trial_in_seed,
                "global_trial": global_trial,
                "phase": "STALE_BASELINE",
                "attempt": stale_n,
                "action": "RETRY_STALE_PLAN",
                "target_shift_m": shift_m,
                "target_shift_angle_rad": shift_angle,
                "task_error_m": err,
                "improvement_m": improvement,
                "no_progress_count": no_progress,
            })

            previous_error = err

            if baseline_success:
                break

            if stale_n >= args.progress_patience + 3:
                break

        # ------------------------------------------------------
        # FROZEN V22 TRANSFER.
        # ------------------------------------------------------
        state = v24.feature_state(
            features,
            shift_m,
            no_progress,
        )

        action, confidence = v24.predict(
            model,
            features,
            inv,
            state,
        )

        recovery = v24.execute_recovery(
            action,
            robot,
            planner,
            quat,
            stale_hover,
            actual_hover,
        )

        v22_success = int(
            recovery["task_error_m"]
            <= args.verify_tolerance
        )

        attempt_rows.append({
            "seed": seed,
            "trial_in_seed": trial_in_seed,
            "global_trial": global_trial,
            "phase": "V22_TRANSFER",
            "attempt": 1,
            "action": action,
            "target_shift_m": shift_m,
            "target_shift_angle_rad": shift_angle,
            "task_error_m": recovery["task_error_m"],
            "improvement_m": (
                baseline_final_error
                - recovery["task_error_m"]
            ),
            "no_progress_count": no_progress,
        })

        final_tcp, _ = v24.get_tcp(robot)
        final_error = float(
            np.linalg.norm(
                final_tcp - actual_hover
            )
        )

        row = {
            "seed": seed,
            "trial_in_seed": trial_in_seed,
            "global_trial": global_trial,

            "target_shift_m": shift_m,
            "target_shift_cm": shift_m * 100.0,
            "target_shift_angle_rad": shift_angle,
            "displacement_bin": displacement_bin(shift_m),

            "baseline_stale_attempts": stale_n,
            "baseline_no_progress_count": no_progress,
            "baseline_success": baseline_success,
            "baseline_final_error_m": baseline_final_error,

            "v22_action": action,
            "v22_confidence": confidence,
            "v22_correct_action": int(
                action
                == "REPLAN_ARM_TO_OBSERVED_OBJECT"
            ),
            "v22_success": v22_success,
            "v22_final_error_m": final_error,

            "error_reduction_m": (
                baseline_final_error - final_error
            ),
        }

        print(
            f"[seed {seed} | {trial_in_seed:02d}] "
            f"shift={shift_m*100:5.1f} cm | "
            f"baseline={baseline_success} "
            f"err={baseline_final_error:.4f} | "
            f"V22={action} "
            f"conf={confidence:.3f} | "
            f"success={v22_success} "
            f"err={final_error:.4f}"
        )

        return row, attempt_rows

    finally:
        try:
            p.disconnect()
        except Exception:
            pass


def main():
    global v24

    args = parse_args()
    seeds = parse_seeds(args.seeds)

    if args.min_displacement <= 0:
        raise ValueError("--min-displacement must be > 0.")
    if args.max_displacement <= args.min_displacement:
        raise ValueError(
            "--max-displacement must be greater than --min-displacement."
        )

    v24 = load_v24()

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model, features, inv = v24.load_v22()

    trial_rows = []
    attempt_rows = []
    global_trial = 0

    for seed in seeds:
        rng = np.random.default_rng(seed)

        for trial_in_seed in range(
            1,
            args.trials_per_seed + 1,
        ):
            global_trial += 1

            row, attempts = run_matched_trial(
                seed,
                trial_in_seed,
                global_trial,
                rng,
                args,
                model,
                features,
                inv,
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

    # ==========================================================
    # Aggregate statistics
    # ==========================================================
    n = len(trials)

    baseline_successes = int(
        trials["baseline_success"].sum()
    )
    v22_successes = int(
        trials["v22_success"].sum()
    )
    correct_actions = int(
        trials["v22_correct_action"].sum()
    )

    b_lo, b_hi = wilson_ci(
        baseline_successes,
        n,
    )
    v_lo, v_hi = wilson_ci(
        v22_successes,
        n,
    )
    a_lo, a_hi = wilson_ci(
        correct_actions,
        n,
    )

    discordant_b = int(
        (
            (trials["baseline_success"] == 1)
            & (trials["v22_success"] == 0)
        ).sum()
    )
    discordant_c = int(
        (
            (trials["baseline_success"] == 0)
            & (trials["v22_success"] == 1)
        ).sum()
    )

    mcnemar_p = exact_mcnemar_p(
        discordant_b,
        discordant_c,
    )

    summary = pd.DataFrame([{
        "n_seeds": len(seeds),
        "n_trials": n,

        "min_requested_displacement_m":
            args.min_displacement,
        "max_requested_displacement_m":
            args.max_displacement,
        "mean_observed_displacement_m":
            trials["target_shift_m"].mean(),
        "min_observed_displacement_m":
            trials["target_shift_m"].min(),
        "max_observed_displacement_m":
            trials["target_shift_m"].max(),

        "baseline_success_rate":
            baseline_successes / n,
        "baseline_ci95_low":
            b_lo,
        "baseline_ci95_high":
            b_hi,

        "v22_correct_action_rate":
            correct_actions / n,
        "v22_correct_action_ci95_low":
            a_lo,
        "v22_correct_action_ci95_high":
            a_hi,

        "v22_transfer_success_rate":
            v22_successes / n,
        "v22_transfer_ci95_low":
            v_lo,
        "v22_transfer_ci95_high":
            v_hi,

        "absolute_success_improvement":
            (
                v22_successes
                - baseline_successes
            ) / n,

        "mcnemar_baseline_win_v22_fail":
            discordant_b,
        "mcnemar_baseline_fail_v22_win":
            discordant_c,
        "mcnemar_exact_two_sided_p":
            mcnemar_p,

        "mean_baseline_error_m":
            trials["baseline_final_error_m"].mean(),
        "mean_v22_error_m":
            trials["v22_final_error_m"].mean(),
        "mean_error_reduction_m":
            trials["error_reduction_m"].mean(),

        "mean_v22_confidence":
            trials["v22_confidence"].mean(),
    }])

    summary.to_csv(
        SUMMARY_OUT,
        index=False,
    )

    # ==========================================================
    # By seed
    # ==========================================================
    by_seed = (
        trials.groupby("seed")
        .agg(
            n=("global_trial", "size"),
            mean_shift_m=("target_shift_m", "mean"),
            baseline_success_rate=("baseline_success", "mean"),
            v22_correct_action_rate=("v22_correct_action", "mean"),
            v22_success_rate=("v22_success", "mean"),
            mean_baseline_error_m=("baseline_final_error_m", "mean"),
            mean_v22_error_m=("v22_final_error_m", "mean"),
            mean_v22_confidence=("v22_confidence", "mean"),
        )
        .reset_index()
    )

    by_seed.to_csv(
        BY_SEED_OUT,
        index=False,
    )

    # ==========================================================
    # By displacement magnitude
    # ==========================================================
    bin_order = [
        "SMALL_5_TO_8_CM",
        "MEDIUM_8_TO_11_CM",
        "LARGE_11_TO_14_CM",
    ]

    by_disp = (
        trials.groupby(
            "displacement_bin",
            observed=True,
        )
        .agg(
            n=("global_trial", "size"),
            mean_shift_m=("target_shift_m", "mean"),
            baseline_success_rate=("baseline_success", "mean"),
            v22_correct_action_rate=("v22_correct_action", "mean"),
            v22_success_rate=("v22_success", "mean"),
            mean_baseline_error_m=("baseline_final_error_m", "mean"),
            mean_v22_error_m=("v22_final_error_m", "mean"),
            mean_v22_confidence=("v22_confidence", "mean"),
        )
        .reset_index()
    )

    by_disp["sort_key"] = by_disp[
        "displacement_bin"
    ].map({
        k: i
        for i, k in enumerate(bin_order)
    })

    by_disp = (
        by_disp
        .sort_values("sort_key")
        .drop(columns="sort_key")
    )

    by_disp.to_csv(
        BY_DISP_OUT,
        index=False,
    )

    action_counts = (
        trials["v22_action"]
        .value_counts()
        .rename_axis("action")
        .reset_index(name="n")
    )
    action_counts["rate"] = (
        action_counts["n"] / n
    )

    action_counts.to_csv(
        ACTION_OUT,
        index=False,
    )

    # ==========================================================
    # Console report
    # ==========================================================
    print()
    print("=" * 150)
    print("V25 MULTI-SEED UR5e + ROBOTIQ CROSS-ENVIRONMENT TRANSFER SUMMARY")
    print("=" * 150)
    print(summary.to_string(index=False))

    print()
    print("BY SEED")
    print("-" * 150)
    print(by_seed.to_string(index=False))

    print()
    print("BY DISPLACEMENT MAGNITUDE")
    print("-" * 150)
    print(by_disp.to_string(index=False))

    print()
    print("V22 ACTION COUNTS")
    print("-" * 150)
    print(action_counts.to_string(index=False))

    print()
    print("INTERPRETATION GUIDE")
    print("-" * 150)
    print(
        "A strong V25 result has: "
        "(1) very low stale-plan baseline success; "
        "(2) high frozen-V22 selection of "
        "REPLAN_ARM_TO_OBSERVED_OBJECT; "
        "(3) high verified V22 recovery success across every seed; "
        "(4) stable performance from small through large displacement bins; "
        "(5) a large paired improvement over the stale baseline; and "
        "(6) low final TCP error after recovery. "
        "Because V22 is frozen and no LLM fallback is used, successful V25 "
        "trials directly measure cross-environment transfer of the distilled "
        "lightweight recovery skill."
    )

    print()
    print("Saved:")
    print(f"  {TRIALS_OUT}")
    print(f"  {ATTEMPTS_OUT}")
    print(f"  {SUMMARY_OUT}")
    print(f"  {BY_SEED_OUT}")
    print(f"  {BY_DISP_OUT}")
    print(f"  {ACTION_OUT}")


if __name__ == "__main__":
    main()
