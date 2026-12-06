"""
Stage 2 Experiment 08 — Oracle-Order Ablation for Live Compound Recovery

Why this experiment matters
---------------------------
Experiment 07 achieved 100% live compound success with transition-aware search,
but that planner was explicitly given the ordered active-failure list. That is
useful for testing planning mechanics, yet it is privileged information.

Experiment 08 asks a harder question:

    Can search still recover the correct two-step sequence when it sees ONLY
    the 18-feature observation, not the hidden ordered failure labels?

We compare:
    1. oracle_order_search
       Same order-aware transition search used in Experiment 07.

    2. observation_only_search
       Receives only the observed 18-feature state. It uses a transparent
       action-effect model over observable cues and searches all 16 depth-2
       action sequences. It is NOT told failure_family or failure order.

    3. myopic_value_greedy
       Stage 2 value model with no search.

Scientific purpose
------------------
This is an information ablation. If observation-only search falls below
oracle-order search, the result identifies a real limitation: the present state
representation may encode WHICH faults are active without encoding WHICH one
must be resolved first.

That finding would directly motivate Stage 3/history-aware state estimation,
rather than hiding the limitation behind an oracle transition state.

Smoke test:
    py experiments\\08_oracle_order_ablation.py

Full run:
    py experiments\\08_oracle_order_ablation.py --trials-per-pair 10
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
EXP07_PATH = ROOT / "experiments" / "07_live_compound_execution.py"

STAGE1_ROOT = ROOT.parent / "pybullet_failure_recover_mir250_ur5"

CANDIDATE_ACTIONS = [
    "RETRY_MOTION",
    "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "RETRY_ARM_IK",
    "REACQUIRE_OBJECT",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--trials-per-pair", type=int, default=1)
    p.add_argument("--seed", type=int, default=98027)
    p.add_argument("--gui", action="store_true")
    return p.parse_args()


def ensure_stage1_python():
    try:
        import pybullet  # noqa: F401
        return
    except Exception:
        pass

    py = STAGE1_ROOT / ".venv" / "Scripts" / "python.exe"

    if not py.exists():
        raise RuntimeError(
            "PyBullet is unavailable and Stage 1 Python was not found:\n"
            f"  {py}"
        )

    if os.environ.get("STAGE2_EXP08_REEXEC") == "1":
        raise RuntimeError(
            "Re-executed under Stage 1 Python but PyBullet still cannot import."
        )

    print(
        "PyBullet is not installed in the Stage 2 venv. "
        "Re-running Experiment 08 with the frozen Stage 1 venv:"
    )
    print(f"  {py}")
    print()

    env = os.environ.copy()
    env["STAGE2_EXP08_REEXEC"] = "1"

    completed = subprocess.run(
        [str(py), str(Path(__file__).resolve()), *sys.argv[1:]],
        cwd=str(ROOT),
        env=env,
    )

    raise SystemExit(completed.returncode)


def load_exp07():
    if not EXP07_PATH.exists():
        raise FileNotFoundError(
            "Experiment 07 script is required:\n"
            f"  {EXP07_PATH}"
        )

    spec = importlib.util.spec_from_file_location(
        "exp07_live_compound",
        EXP07_PATH,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError("Could not import Experiment 07.")

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get(state, name, default=0.0):
    try:
        return float(state.get(name, default))
    except Exception:
        return float(default)


def observable_failure_score(state):
    """
    Residual observable-fault score. Zero means no recognized unresolved cue.

    This is intentionally transparent and uses only the Stage 1 feature state.
    It does NOT inspect hidden failure labels.
    """
    jam = max(
        _get(state, "repeated_no_progress_flag"),
        min(1.0, _get(state, "no_progress_count") / 3.0),
    )

    ik = min(
        1.0,
        max(0.0, _get(state, "ik_failed")),
    )

    shift = min(
        1.0,
        max(
            0.0,
            _get(state, "estimated_shift_m_filled") / 0.04,
        ),
    )

    change = min(
        1.0,
        max(
            0.0,
            _get(state, "state_change_magnitude") / 0.04,
        ),
    )

    # A displacement-family cue is counted once.
    displacement = max(shift, change)

    return float(jam + ik + displacement)


def apply_observation_action(state, action):
    """
    Observation-only action-effect model.

    It changes only cues that the selected recovery should resolve. It has no
    access to the hidden ordered failure list.
    """
    s = dict(state)

    if action == "RETRY_MOTION":
        if "no_progress_count" in s:
            s["no_progress_count"] = 0.0
        if "repeated_no_progress_flag" in s:
            s["repeated_no_progress_flag"] = 0.0
        if "same_action_count" in s:
            s["same_action_count"] = 0.0

    elif action == "RETRY_ARM_IK":
        if "ik_failed" in s:
            s["ik_failed"] = 0.0

    elif action == "REPLAN_ARM_TO_OBSERVED_OBJECT":
        # Stale-target displacement in Stage 1 has shift evidence but does not
        # use the high post-grasp state-change signature.
        post_grasp_like = (
            _get(s, "state_change_magnitude") > 0.01
            or _get(s, "last_action_changed_state") > 0.5
        )

        if not post_grasp_like:
            if "estimated_shift_m_filled" in s:
                s["estimated_shift_m_filled"] = 0.0

    elif action == "REACQUIRE_OBJECT":
        # Post-grasp loss is distinguished using the existing history/state
        # change features, not a hidden grasp_lost flag.
        post_grasp_like = (
            _get(s, "state_change_magnitude") > 0.01
            or _get(s, "last_action_changed_state") > 0.5
        )

        if post_grasp_like:
            if "estimated_shift_m_filled" in s:
                s["estimated_shift_m_filled"] = 0.0
            if "state_change_magnitude" in s:
                s["state_change_magnitude"] = 0.0

    return s


def observation_only_plan(
    exp07,
    pipeline,
    root_state,
    features,
):
    """
    Search all 16 sequences using only observed state.

    Objective:
      1. minimize residual observable failure score after two actions
      2. maximize learned value heuristic

    No failure labels and no failure order are supplied.
    """
    eps = 1e-12
    root_values = exp07.value_probs(
        pipeline,
        root_state,
        features,
    )

    candidates = []

    for a1 in CANDIDATE_ACTIONS:
        s1 = apply_observation_action(
            root_state,
            a1,
        )

        second_values = exp07.value_probs(
            pipeline,
            s1,
            features,
        )

        for a2 in CANDIDATE_ACTIONS:
            s2 = apply_observation_action(
                s1,
                a2,
            )

            residual = observable_failure_score(
                s2
            )

            heuristic = (
                math.log(max(root_values[a1], eps))
                + math.log(max(second_values[a2], eps))
            )

            candidates.append(
                {
                    "action1": a1,
                    "action2": a2,
                    "residual_score": float(residual),
                    "heuristic_log_value": float(heuristic),
                }
            )

    candidates.sort(
        key=lambda r: (
            r["residual_score"],
            -r["heuristic_log_value"],
            r["action1"],
            r["action2"],
        )
    )

    best = candidates[0]

    return [
        best["action1"],
        best["action2"],
    ], candidates


def run_one(
    exp07,
    mod,
    args,
    pair,
    seed,
    selector,
    value_pipeline,
    features,
):
    exp07.safe_disconnect()

    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    try:
        ctx = mod.setup_episode(args)

        episode_state = exp07.inject_compound_faults(
            mod,
            ctx,
            pair,
            rng,
            args,
        )

        root_state = exp07.observe_state(
            mod,
            ctx,
            episode_state,
            features,
            args,
        )

        if selector == "oracle_order_search":
            actions = exp07.search_depth2(
                mod,
                value_pipeline,
                episode_state,
                root_state,
                features,
                args,
            )

        elif selector == "observation_only_search":
            actions, _ = observation_only_plan(
                exp07,
                value_pipeline,
                root_state,
                features,
            )

        elif selector == "myopic_value_greedy":
            actions = None

        else:
            raise RuntimeError(
                f"Unknown selector: {selector}"
            )

        rows = []

        for step in [1, 2]:
            state = exp07.observe_state(
                mod,
                ctx,
                episode_state,
                features,
                args,
            )

            if selector == "myopic_value_greedy":
                action = exp07.value_greedy_action(
                    value_pipeline,
                    state,
                    features,
                )
            else:
                action = actions[step - 1]

            before = "|".join(
                episode_state["active_failures"]
            )

            result = exp07.execute_credited_action(
                mod,
                ctx,
                episode_state,
                action,
                args,
            )

            after = "|".join(
                episode_state["active_failures"]
            )

            rows.append(
                {
                    "step": step,
                    "selected_action": action,
                    "active_before": before,
                    "active_after": after,
                    **result,
                }
            )

        success = int(
            len(
                episode_state["active_failures"]
            ) == 0
        )

        return {
            "run_ok": 1,
            "error": "",
            "selector": selector,
            "failure1": pair[0],
            "failure2": pair[1],
            "expected_action1": exp07.FAILURE_TO_ACTION[pair[0]],
            "expected_action2": exp07.FAILURE_TO_ACTION[pair[1]],
            "selected_action1": rows[0]["selected_action"],
            "selected_action2": rows[1]["selected_action"],
            "step1_clear": rows[0]["fault_cleared"],
            "step2_clear": rows[1]["fault_cleared"],
            "live_compound_success": success,
            "runtime_s": time.perf_counter() - t0,
        }

    except Exception as exc:
        return {
            "run_ok": 0,
            "error": f"{type(exc).__name__}: {exc}",
            "selector": selector,
            "failure1": pair[0],
            "failure2": pair[1],
            "expected_action1": exp07.FAILURE_TO_ACTION[pair[0]],
            "expected_action2": exp07.FAILURE_TO_ACTION[pair[1]],
            "selected_action1": "",
            "selected_action2": "",
            "step1_clear": np.nan,
            "step2_clear": np.nan,
            "live_compound_success": np.nan,
            "runtime_s": time.perf_counter() - t0,
        }

    finally:
        exp07.safe_disconnect()


def summarize(df):
    good = df.loc[
        df["run_ok"].eq(1)
    ].copy()

    overall = (
        good.groupby("selector")
        .agg(
            n=("live_compound_success", "size"),
            live_compound_success=(
                "live_compound_success",
                "mean",
            ),
            step1_clear_rate=(
                "step1_clear",
                "mean",
            ),
            step2_clear_rate=(
                "step2_clear",
                "mean",
            ),
            mean_runtime_s=(
                "runtime_s",
                "mean",
            ),
        )
        .reset_index()
    )

    overall.insert(
        1,
        "ordered_pair",
        "OVERALL",
    )

    good["ordered_pair"] = (
        good["failure1"]
        + " -> "
        + good["failure2"]
    )

    pair = (
        good.groupby(
            ["selector", "ordered_pair"],
            sort=True,
        )
        .agg(
            n=("live_compound_success", "size"),
            live_compound_success=(
                "live_compound_success",
                "mean",
            ),
            step1_clear_rate=(
                "step1_clear",
                "mean",
            ),
            step2_clear_rate=(
                "step2_clear",
                "mean",
            ),
            mean_runtime_s=(
                "runtime_s",
                "mean",
            ),
        )
        .reset_index()
    )

    return pd.concat(
        [overall, pair],
        ignore_index=True,
    )


def main():
    cli = parse_args()

    ensure_stage1_python()
    RESULTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    exp07 = load_exp07()
    mod = exp07.load_stage1_module()
    args = exp07.stage1_args(
        mod,
        cli.gui,
    )

    (
        value_pipeline,
        features,
        _xgb_model,
        _inv,
    ) = exp07.load_models()

    pairs = exp07.compatible_ordered_pairs()

    selectors = [
        "oracle_order_search",
        "observation_only_search",
        "myopic_value_greedy",
    ]

    print("=" * 136)
    print("STAGE 2 — EXPERIMENT 08: ORACLE-ORDER ABLATION")
    print("=" * 136)
    print(f"Compatible ordered pair families: {len(pairs)}")
    print(f"Trials per ordered pair:          {cli.trials_per_pair}")
    print(f"Selectors:                        {len(selectors)}")
    print(
        f"Total live PyBullet episodes:     "
        f"{len(pairs) * cli.trials_per_pair * len(selectors)}"
    )
    print()

    records = []

    for pair_index, pair in enumerate(pairs):
        print("-" * 136)
        print(f"{pair[0]} -> {pair[1]}")

        for trial in range(
            cli.trials_per_pair
        ):
            seed = (
                cli.seed
                + pair_index * 10000
                + trial
            )

            for selector in selectors:
                row = run_one(
                    exp07=exp07,
                    mod=mod,
                    args=args,
                    pair=pair,
                    seed=seed,
                    selector=selector,
                    value_pipeline=value_pipeline,
                    features=features,
                )

                row["trial"] = trial
                row["matched_seed"] = seed
                records.append(row)

                print(
                    f"  trial={trial:02d} seed={seed} "
                    f"{selector:25s} "
                    f"a1={row['selected_action1']:31s} "
                    f"a2={row['selected_action2']:31s} "
                    f"success={row['live_compound_success']} "
                    f"{'OK' if row['run_ok'] else 'ERROR'}"
                )

    df = pd.DataFrame(records)
    summary = summarize(df)

    episodes_path = (
        RESULTS
        / "experiment08_oracle_ablation_episodes.csv"
    )
    errors_path = (
        RESULTS
        / "experiment08_oracle_ablation_errors.csv"
    )
    summary_path = (
        RESULTS
        / "experiment08_oracle_ablation_summary.csv"
    )

    df.to_csv(
        episodes_path,
        index=False,
    )

    errors = df.loc[
        df["run_ok"].eq(0)
    ].copy()

    errors.to_csv(
        errors_path,
        index=False,
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    print()
    print("=" * 136)
    print("EXPERIMENT 08 ORACLE-ORDER ABLATION SUMMARY")
    print("=" * 136)

    overall = summary.loc[
        summary["ordered_pair"].eq("OVERALL")
    ].copy()

    order = {
        name: i
        for i, name in enumerate(selectors)
    }

    overall["_order"] = overall[
        "selector"
    ].map(order)

    overall = (
        overall.sort_values(
            ["_order", "selector"]
        )
        .drop(columns="_order")
    )

    print(overall.to_string(index=False))

    print()
    print(f"Backend errors: {len(errors)}/{len(df)}")

    print()
    print("OBSERVATION-ONLY SEARCH BY ORDERED PAIR")
    obs_pair = summary.loc[
        summary["selector"].eq(
            "observation_only_search"
        )
        & summary["ordered_pair"].ne("OVERALL")
    ]

    print(
        obs_pair[
            [
                "ordered_pair",
                "n",
                "live_compound_success",
                "step1_clear_rate",
                "step2_clear_rate",
            ]
        ].to_string(index=False)
    )

    print()
    print("Saved:")
    for path in [
        episodes_path,
        errors_path,
        summary_path,
    ]:
        print(f"  {path}")

    print()
    print(
        "Interpretation: oracle_order_search is an upper-bound planning "
        "condition because it knows the ordered latent fault state. "
        "observation_only_search receives only the existing 18-feature "
        "observation. A performance gap therefore measures missing state/order "
        "information, not simply a weaker search algorithm."
    )


if __name__ == "__main__":
    main()
