"""
Stage 2 Experiment 09 — History-Aware Latent Recovery-State Estimation

Goal
----
Experiment 08 showed a 49-point gap between:
    oracle-order search       = 100%
    observation-only search   = 51%

The failure was almost entirely first-action ordering. Experiment 09 tests
whether short temporal history can recover the latent order WITHOUT exposing
hidden failure labels to the planner.

Design
------
We create the same compatible ordered compound-failure families used in
Experiments 07/08. For each live PyBullet episode we record a short pre-decision
history using ONLY observable feature vectors:

    h0 = baseline observation before compound-fault injection
    h1 = observation immediately after the first component cue is injected
    h2 = observation after the full compound state is present

The ordered failure labels are used ONLY as supervised training targets for the
history model; they are never passed to the history-aware planner at test time.

History features include:
    - current 18-feature state h2
    - deltas h1-h0, h2-h1, h2-h0 for all 18 features

The history model predicts the FIRST recovery action. The planner then executes
that predicted action in the live PyBullet world, re-observes the resulting
state, and uses the Stage 2 value model for the second action.

Held-out split
--------------
Split by matched seed/trial within each ordered pair:
    70% train
    30% test

Compared conditions
-------------------
1. oracle_order_search
2. history_aware_search
3. observation_only_search
4. myopic_value_greedy

Important scope
---------------
This remains a controlled simulator study. The history-aware model is trained
on the same family of compound mechanisms and is evaluated on held-out matched
episodes, not unseen failure types.

Smoke run:
    py experiments\\09_history_aware_search.py

Full run:
    py experiments\\09_history_aware_search.py --trials-per-pair 20
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
EXP07_PATH = ROOT / "experiments" / "07_live_compound_execution.py"
EXP08_PATH = ROOT / "experiments" / "08_oracle_order_ablation.py"

STAGE1_ROOT = ROOT.parent / "pybullet_failure_recover_mir250_ur5"

MODEL_PATH = MODELS / "stage2_history_order_model_exp09.joblib"

SELECTORS = [
    "oracle_order_search",
    "history_aware_search",
    "observation_only_search",
    "myopic_value_greedy",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--trials-per-pair", type=int, default=4)
    p.add_argument("--train-fraction", type=float, default=0.70)
    p.add_argument("--seed", type=int, default=109027)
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
            "PyBullet unavailable and Stage 1 Python was not found:\n"
            f"  {py}"
        )

    if os.environ.get("STAGE2_EXP09_REEXEC") == "1":
        raise RuntimeError(
            "Re-executed under Stage 1 Python but PyBullet still cannot import."
        )

    print(
        "PyBullet is not installed in the Stage 2 venv. "
        "Re-running Experiment 09 with the frozen Stage 1 venv:"
    )
    print(f"  {py}")
    print()

    env = os.environ.copy()
    env["STAGE2_EXP09_REEXEC"] = "1"

    completed = subprocess.run(
        [str(py), str(Path(__file__).resolve()), *sys.argv[1:]],
        cwd=str(ROOT),
        env=env,
    )

    raise SystemExit(completed.returncode)


def load_script(path, module_name):
    if not path.exists():
        raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(
        module_name,
        path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def observe_baseline(exp07, mod, ctx, features, args):
    state = {
        "active_failures": [],
        "physical_shift_m": 0.0,
        "actual_hover": np.asarray(
            ctx["planned_hover"],
            dtype=float,
        ),
        "displacement_kind": None,
    }

    return exp07.observe_state(
        mod,
        ctx,
        state,
        features,
        args,
    )


def inject_single_cue(exp07, mod, ctx, failure, rng, args):
    """
    Build a one-component observable cue in the same live world.
    This is used ONLY to generate history h1 before the full compound state h2.
    """
    if failure == "POST_GRASP_OBJECT_LOSS":
        acquire = mod.v24.execute_cartesian(
            ctx["robot"],
            ctx["planner"],
            ctx["planned_hover"],
            ctx["quat"],
        )

        acquire_error = float(
            np.linalg.norm(
                np.asarray(acquire["final_tcp"], dtype=float)
                - np.asarray(ctx["planned_hover"], dtype=float)
            )
        )

        if acquire_error > args.verify_tolerance:
            raise RuntimeError(
                f"Pre-slip acquisition failed: {acquire_error:.6f}"
            )

        dropped, shift = mod.sample_post_grasp_loss(
            ctx["cell_id"],
            rng,
            args,
        )

        return {
            "active_failures": [failure],
            "physical_shift_m": float(shift),
            "actual_hover": (
                np.asarray(dropped, dtype=float)
                + np.array([0.0, 0.0, args.hover_height])
            ),
            "displacement_kind": failure,
        }

    if failure == "POST_PLAN_TARGET_DISPLACEMENT":
        actual_cell, shift = mod.sample_target_displacement(
            ctx["cell_id"],
            rng,
            args,
        )

        return {
            "active_failures": [failure],
            "physical_shift_m": float(shift),
            "actual_hover": (
                np.asarray(actual_cell, dtype=float)
                + np.array([0.0, 0.0, args.hover_height])
            ),
            "displacement_kind": failure,
        }

    return {
        "active_failures": [failure],
        "physical_shift_m": 0.0,
        "actual_hover": np.asarray(
            ctx["planned_hover"],
            dtype=float,
        ),
        "displacement_kind": None,
    }


def extend_to_compound(
    exp07,
    mod,
    ctx,
    first_state,
    second_failure,
    rng,
    args,
):
    """
    Extend an h1 single-failure state to a two-failure h2 state without
    resetting the PyBullet world.
    """
    active = list(first_state["active_failures"])
    active.append(second_failure)

    result = {
        "active_failures": active,
        "physical_shift_m": float(first_state["physical_shift_m"]),
        "actual_hover": np.asarray(
            first_state["actual_hover"],
            dtype=float,
        ),
        "displacement_kind": first_state["displacement_kind"],
    }

    if second_failure == "POST_GRASP_OBJECT_LOSS":
        if result["displacement_kind"] is not None:
            raise RuntimeError(
                "Incompatible displacement-family compound reached unexpectedly."
            )

        acquire = mod.v24.execute_cartesian(
            ctx["robot"],
            ctx["planner"],
            ctx["planned_hover"],
            ctx["quat"],
        )

        acquire_error = float(
            np.linalg.norm(
                np.asarray(acquire["final_tcp"], dtype=float)
                - np.asarray(ctx["planned_hover"], dtype=float)
            )
        )

        if acquire_error > args.verify_tolerance:
            raise RuntimeError(
                f"Pre-slip acquisition failed: {acquire_error:.6f}"
            )

        dropped, shift = mod.sample_post_grasp_loss(
            ctx["cell_id"],
            rng,
            args,
        )

        result["physical_shift_m"] = float(shift)
        result["actual_hover"] = (
            np.asarray(dropped, dtype=float)
            + np.array([0.0, 0.0, args.hover_height])
        )
        result["displacement_kind"] = second_failure

    elif second_failure == "POST_PLAN_TARGET_DISPLACEMENT":
        if result["displacement_kind"] is not None:
            raise RuntimeError(
                "Incompatible displacement-family compound reached unexpectedly."
            )

        actual_cell, shift = mod.sample_target_displacement(
            ctx["cell_id"],
            rng,
            args,
        )

        result["physical_shift_m"] = float(shift)
        result["actual_hover"] = (
            np.asarray(actual_cell, dtype=float)
            + np.array([0.0, 0.0, args.hover_height])
        )
        result["displacement_kind"] = second_failure

    return result


def history_vector(h0, h1, h2, features):
    out = {}

    for f in features:
        a = float(h0[f])
        b = float(h1[f])
        c = float(h2[f])

        out[f"cur__{f}"] = c
        out[f"d10__{f}"] = b - a
        out[f"d21__{f}"] = c - b
        out[f"d20__{f}"] = c - a

    return out


def generate_history_dataset(
    exp07,
    mod,
    args,
    features,
    trials_per_pair,
    seed,
):
    pairs = exp07.compatible_ordered_pairs()
    rows = []

    for pair_index, pair in enumerate(pairs):
        for trial in range(trials_per_pair):
            episode_seed = (
                seed
                + pair_index * 10000
                + trial
            )

            exp07.safe_disconnect()

            try:
                rng = np.random.default_rng(
                    episode_seed
                )

                ctx = mod.setup_episode(args)

                h0 = observe_baseline(
                    exp07,
                    mod,
                    ctx,
                    features,
                    args,
                )

                first_state = inject_single_cue(
                    exp07,
                    mod,
                    ctx,
                    pair[0],
                    rng,
                    args,
                )

                h1 = exp07.observe_state(
                    mod,
                    ctx,
                    first_state,
                    features,
                    args,
                )

                compound_state = extend_to_compound(
                    exp07,
                    mod,
                    ctx,
                    first_state,
                    pair[1],
                    rng,
                    args,
                )

                h2 = exp07.observe_state(
                    mod,
                    ctx,
                    compound_state,
                    features,
                    args,
                )

                rows.append(
                    {
                        "run_ok": 1,
                        "error": "",
                        "ordered_pair": (
                            f"{pair[0]} -> {pair[1]}"
                        ),
                        "failure1": pair[0],
                        "failure2": pair[1],
                        "target_first_action": (
                            exp07.FAILURE_TO_ACTION[
                                pair[0]
                            ]
                        ),
                        "trial": trial,
                        "matched_seed": episode_seed,
                        **history_vector(
                            h0,
                            h1,
                            h2,
                            features,
                        ),
                    }
                )

            except Exception as exc:
                rows.append(
                    {
                        "run_ok": 0,
                        "error": (
                            f"{type(exc).__name__}: {exc}"
                        ),
                        "ordered_pair": (
                            f"{pair[0]} -> {pair[1]}"
                        ),
                        "failure1": pair[0],
                        "failure2": pair[1],
                        "target_first_action": (
                            exp07.FAILURE_TO_ACTION[
                                pair[0]
                            ]
                        ),
                        "trial": trial,
                        "matched_seed": episode_seed,
                    }
                )

            finally:
                exp07.safe_disconnect()

    return pd.DataFrame(rows)


def split_history(df, train_fraction, seed):
    rng = np.random.default_rng(seed)
    split_rows = []

    for pair, g in df.groupby(
        "ordered_pair",
        sort=True,
    ):
        ids = g.index.tolist()
        rng.shuffle(ids)

        if len(ids) < 2:
            raise RuntimeError(
                f"Need at least 2 rows for {pair}"
            )

        n_train = int(
            round(len(ids) * train_fraction)
        )
        n_train = max(
            1,
            min(len(ids) - 1, n_train),
        )

        train_ids = set(ids[:n_train])

        for idx in ids:
            split_rows.append(
                {
                    "row_index": idx,
                    "split": (
                        "train"
                        if idx in train_ids
                        else "test"
                    ),
                }
            )

    split = pd.DataFrame(split_rows)

    out = df.copy()
    out["split"] = ""
    for _, row in split.iterrows():
        out.loc[
            int(row["row_index"]),
            "split",
        ] = row["split"]

    return out


def train_history_model(train_df, feature_cols):
    from sklearn.ensemble import RandomForestClassifier

    X = train_df[feature_cols]
    y = train_df["target_first_action"].astype(str)

    clf = RandomForestClassifier(
        n_estimators=500,
        max_depth=12,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=109027,
        n_jobs=-1,
    )

    clf.fit(X, y)

    return clf


def run_test_episode(
    exp07,
    exp08,
    mod,
    args,
    pair,
    seed,
    selector,
    history_model,
    hist_feature_cols,
    value_pipeline,
    features,
):
    exp07.safe_disconnect()

    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    try:
        ctx = mod.setup_episode(args)

        h0 = observe_baseline(
            exp07,
            mod,
            ctx,
            features,
            args,
        )

        first_state = inject_single_cue(
            exp07,
            mod,
            ctx,
            pair[0],
            rng,
            args,
        )

        h1 = exp07.observe_state(
            mod,
            ctx,
            first_state,
            features,
            args,
        )

        episode_state = extend_to_compound(
            exp07,
            mod,
            ctx,
            first_state,
            pair[1],
            rng,
            args,
        )

        h2 = exp07.observe_state(
            mod,
            ctx,
            episode_state,
            features,
            args,
        )

        if selector == "oracle_order_search":
            planned = exp07.search_depth2(
                mod,
                value_pipeline,
                episode_state,
                h2,
                features,
                args,
            )

        elif selector == "history_aware_search":
            hv = history_vector(
                h0,
                h1,
                h2,
                features,
            )

            X = pd.DataFrame(
                [[hv[c] for c in hist_feature_cols]],
                columns=hist_feature_cols,
            )

            first_action = str(
                history_model.predict(X)[0]
            )

            # After executing action 1, use the value model on the freshly
            # observed remaining state for action 2.
            planned = [first_action, None]

        elif selector == "observation_only_search":
            planned, _ = (
                exp08.observation_only_plan(
                    exp07,
                    value_pipeline,
                    h2,
                    features,
                )
            )

        elif selector == "myopic_value_greedy":
            planned = None

        else:
            raise RuntimeError(
                f"Unknown selector: {selector}"
            )

        actions = []
        clears = []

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

            elif (
                selector == "history_aware_search"
                and step == 2
            ):
                action = exp07.value_greedy_action(
                    value_pipeline,
                    state,
                    features,
                )

            else:
                action = planned[step - 1]

            result = exp07.execute_credited_action(
                mod,
                ctx,
                episode_state,
                action,
                args,
            )

            actions.append(action)
            clears.append(
                int(result["fault_cleared"])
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
            "expected_action1": (
                exp07.FAILURE_TO_ACTION[pair[0]]
            ),
            "expected_action2": (
                exp07.FAILURE_TO_ACTION[pair[1]]
            ),
            "selected_action1": actions[0],
            "selected_action2": actions[1],
            "step1_clear": clears[0],
            "step2_clear": clears[1],
            "live_compound_success": success,
            "runtime_s": time.perf_counter() - t0,
        }

    except Exception as exc:
        return {
            "run_ok": 0,
            "error": (
                f"{type(exc).__name__}: {exc}"
            ),
            "selector": selector,
            "failure1": pair[0],
            "failure2": pair[1],
            "expected_action1": (
                exp07.FAILURE_TO_ACTION[pair[0]]
            ),
            "expected_action2": (
                exp07.FAILURE_TO_ACTION[pair[1]]
            ),
            "selected_action1": "",
            "selected_action2": "",
            "step1_clear": np.nan,
            "step2_clear": np.nan,
            "live_compound_success": np.nan,
            "runtime_s": (
                time.perf_counter() - t0
            ),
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

    if not 0 < cli.train_fraction < 1:
        raise ValueError(
            "--train-fraction must be between 0 and 1"
        )

    ensure_stage1_python()

    RESULTS.mkdir(
        parents=True,
        exist_ok=True,
    )
    MODELS.mkdir(
        parents=True,
        exist_ok=True,
    )

    exp07 = load_script(
        EXP07_PATH,
        "exp07_for_exp09",
    )
    exp08 = load_script(
        EXP08_PATH,
        "exp08_for_exp09",
    )

    mod = exp07.load_stage1_module()
    args = exp07.stage1_args(
        mod,
        cli.gui,
    )

    (
        value_pipeline,
        features,
        _xgb,
        _inv,
    ) = exp07.load_models()

    print("=" * 140)
    print("STAGE 2 — EXPERIMENT 09: HISTORY-AWARE LATENT RECOVERY-STATE ESTIMATION")
    print("=" * 140)
    print(f"Trials per ordered pair: {cli.trials_per_pair}")
    print(f"Train fraction:          {cli.train_fraction:.2f}")
    print(f"Compatible pair families:{len(exp07.compatible_ordered_pairs())}")
    print()

    history = generate_history_dataset(
        exp07=exp07,
        mod=mod,
        args=args,
        features=features,
        trials_per_pair=cli.trials_per_pair,
        seed=cli.seed,
    )

    history_path = (
        RESULTS
        / "experiment09_history_dataset.csv"
    )
    history.to_csv(
        history_path,
        index=False,
    )

    errors = history.loc[
        history["run_ok"].eq(0)
    ]

    print(
        f"History-generation backend errors: "
        f"{len(errors)}/{len(history)}"
    )

    if len(errors):
        print(
            errors[
                [
                    "ordered_pair",
                    "trial",
                    "error",
                ]
            ]
            .head(20)
            .to_string(index=False)
        )
        print(
            "Stopping before training because history data are incomplete."
        )
        return

    history = split_history(
        history,
        cli.train_fraction,
        cli.seed,
    )

    hist_feature_cols = [
        c
        for c in history.columns
        if c.startswith(
            (
                "cur__",
                "d10__",
                "d21__",
                "d20__",
            )
        )
    ]

    train_df = history.loc[
        history["split"].eq("train")
    ].copy()

    test_df = history.loc[
        history["split"].eq("test")
    ].copy()

    model = train_history_model(
        train_df,
        hist_feature_cols,
    )

    joblib.dump(
        {
            "model": model,
            "history_features": hist_feature_cols,
            "base_features": features,
            "target": "first recovery action",
        },
        MODEL_PATH,
    )

    test_pred = model.predict(
        test_df[hist_feature_cols]
    )

    history_acc = float(
        np.mean(
            test_pred
            == test_df[
                "target_first_action"
            ].astype(str).to_numpy()
        )
    )

    print(
        f"History-model held-out first-action accuracy: "
        f"{history_acc:.3f} "
        f"({int(np.sum(test_pred == test_df['target_first_action'].astype(str).to_numpy()))}/{len(test_df)})"
    )

    # Live matched test episodes: use only held-out rows/seeds.
    records = []

    for _, row in test_df.iterrows():
        pair = (
            str(row["failure1"]),
            str(row["failure2"]),
        )

        seed = int(row["matched_seed"])

        for selector in SELECTORS:
            result = run_test_episode(
                exp07=exp07,
                exp08=exp08,
                mod=mod,
                args=args,
                pair=pair,
                seed=seed,
                selector=selector,
                history_model=model,
                hist_feature_cols=hist_feature_cols,
                value_pipeline=value_pipeline,
                features=features,
            )

            result["trial"] = int(
                row["trial"]
            )
            result["matched_seed"] = seed
            records.append(result)

    episodes = pd.DataFrame(records)
    summary = summarize(episodes)

    episodes_path = (
        RESULTS
        / "experiment09_live_history_episodes.csv"
    )
    summary_path = (
        RESULTS
        / "experiment09_live_history_summary.csv"
    )
    errors_path = (
        RESULTS
        / "experiment09_live_history_errors.csv"
    )

    episodes.to_csv(
        episodes_path,
        index=False,
    )
    summary.to_csv(
        summary_path,
        index=False,
    )

    live_errors = episodes.loc[
        episodes["run_ok"].eq(0)
    ].copy()
    live_errors.to_csv(
        errors_path,
        index=False,
    )

    print()
    print("=" * 140)
    print("EXPERIMENT 09 LIVE HISTORY-AWARE SUMMARY")
    print("=" * 140)

    overall = summary.loc[
        summary["ordered_pair"].eq(
            "OVERALL"
        )
    ].copy()

    order = {
        name: i
        for i, name in enumerate(SELECTORS)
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
    print(
        f"Live backend errors: "
        f"{len(live_errors)}/{len(episodes)}"
    )

    print()
    print("HISTORY-AWARE SEARCH BY ORDERED PAIR")

    hpair = summary.loc[
        summary["selector"].eq(
            "history_aware_search"
        )
        & summary["ordered_pair"].ne(
            "OVERALL"
        )
    ]

    print(
        hpair[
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
        history_path,
        MODEL_PATH,
        episodes_path,
        errors_path,
        summary_path,
    ]:
        print(f"  {path}")

    print()
    print(
        "Interpretation: the history model is supervised on first-action order "
        "using only observable temporal feature changes. Test-time "
        "history_aware_search receives no hidden failure labels. Any recovered "
        "fraction of the Experiment 08 oracle gap is attributable to temporal "
        "state information, not oracle order access."
    )


if __name__ == "__main__":
    main()
