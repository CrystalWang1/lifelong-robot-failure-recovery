"""
Stage 2 Experiment 15B v3 — Rollout-Aware Transition Adaptation

Uses the successfully completed Experiment 15A v2 as infrastructure.

Question:
Does adapting ONLY the transition model to its own recursive prediction
distribution improve depth-3 recovery?

Frozen:
- value model (Exp10)
- adapted burden model (Exp15A)
- history representation
- depth-3 search objective

Adapted:
- transition model only

Run:
    py experiments\\15B_rollout_aware_transition_adaptation_v3.py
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

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

BASE15A_PATH = ROOT / "experiments" / "15A_burden_horizon_adaptation_v2.py"
EXP07_PATH = ROOT / "experiments" / "07_live_compound_execution.py"
EXP09_PATH = ROOT / "experiments" / "09_history_aware_search.py"

STAGE1_ROOT = ROOT.parent / "pybullet_failure_recover_mir250_ur5"

EXP12_TRANSITIONS = DATA / "experiment12_verified_transition_tuples.csv"
OUT_MODEL = MODELS / "stage2_rollout_adapted_transition_exp15B.joblib"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train-trials-per-triple", type=int, default=5)
    p.add_argument("--test-trials-per-triple", type=int, default=5)
    p.add_argument("--train-seed", type=int, default=450027)
    p.add_argument("--test-seed", type=int, default=130027)
    p.add_argument("--model-seed", type=int, default=150127)
    p.add_argument("--gui", action="store_true")
    return p.parse_args()


def ensure_pybullet():
    try:
        import pybullet  # noqa: F401
        return
    except Exception:
        pass

    py = STAGE1_ROOT / ".venv" / "Scripts" / "python.exe"

    if not py.exists():
        raise RuntimeError(f"Stage1 Python missing: {py}")

    if os.environ.get("EXP15B_REEXEC") == "1":
        raise RuntimeError("PyBullet unavailable after re-exec.")

    env = os.environ.copy()
    env["EXP15B_REEXEC"] = "1"

    print(f"Re-running under Stage1 Python:\n  {py}\n")

    r = subprocess.run(
        [str(py), str(Path(__file__).resolve()), *sys.argv[1:]],
        cwd=str(ROOT),
        env=env,
    )
    raise SystemExit(r.returncode)


def load_module(path, name):
    if not path.exists():
        raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def get_exp12_rows(M):
    if not EXP12_TRANSITIONS.exists():
        raise FileNotFoundError(EXP12_TRANSITIONS)

    df = pd.read_csv(EXP12_TRANSITIONS)

    if "run_ok" in df.columns:
        df = df[df["run_ok"].eq(1)].copy()

    ctx_cols = M["transition_ctx_cols"]
    state_cols = M["transition_state_cols"]
    next_cols = [f"sp__{f}" for f in M["features"]]

    required = ctx_cols + state_cols + ["action"] + next_cols
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise RuntimeError(
            "Experiment12 transition data missing columns: "
            + ", ".join(missing)
        )

    out = df[required].copy()
    out.insert(0, "source", "exp12_verified")

    return out, next_cols


def make_row(
    M,
    next_cols,
    source,
    context,
    input_state,
    action,
    target_state,
    meta,
):
    row = {"source": source, **meta}

    for c in M["transition_ctx_cols"]:
        key = c[5:] if c.startswith("ctx__") else c
        row[c] = float(context[key])

    for c in M["transition_state_cols"]:
        key = c[3:] if c.startswith("s__") else c
        row[c] = float(input_state[key])

    row["action"] = action

    for c in next_cols:
        key = c[4:] if c.startswith("sp__") else c
        row[c] = float(target_state[key])

    return row


def collect_adaptation_rows(
    base,
    e07,
    e09,
    mod,
    stage1_args,
    M,
    triples,
    trials,
    seed0,
    next_cols,
):
    rows = []
    errors = []

    total = len(triples) * trials
    done = 0

    for ti, triple in enumerate(triples):
        for trial in range(trials):
            seed = seed0 + ti * 10000 + trial

            e07.safe_disconnect()

            try:
                ep = base.build_triple_episode(
                    e07,
                    e09,
                    mod,
                    stage1_args,
                    M["features"],
                    triple,
                    seed,
                )

                ctx = ep["ctx"]
                estate = ep["episode_state"]
                context = ep["context"]

                oracle = [
                    e07.FAILURE_TO_ACTION[f]
                    for f in triple
                ]

                true_states = [ep["h3"]]

                for action in oracle:
                    result = e07.execute_credited_action(
                        mod,
                        ctx,
                        estate,
                        action,
                        stage1_args,
                    )

                    if int(result["fault_cleared"]) != 1:
                        raise RuntimeError(
                            f"Oracle adaptation action failed: {action}"
                        )

                    true_states.append(
                        e07.observe_state(
                            mod,
                            ctx,
                            estate,
                            M["features"],
                            stage1_args,
                        )
                    )

                meta = {
                    "failure1": triple[0],
                    "failure2": triple[1],
                    "failure3": triple[2],
                    "matched_seed": int(seed),
                    "trial": int(trial),
                }

                # Verified true-state transitions at all 3 depths.
                for depth in (1, 2, 3):
                    rows.append(
                        make_row(
                            M,
                            next_cols,
                            f"triple_true_depth{depth}",
                            context,
                            true_states[depth - 1],
                            oracle[depth - 1],
                            true_states[depth],
                            {**meta, "depth": depth},
                        )
                    )

                # Original transition model recursive rollout states.
                p1 = base.predict_next(
                    M,
                    context,
                    true_states[0],
                    oracle[0],
                )

                p2 = base.predict_next(
                    M,
                    context,
                    p1,
                    oracle[1],
                )

                # DAgger-like correction rows: predicted input -> verified target.
                rows.append(
                    make_row(
                        M,
                        next_cols,
                        "rollout_aware_depth2",
                        context,
                        p1,
                        oracle[1],
                        true_states[2],
                        {**meta, "depth": 2},
                    )
                )

                rows.append(
                    make_row(
                        M,
                        next_cols,
                        "rollout_aware_depth3",
                        context,
                        p2,
                        oracle[2],
                        true_states[3],
                        {**meta, "depth": 3},
                    )
                )

            except Exception as ex:
                errors.append(
                    {
                        "failure1": triple[0],
                        "failure2": triple[1],
                        "failure3": triple[2],
                        "matched_seed": int(seed),
                        "trial": int(trial),
                        "error": f"{type(ex).__name__}: {ex}",
                    }
                )

            finally:
                e07.safe_disconnect()

            done += 1
            print(
                f"Rollout-adaptation collection: "
                f"{done}/{total}"
            )

    return pd.DataFrame(rows), pd.DataFrame(errors)


def train_transition(
    M,
    old_rows,
    new_rows,
    next_cols,
    seed,
):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    train = pd.concat(
        [old_rows, new_rows],
        ignore_index=True,
        sort=False,
    )

    inputs = (
        M["transition_ctx_cols"]
        + M["transition_state_cols"]
        + ["action"]
    )

    X = train[inputs]
    y = train[next_cols]

    pre = ColumnTransformer(
        [
            (
                "action",
                OneHotEncoder(handle_unknown="ignore"),
                ["action"],
            ),
            (
                "numeric",
                "passthrough",
                M["transition_ctx_cols"]
                + M["transition_state_cols"],
            ),
        ]
    )

    reg = RandomForestRegressor(
        n_estimators=600,
        max_depth=14,
        min_samples_leaf=1,
        random_state=seed,
        n_jobs=-1,
    )

    pipe = Pipeline(
        [
            ("preprocess", pre),
            ("regressor", reg),
        ]
    )

    pipe.fit(X, y)

    return pipe, train


def transition_retention(
    M,
    old_rows,
    next_cols,
    original,
    adapted,
):
    inputs = (
        M["transition_ctx_cols"]
        + M["transition_state_cols"]
        + ["action"]
    )

    X = old_rows[inputs]
    y = old_rows[next_cols].to_numpy(float)

    rows = []

    for name, model in [
        ("original_transition", original),
        ("rollout_adapted_transition", adapted),
    ]:
        pred = model.predict(X)
        err = np.abs(pred - y)

        rows.append(
            {
                "model": name,
                "n": len(y),
                "mean_feature_mae": float(err.mean()),
                "median_row_mae": float(
                    np.median(err.mean(axis=1))
                ),
                "p90_row_mae": float(
                    np.quantile(
                        err.mean(axis=1),
                        0.90,
                    )
                ),
            }
        )

    return pd.DataFrame(rows)


def state_mae(a, b, features):
    return float(
        np.mean(
            [
                abs(float(a[f]) - float(b[f]))
                for f in features
            ]
        )
    )


def predict_next_with(
    base,
    M,
    transition_model,
    context,
    state,
    action,
):
    Mx = dict(M)
    Mx["transition"] = transition_model

    return base.predict_next(
        Mx,
        context,
        state,
        action,
    )


def search_with(
    base,
    M,
    transition_model,
    context,
    root_state,
):
    """
    Depth-3 search that ALWAYS returns (plan, candidates).

    Experiment 15A v2's learned_depth3_search returns only the best plan.
    Experiment 15B additionally needs the full ranked candidate list to
    compute oracle-plan rank, so we reproduce the same search/ranking here.
    """
    eps = 1e-12
    actions = list(base.ACTIONS)
    candidates = []

    # Use the requested transition model while keeping the same frozen
    # value model and Experiment 15A burden model.
    Mx = dict(M)
    Mx["transition"] = transition_model

    v1 = base.value_scores(Mx, root_state)

    for a1 in actions:
        s1 = base.predict_next(Mx, context, root_state, a1)
        b1 = base.predict_burden(Mx, M["burden"], context, s1)
        v2 = base.value_scores(Mx, s1)

        for a2 in actions:
            s2 = base.predict_next(Mx, context, s1, a2)
            b2 = base.predict_burden(Mx, M["burden"], context, s2)
            v3 = base.value_scores(Mx, s2)

            for a3 in actions:
                s3 = base.predict_next(Mx, context, s2, a3)
                b3 = base.predict_burden(Mx, M["burden"], context, s3)

                value_log_score = (
                    math.log(max(v1[a1], eps))
                    + math.log(max(v2[a2], eps))
                    + math.log(max(v3[a3], eps))
                )

                candidates.append(
                    {
                        "a1": a1,
                        "a2": a2,
                        "a3": a3,
                        "b1": float(b1),
                        "b2": float(b2),
                        "b3": float(b3),
                        "value_log_score": float(value_log_score),
                    }
                )

    candidates.sort(
        key=lambda r: (
            r["b3"],
            r["b2"],
            r["b1"],
            -r["value_log_score"],
            r["a1"],
            r["a2"],
            r["a3"],
        )
    )

    best = candidates[0]
    plan = [best["a1"], best["a2"], best["a3"]]
    return plan, candidates


def heldout_diagnostic(
    base,
    e07,
    e09,
    mod,
    stage1_args,
    M,
    adapted,
    triples,
    trials,
    seed0,
):
    rollout_rows = []
    rank_rows = []
    errors = []

    models = {
        "original_transition": M["transition"],
        "rollout_adapted_transition": adapted,
    }

    for ti, triple in enumerate(triples):
        for trial in range(trials):
            seed = seed0 + ti * 10000 + trial

            e07.safe_disconnect()

            try:
                ep = base.build_triple_episode(
                    e07,
                    e09,
                    mod,
                    stage1_args,
                    M["features"],
                    triple,
                    seed,
                )

                ctx = ep["ctx"]
                estate = ep["episode_state"]
                context = ep["context"]

                oracle = [
                    e07.FAILURE_TO_ACTION[f]
                    for f in triple
                ]

                true_states = [ep["h3"]]

                for action in oracle:
                    result = e07.execute_credited_action(
                        mod,
                        ctx,
                        estate,
                        action,
                        stage1_args,
                    )

                    if int(result["fault_cleared"]) != 1:
                        raise RuntimeError(
                            f"Held-out oracle action failed: {action}"
                        )

                    true_states.append(
                        e07.observe_state(
                            mod,
                            ctx,
                            estate,
                            M["features"],
                            stage1_args,
                        )
                    )

                for model_name, transition_model in models.items():
                    imagined = true_states[0]

                    for depth, action in enumerate(
                        oracle,
                        start=1,
                    ):
                        teacher = predict_next_with(
                            base,
                            M,
                            transition_model,
                            context,
                            true_states[depth - 1],
                            action,
                        )

                        imagined = predict_next_with(
                            base,
                            M,
                            transition_model,
                            context,
                            imagined,
                            action,
                        )

                        rollout_rows.append(
                            {
                                "model": model_name,
                                "failure1": triple[0],
                                "failure2": triple[1],
                                "failure3": triple[2],
                                "matched_seed": int(seed),
                                "trial": int(trial),
                                "depth": int(depth),
                                "teacher_forced_mae": state_mae(
                                    teacher,
                                    true_states[depth],
                                    M["features"],
                                ),
                                "recursive_mae": state_mae(
                                    imagined,
                                    true_states[depth],
                                    M["features"],
                                ),
                            }
                        )

                    plan, candidates = search_with(
                        base,
                        M,
                        transition_model,
                        context,
                        true_states[0],
                    )

                    oracle_rank = None

                    for rank, rec in enumerate(
                        candidates,
                        start=1,
                    ):
                        if (
                            rec["a1"],
                            rec["a2"],
                            rec["a3"],
                        ) == tuple(oracle):
                            oracle_rank = rank
                            break

                    if oracle_rank is None:
                        raise RuntimeError(
                            "Oracle plan missing from ranking."
                        )

                    rank_rows.append(
                        {
                            "model": model_name,
                            "failure1": triple[0],
                            "failure2": triple[1],
                            "failure3": triple[2],
                            "matched_seed": int(seed),
                            "trial": int(trial),
                            "oracle_rank": int(oracle_rank),
                            "oracle_top1": int(oracle_rank == 1),
                            "oracle_top3": int(oracle_rank <= 3),
                            "oracle_top5": int(oracle_rank <= 5),
                            "oracle_top10": int(oracle_rank <= 10),
                            "selected_action1": plan[0],
                            "selected_action2": plan[1],
                            "selected_action3": plan[2],
                        }
                    )

            except Exception as ex:
                errors.append(
                    {
                        "failure1": triple[0],
                        "failure2": triple[1],
                        "failure3": triple[2],
                        "matched_seed": int(seed),
                        "trial": int(trial),
                        "error": f"{type(ex).__name__}: {ex}",
                    }
                )

            finally:
                e07.safe_disconnect()

    return (
        pd.DataFrame(rollout_rows),
        pd.DataFrame(rank_rows),
        pd.DataFrame(errors),
    )


def run_live(
    base,
    e07,
    e09,
    mod,
    stage1_args,
    M,
    triple,
    seed,
    selector,
    transition_model,
):
    e07.safe_disconnect()
    t0 = time.perf_counter()

    try:
        ep = base.build_triple_episode(
            e07,
            e09,
            mod,
            stage1_args,
            M["features"],
            triple,
            seed,
        )

        if selector == "oracle_engineered_depth3":
            plan = [
                e07.FAILURE_TO_ACTION[f]
                for f in triple
            ]
        else:
            plan, _ = search_with(
                base,
                M,
                transition_model,
                ep["context"],
                ep["h3"],
            )

        selected = []
        clears = []

        for action in plan:
            result = e07.execute_credited_action(
                mod,
                ep["ctx"],
                ep["episode_state"],
                action,
                stage1_args,
            )

            selected.append(action)
            clears.append(
                int(result["fault_cleared"])
            )

        return {
            "run_ok": 1,
            "error": "",
            "selector": selector,
            "failure1": triple[0],
            "failure2": triple[1],
            "failure3": triple[2],
            "selected_action1": selected[0],
            "selected_action2": selected[1],
            "selected_action3": selected[2],
            "step1_clear": clears[0],
            "step2_clear": clears[1],
            "step3_clear": clears[2],
            "live_triple_success": int(
                len(
                    ep["episode_state"]["active_failures"]
                )
                == 0
            ),
            "runtime_s": (
                time.perf_counter() - t0
            ),
        }

    except Exception as ex:
        return {
            "run_ok": 0,
            "error": f"{type(ex).__name__}: {ex}",
            "selector": selector,
            "failure1": triple[0],
            "failure2": triple[1],
            "failure3": triple[2],
            "selected_action1": "",
            "selected_action2": "",
            "selected_action3": "",
            "step1_clear": np.nan,
            "step2_clear": np.nan,
            "step3_clear": np.nan,
            "live_triple_success": np.nan,
            "runtime_s": (
                time.perf_counter() - t0
            ),
        }

    finally:
        e07.safe_disconnect()


def summarize_live(df):
    good = df[df["run_ok"].eq(1)].copy()

    overall = (
        good.groupby("selector")
        .agg(
            n=("live_triple_success", "size"),
            live_triple_success=(
                "live_triple_success",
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
            step3_clear_rate=(
                "step3_clear",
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
        "ordered_triple",
        "OVERALL",
    )

    good["ordered_triple"] = (
        good["failure1"]
        + " -> "
        + good["failure2"]
        + " -> "
        + good["failure3"]
    )

    by_triple = (
        good.groupby(
            ["selector", "ordered_triple"]
        )
        .agg(
            n=("live_triple_success", "size"),
            live_triple_success=(
                "live_triple_success",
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
            step3_clear_rate=(
                "step3_clear",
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
        [overall, by_triple],
        ignore_index=True,
    )


def main():
    cli = parse_args()
    ensure_pybullet()

    DATA.mkdir(
        parents=True,
        exist_ok=True,
    )
    RESULTS.mkdir(
        parents=True,
        exist_ok=True,
    )
    MODELS.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not BASE15A_PATH.exists():
        raise FileNotFoundError(
            "Experiment 15A v2 is required:\n"
            f"{BASE15A_PATH}"
        )

    base = load_module(
        BASE15A_PATH,
        "exp15A_base_for_exp15B",
    )

    e07 = load_module(
        EXP07_PATH,
        "exp07_for_exp15B",
    )

    e09 = load_module(
        EXP09_PATH,
        "exp09_for_exp15B",
    )

    mod = e07.load_stage1_module()

    stage1_args = e07.stage1_args(
        mod,
        cli.gui,
    )

    M = base.load_models()
    triples = base.triple_families()

    print("=" * 142)
    print("STAGE 2 — EXPERIMENT 15B: ROLLOUT-AWARE TRANSITION ADAPTATION")
    print("=" * 142)
    print(f"Ordered triples:            {len(triples)}")
    print(f"Training trials/triple:     {cli.train_trials_per_triple}")
    print(f"Held-out trials/triple:     {cli.test_trials_per_triple}")
    print("Value model:                FROZEN")
    print("Adapted burden model 15A:   FROZEN")
    print("Only transition model retrained.\n")

    old_rows, next_cols = get_exp12_rows(M)

    new_rows, collect_errors = collect_adaptation_rows(
        base,
        e07,
        e09,
        mod,
        stage1_args,
        M,
        triples,
        cli.train_trials_per_triple,
        cli.train_seed,
        next_cols,
    )

    if len(collect_errors):
        print(collect_errors.to_string(index=False))
        raise RuntimeError(
            "Rollout-adaptation collection had backend errors."
        )

    new_rows_path = (
        DATA
        / "experiment15B_rollout_aware_transition_rows.csv"
    )

    new_rows.to_csv(
        new_rows_path,
        index=False,
    )

    adapted, combined = train_transition(
        M,
        old_rows,
        new_rows,
        next_cols,
        cli.model_seed,
    )

    combined_path = (
        DATA
        / "experiment15B_combined_transition_training_rows.csv"
    )

    combined.to_csv(
        combined_path,
        index=False,
    )

    joblib.dump(
        {
            "pipeline": adapted,
            "features": M["features"],
            "context_columns": M["transition_ctx_cols"],
            "state_columns": M["transition_state_cols"],
            "next_state_columns": next_cols,
            "adaptation": (
                "Exp12 verified transitions + verified triple transitions "
                "+ recursive predicted-input correction rows"
            ),
        },
        OUT_MODEL,
    )

    retention = transition_retention(
        M,
        old_rows,
        next_cols,
        M["transition"],
        adapted,
    )

    retention_path = (
        RESULTS
        / "experiment15B_transition_retention_summary.csv"
    )

    retention.to_csv(
        retention_path,
        index=False,
    )

    rollout_df, rank_df, diag_errors = heldout_diagnostic(
        base,
        e07,
        e09,
        mod,
        stage1_args,
        M,
        adapted,
        triples,
        cli.test_trials_per_triple,
        cli.test_seed,
    )

    if len(diag_errors):
        print(diag_errors.to_string(index=False))
        raise RuntimeError(
            "Held-out diagnostic had backend errors."
        )

    rollout_path = (
        RESULTS
        / "experiment15B_heldout_rollout_diagnostic.csv"
    )

    rank_path = (
        RESULTS
        / "experiment15B_heldout_search_ranking.csv"
    )

    rollout_df.to_csv(
        rollout_path,
        index=False,
    )

    rank_df.to_csv(
        rank_path,
        index=False,
    )

    rollout_summary = (
        rollout_df.groupby(
            ["model", "depth"]
        )
        .agg(
            n=("recursive_mae", "size"),
            teacher_forced_mae=(
                "teacher_forced_mae",
                "mean",
            ),
            recursive_mae=(
                "recursive_mae",
                "mean",
            ),
        )
        .reset_index()
    )

    rollout_summary[
        "recursive_minus_teacher"
    ] = (
        rollout_summary["recursive_mae"]
        - rollout_summary["teacher_forced_mae"]
    )

    rank_summary = (
        rank_df.groupby("model")
        .agg(
            n=("oracle_rank", "size"),
            oracle_top1_rate=(
                "oracle_top1",
                "mean",
            ),
            oracle_top3_rate=(
                "oracle_top3",
                "mean",
            ),
            oracle_top5_rate=(
                "oracle_top5",
                "mean",
            ),
            oracle_top10_rate=(
                "oracle_top10",
                "mean",
            ),
            mean_oracle_rank=(
                "oracle_rank",
                "mean",
            ),
            median_oracle_rank=(
                "oracle_rank",
                "median",
            ),
        )
        .reset_index()
    )

    rollout_summary_path = (
        RESULTS
        / "experiment15B_rollout_summary.csv"
    )

    rank_summary_path = (
        RESULTS
        / "experiment15B_search_ranking_summary.csv"
    )

    rollout_summary.to_csv(
        rollout_summary_path,
        index=False,
    )

    rank_summary.to_csv(
        rank_summary_path,
        index=False,
    )

    selectors = [
        (
            "oracle_engineered_depth3",
            None,
        ),
        (
            "learned_depth3_original_transition",
            M["transition"],
        ),
        (
            "learned_depth3_rollout_adapted_transition",
            adapted,
        ),
    ]

    live_rows = []

    total = (
        len(triples)
        * cli.test_trials_per_triple
        * len(selectors)
    )

    done = 0

    for ti, triple in enumerate(triples):
        for trial in range(
            cli.test_trials_per_triple
        ):
            seed = (
                cli.test_seed
                + ti * 10000
                + trial
            )

            for selector, transition_model in selectors:
                row = run_live(
                    base,
                    e07,
                    e09,
                    mod,
                    stage1_args,
                    M,
                    triple,
                    seed,
                    selector,
                    transition_model,
                )

                row["trial"] = int(trial)
                row["matched_seed"] = int(seed)

                live_rows.append(row)
                done += 1

                if done % 30 == 0 or done == total:
                    print(
                        f"Live held-out evaluation: "
                        f"{done}/{total}"
                    )

    live = pd.DataFrame(live_rows)
    live_summary = summarize_live(live)

    live_path = (
        RESULTS
        / "experiment15B_live_depth3_episodes.csv"
    )

    live_summary_path = (
        RESULTS
        / "experiment15B_live_depth3_summary.csv"
    )

    live_errors_path = (
        RESULTS
        / "experiment15B_live_depth3_errors.csv"
    )

    live.to_csv(
        live_path,
        index=False,
    )

    live_summary.to_csv(
        live_summary_path,
        index=False,
    )

    live_errors = live[
        live["run_ok"].eq(0)
    ].copy()

    live_errors.to_csv(
        live_errors_path,
        index=False,
    )

    print()
    print("=" * 142)
    print("EXPERIMENT 15B ROLLOUT-AWARE TRANSITION ADAPTATION SUMMARY")
    print("=" * 142)

    print("\n1) ORIGINAL-DISTRIBUTION TRANSITION RETENTION")
    print(retention.to_string(index=False))

    print("\n2) HELD-OUT ROLLOUT ERROR")
    print(rollout_summary.to_string(index=False))

    print("\n3) HELD-OUT ORACLE-PLAN SEARCH RANKING")
    print(rank_summary.to_string(index=False))

    print("\n4) LIVE DEPTH-3 RECOVERY")

    overall = live_summary[
        live_summary["ordered_triple"].eq(
            "OVERALL"
        )
    ].copy()

    order = {
        name: i
        for i, (name, _) in enumerate(
            selectors
        )
    }

    overall["_order"] = overall[
        "selector"
    ].map(order)

    overall = (
        overall.sort_values("_order")
        .drop(columns="_order")
    )

    print(overall.to_string(index=False))

    print(
        f"\nLive backend errors: "
        f"{len(live_errors)}/{len(live)}"
    )

    print(
        "\nROLLOUT-ADAPTED SEARCH BY ORDERED TRIPLE"
    )

    x = live_summary[
        live_summary["selector"].eq(
            "learned_depth3_rollout_adapted_transition"
        )
        & live_summary[
            "ordered_triple"
        ].ne("OVERALL")
    ]

    print(
        x[
            [
                "ordered_triple",
                "n",
                "live_triple_success",
                "step1_clear_rate",
                "step2_clear_rate",
                "step3_clear_rate",
            ]
        ].to_string(index=False)
    )

    print("\nSaved:")
    for p in [
        OUT_MODEL,
        new_rows_path,
        combined_path,
        retention_path,
        rollout_path,
        rollout_summary_path,
        rank_path,
        rank_summary_path,
        live_path,
        live_summary_path,
        live_errors_path,
    ]:
        print(f"  {p}")

    print(
        "\nInterpretation boundary: only the transition model changes. "
        "Both learned planners use the same frozen Experiment 15A adapted "
        "burden model, value model, history representation, and search objective."
    )


if __name__ == "__main__":
    main()
