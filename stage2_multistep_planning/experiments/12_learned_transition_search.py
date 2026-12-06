"""
Stage 2 Experiment 12 — Learned Recovery Dynamics for Search

Research question
-----------------
Can the transition model used by recovery search be learned from verified
(state, action, next_state) experience rather than supplied by engineered
failure-transition rules?

Core idea
---------
Training uses ONLY Experiment 09 TRAIN seeds. For each matched compound world,
we replay the same live PyBullet episode under each candidate recovery action
and collect verified transition tuples at two depths:

    depth 1: compound state -> action -> next state
    depth 2: verified residual state -> action -> next state

Wrong actions are not fabricated negatives. They are executed through the same
controlled Stage 1/Stage 2 fault semantics; if a semantic latch suppresses the
action, the observed no-change state is recorded as the actual transition.

The learned planner receives:
    - observable temporal history context from Experiment 09,
    - the current 18-feature recovery state,
    - candidate recovery action.

It does NOT receive hidden failure labels or hidden failure order.

Models
------
1. Learned transition model:
       T(history_context, state, action) -> next 18-feature state

2. Learned residual-burden model:
       B(history_context, state) -> estimated remaining fault count

Search
------
Depth-2 search enumerates all 4 x 4 recovery sequences. For each sequence it:
    - predicts s1 using learned dynamics,
    - predicts s2 using learned dynamics,
    - minimizes learned residual burden after step 2,
    - then burden after step 1,
    - then uses the frozen Experiment 10 adapted value model as a tie-breaker.

Live held-out comparison
------------------------
On the same Experiment 09 held-out matched seeds:
    oracle_engineered_search          (upper-bound; hidden order)
    learned_transition_search         (history + learned dynamics; no hidden order)
    history_aware_adapted_value       (final Exp10 reactive/history baseline)
    observation_only_search
    myopic_adapted_value

Important scope
---------------
This learns dynamics only within the existing four-mechanism ontology and
controlled simulator semantics. It is not yet a universal world model.

Run:
    py experiments\\12_learned_transition_search.py

Optional quicker collection:
    py experiments\\12_learned_transition_search.py --max-train-per-pair 6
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
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
DATA = ROOT / "data"

EXP07_PATH = ROOT / "experiments" / "07_live_compound_execution.py"
EXP08_PATH = ROOT / "experiments" / "08_oracle_order_ablation.py"
EXP09_PATH = ROOT / "experiments" / "09_history_aware_search.py"

HISTORY_CSV = RESULTS / "experiment09_history_dataset.csv"
HISTORY_MODEL_PATH = MODELS / "stage2_history_order_model_exp09.joblib"
ADAPTED_VALUE_PATH = MODELS / "stage2_transition_adapted_value_exp10.joblib"

TRANSITION_MODEL_PATH = MODELS / "stage2_learned_transition_model_exp12.joblib"
BURDEN_MODEL_PATH = MODELS / "stage2_residual_burden_model_exp12.joblib"

STAGE1_ROOT = ROOT.parent / "pybullet_failure_recover_mir250_ur5"

CANDIDATE_ACTIONS = [
    "RETRY_MOTION",
    "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "RETRY_ARM_IK",
    "REACQUIRE_OBJECT",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train-fraction", type=float, default=0.70)
    p.add_argument("--seed", type=int, default=109027)
    p.add_argument("--gui", action="store_true")
    p.add_argument(
        "--max-train-per-pair",
        type=int,
        default=0,
        help="0 = use all Experiment 09 train rows; otherwise cap rows per ordered pair.",
    )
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

    if os.environ.get("STAGE2_EXP12_REEXEC") == "1":
        raise RuntimeError(
            "Re-executed under Stage 1 Python but PyBullet still cannot import."
        )

    print(
        "PyBullet is not installed in the Stage 2 venv. "
        "Re-running Experiment 12 with the frozen Stage 1 venv:"
    )
    print(f"  {py}")
    print()

    env = os.environ.copy()
    env["STAGE2_EXP12_REEXEC"] = "1"

    completed = subprocess.run(
        [str(py), str(Path(__file__).resolve()), *sys.argv[1:]],
        cwd=str(ROOT),
        env=env,
    )

    raise SystemExit(completed.returncode)


def load_script(path, name):
    if not path.exists():
        raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_adapted_value():
    if not ADAPTED_VALUE_PATH.exists():
        raise FileNotFoundError(ADAPTED_VALUE_PATH)

    bundle = joblib.load(ADAPTED_VALUE_PATH)
    return bundle["pipeline"], list(bundle["features"])


def history_context(exp09, h0, h1, h2, features):
    return exp09.history_vector(h0, h1, h2, features)


def rebuild_episode(exp07, exp09, mod, args, features, pair, seed):
    """
    Recreate exactly one observable-history compound episode.
    Returns context, live ctx, mutable episode state, and h0/h1/h2.
    """
    exp07.safe_disconnect()
    rng = np.random.default_rng(seed)

    ctx = mod.setup_episode(args)

    h0 = exp09.observe_baseline(
        exp07, mod, ctx, features, args
    )

    first_state = exp09.inject_single_cue(
        exp07, mod, ctx, pair[0], rng, args
    )

    h1 = exp07.observe_state(
        mod, ctx, first_state, features, args
    )

    episode_state = exp09.extend_to_compound(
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

    context = history_context(
        exp09, h0, h1, h2, features
    )

    return context, ctx, episode_state, h0, h1, h2


def collect_one_transition(
    exp07,
    exp09,
    mod,
    args,
    features,
    pair,
    seed,
    stage,
    action,
):
    """
    stage=1: start at full compound state.
    stage=2: first execute known-correct recovery, then apply candidate action.
    """
    context, ctx, episode_state, _h0, _h1, h2 = rebuild_episode(
        exp07,
        exp09,
        mod,
        args,
        features,
        pair,
        seed,
    )

    try:
        if stage == 1:
            current_state = h2

        elif stage == 2:
            correct_first = exp07.FAILURE_TO_ACTION[pair[0]]

            first_result = exp07.execute_credited_action(
                mod,
                ctx,
                episode_state,
                correct_first,
                args,
            )

            if int(first_result["fault_cleared"]) != 1:
                raise RuntimeError(
                    "Could not establish verified residual state for stage 2."
                )

            current_state = exp07.observe_state(
                mod,
                ctx,
                episode_state,
                features,
                args,
            )

        else:
            raise ValueError("stage must be 1 or 2")

        remaining_before = int(
            len(episode_state["active_failures"])
        )

        result = exp07.execute_credited_action(
            mod,
            ctx,
            episode_state,
            action,
            args,
        )

        next_state = exp07.observe_state(
            mod,
            ctx,
            episode_state,
            features,
            args,
        )

        remaining_after = int(
            len(episode_state["active_failures"])
        )

        row = {
            "run_ok": 1,
            "error": "",
            "stage": int(stage),
            "failure1": pair[0],
            "failure2": pair[1],
            "matched_seed": int(seed),
            "action": action,
            "remaining_before": remaining_before,
            "remaining_after": remaining_after,
            "fault_cleared": int(result["fault_cleared"]),
        }

        for k, v in context.items():
            row[f"ctx__{k}"] = float(v)

        for f in features:
            row[f"s__{f}"] = float(current_state[f])
            row[f"sp__{f}"] = float(next_state[f])

        return row

    except Exception as exc:
        return {
            "run_ok": 0,
            "error": f"{type(exc).__name__}: {exc}",
            "stage": int(stage),
            "failure1": pair[0],
            "failure2": pair[1],
            "matched_seed": int(seed),
            "action": action,
        }

    finally:
        exp07.safe_disconnect()


def collect_transition_dataset(
    exp07,
    exp09,
    mod,
    args,
    features,
    train_hist,
):
    rows = []
    total = len(train_hist) * 2 * len(CANDIDATE_ACTIONS)
    done = 0

    for _, r in train_hist.iterrows():
        pair = (
            str(r["failure1"]),
            str(r["failure2"]),
        )
        seed = int(r["matched_seed"])

        for stage in [1, 2]:
            for action in CANDIDATE_ACTIONS:
                row = collect_one_transition(
                    exp07=exp07,
                    exp09=exp09,
                    mod=mod,
                    args=args,
                    features=features,
                    pair=pair,
                    seed=seed,
                    stage=stage,
                    action=action,
                )

                rows.append(row)
                done += 1

                if done % 50 == 0 or done == total:
                    print(
                        f"Collected verified transition tuples: "
                        f"{done}/{total}"
                    )

    return pd.DataFrame(rows)


def train_transition_model(df, features, seed):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    ctx_cols = [
        c for c in df.columns if c.startswith("ctx__")
    ]
    state_cols = [f"s__{f}" for f in features]
    next_cols = [f"sp__{f}" for f in features]

    X = df[ctx_cols + state_cols + ["action"]].copy()
    y = df[next_cols].copy()

    pre = ColumnTransformer(
        transformers=[
            (
                "action",
                OneHotEncoder(handle_unknown="ignore"),
                ["action"],
            ),
            (
                "numeric",
                "passthrough",
                ctx_cols + state_cols,
            ),
        ]
    )

    reg = RandomForestRegressor(
        n_estimators=500,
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

    return pipe, ctx_cols, state_cols, next_cols


def train_burden_model(df, features, seed):
    from sklearn.ensemble import RandomForestRegressor

    ctx_cols = [
        c for c in df.columns if c.startswith("ctx__")
    ]
    state_cols = [f"s__{f}" for f in features]

    # Use both current states with remaining_before and next states with remaining_after.
    current = df[
        ctx_cols + state_cols + ["remaining_before"]
    ].copy()

    current = current.rename(
        columns={"remaining_before": "remaining"}
    )

    next_rows = df[ctx_cols].copy()
    for f in features:
        next_rows[f"s__{f}"] = df[f"sp__{f}"].to_numpy()

    next_rows["remaining"] = df["remaining_after"].to_numpy()

    burden_rows = pd.concat(
        [current, next_rows],
        ignore_index=True,
    )

    X = burden_rows[ctx_cols + state_cols]
    y = burden_rows["remaining"].astype(float)

    model = RandomForestRegressor(
        n_estimators=500,
        max_depth=12,
        min_samples_leaf=1,
        random_state=seed + 1,
        n_jobs=-1,
    )

    model.fit(X, y)

    return model, ctx_cols, state_cols, burden_rows


def predict_next(
    transition_model,
    context,
    state,
    action,
    features,
    ctx_cols,
    state_cols,
):
    row = {}

    for c in ctx_cols:
        key = c[len("ctx__"):]
        row[c] = float(context[key])

    for c in state_cols:
        f = c[len("s__"):]
        row[c] = float(state[f])

    row["action"] = action

    X = pd.DataFrame(
        [row],
        columns=ctx_cols + state_cols + ["action"],
    )

    y = transition_model.predict(X)[0]

    return {
        f: float(v)
        for f, v in zip(features, y)
    }


def predict_burden(
    burden_model,
    context,
    state,
    features,
    ctx_cols,
    state_cols,
):
    row = {}

    for c in ctx_cols:
        key = c[len("ctx__"):]
        row[c] = float(context[key])

    for c in state_cols:
        f = c[len("s__"):]
        row[c] = float(state[f])

    X = pd.DataFrame(
        [row],
        columns=ctx_cols + state_cols,
    )

    return float(
        burden_model.predict(X)[0]
    )


def value_scores(value_pipeline, state, features):
    rows = []

    for action in CANDIDATE_ACTIONS:
        row = {f: float(state[f]) for f in features}
        row["recovery_skill"] = action
        rows.append(row)

    frame = pd.DataFrame(rows)
    probs = value_pipeline.predict_proba(frame)
    pos = list(value_pipeline.classes_).index(1)

    return {
        a: float(p)
        for a, p in zip(
            CANDIDATE_ACTIONS,
            probs[:, pos],
        )
    }


def learned_depth2_search(
    transition_model,
    burden_model,
    value_pipeline,
    context,
    root_state,
    features,
    trans_ctx_cols,
    trans_state_cols,
    burden_ctx_cols,
    burden_state_cols,
):
    """
    Learned-model search. No hidden failure labels/order.
    """
    eps = 1e-12
    root_values = value_scores(
        value_pipeline,
        root_state,
        features,
    )

    candidates = []

    for a1 in CANDIDATE_ACTIONS:
        s1 = predict_next(
            transition_model,
            context,
            root_state,
            a1,
            features,
            trans_ctx_cols,
            trans_state_cols,
        )

        b1 = predict_burden(
            burden_model,
            context,
            s1,
            features,
            burden_ctx_cols,
            burden_state_cols,
        )

        v2 = value_scores(
            value_pipeline,
            s1,
            features,
        )

        for a2 in CANDIDATE_ACTIONS:
            s2 = predict_next(
                transition_model,
                context,
                s1,
                a2,
                features,
                trans_ctx_cols,
                trans_state_cols,
            )

            b2 = predict_burden(
                burden_model,
                context,
                s2,
                features,
                burden_ctx_cols,
                burden_state_cols,
            )

            heuristic = (
                math.log(max(root_values[a1], eps))
                + math.log(max(v2[a2], eps))
            )

            candidates.append(
                {
                    "action1": a1,
                    "action2": a2,
                    "pred_burden1": b1,
                    "pred_burden2": b2,
                    "value_log_score": heuristic,
                }
            )

    candidates.sort(
        key=lambda r: (
            r["pred_burden2"],
            r["pred_burden1"],
            -r["value_log_score"],
            r["action1"],
            r["action2"],
        )
    )

    best = candidates[0]

    return [
        best["action1"],
        best["action2"],
    ], candidates


def transition_holdout_diagnostics(
    transition_model,
    burden_model,
    df,
    features,
    trans_ctx_cols,
    trans_state_cols,
    next_cols,
    burden_ctx_cols,
    burden_state_cols,
):
    """
    In-sample diagnostics on transition-collection rows. The primary research
    evaluation remains live held-out compound execution.
    """
    X = df[
        trans_ctx_cols
        + trans_state_cols
        + ["action"]
    ]

    pred = transition_model.predict(X)
    true = df[next_cols].to_numpy(dtype=float)

    mae = np.mean(
        np.abs(pred - true),
        axis=0,
    )

    state_mae = pd.DataFrame(
        {
            "feature": features,
            "mae": mae,
        }
    )

    # Burden diagnostic on observed next states.
    Xb = df[burden_ctx_cols].copy()
    for f in features:
        Xb[f"s__{f}"] = df[f"sp__{f}"].to_numpy()

    pred_b = burden_model.predict(
        Xb[
            burden_ctx_cols
            + burden_state_cols
        ]
    )

    burden_mae = float(
        np.mean(
            np.abs(
                pred_b
                - df["remaining_after"].to_numpy(dtype=float)
            )
        )
    )

    return state_mae, burden_mae


def run_live_test(
    exp07,
    exp08,
    exp09,
    mod,
    args,
    pair,
    seed,
    selector,
    transition_model,
    burden_model,
    value_pipeline,
    history_model,
    history_feature_cols,
    features,
    trans_ctx_cols,
    trans_state_cols,
    burden_ctx_cols,
    burden_state_cols,
):
    exp07.safe_disconnect()
    t0 = time.perf_counter()

    try:
        context, ctx, episode_state, h0, h1, h2 = rebuild_episode(
            exp07,
            exp09,
            mod,
            args,
            features,
            pair,
            seed,
        )

        if selector == "oracle_engineered_search":
            planned = exp07.search_depth2(
                mod,
                value_pipeline,
                episode_state,
                h2,
                features,
                args,
            )

        elif selector == "learned_transition_search":
            planned, _ = learned_depth2_search(
                transition_model=transition_model,
                burden_model=burden_model,
                value_pipeline=value_pipeline,
                context=context,
                root_state=h2,
                features=features,
                trans_ctx_cols=trans_ctx_cols,
                trans_state_cols=trans_state_cols,
                burden_ctx_cols=burden_ctx_cols,
                burden_state_cols=burden_state_cols,
            )

        elif selector == "observation_only_search":
            planned, _ = exp08.observation_only_plan(
                exp07,
                value_pipeline,
                h2,
                features,
            )

        elif selector == "history_aware_adapted_value":
            hv = exp09.history_vector(
                h0, h1, h2, features
            )

            Xh = pd.DataFrame(
                [[hv[c] for c in history_feature_cols]],
                columns=history_feature_cols,
            )

            first = str(
                history_model.predict(Xh)[0]
            )

            planned = [first, None]

        elif selector == "myopic_adapted_value":
            planned = None

        else:
            raise RuntimeError(
                f"Unknown selector: {selector}"
            )

        actions = []
        clears = []

        for step in [1, 2]:
            current = exp07.observe_state(
                mod,
                ctx,
                episode_state,
                features,
                args,
            )

            if selector == "myopic_adapted_value":
                scores = value_scores(
                    value_pipeline,
                    current,
                    features,
                )
                action = max(
                    CANDIDATE_ACTIONS,
                    key=lambda a: (
                        scores[a],
                        a,
                    ),
                )

            elif (
                selector == "history_aware_adapted_value"
                and step == 2
            ):
                scores = value_scores(
                    value_pipeline,
                    current,
                    features,
                )
                action = max(
                    CANDIDATE_ACTIONS,
                    key=lambda a: (
                        scores[a],
                        a,
                    ),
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
            "expected_action1": exp07.FAILURE_TO_ACTION[pair[0]],
            "expected_action2": exp07.FAILURE_TO_ACTION[pair[1]],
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


def summarize_live(df):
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
    MODELS.mkdir(
        parents=True,
        exist_ok=True,
    )
    DATA.mkdir(
        parents=True,
        exist_ok=True,
    )

    exp07 = load_script(
        EXP07_PATH,
        "exp07_for_exp12",
    )
    exp08 = load_script(
        EXP08_PATH,
        "exp08_for_exp12",
    )
    exp09 = load_script(
        EXP09_PATH,
        "exp09_for_exp12",
    )

    mod = exp07.load_stage1_module()
    args = exp07.stage1_args(
        mod,
        cli.gui,
    )

    value_pipeline, features = load_adapted_value()

    if not HISTORY_CSV.exists():
        raise FileNotFoundError(HISTORY_CSV)

    history = pd.read_csv(HISTORY_CSV)

    if "split" not in history.columns:
        history = exp09.split_history(
            history,
            cli.train_fraction,
            cli.seed,
        )

    history = history.loc[
        history["run_ok"].eq(1)
    ].copy()

    train_hist = history.loc[
        history["split"].eq("train")
    ].copy()

    test_hist = history.loc[
        history["split"].eq("test")
    ].copy()

    if cli.max_train_per_pair > 0:
        train_hist = (
            train_hist
            .sort_values(
                ["ordered_pair", "matched_seed"]
            )
            .groupby(
                "ordered_pair",
                group_keys=False,
            )
            .head(cli.max_train_per_pair)
            .copy()
        )

    print("=" * 148)
    print("STAGE 2 — EXPERIMENT 12: LEARNED RECOVERY DYNAMICS FOR SEARCH")
    print("=" * 148)
    print(f"Training compound histories: {len(train_hist)}")
    print(f"Held-out histories:          {len(test_hist)}")
    print(
        f"Planned transition executions: "
        f"{len(train_hist) * 2 * len(CANDIDATE_ACTIONS)}"
    )
    print()

    transitions = collect_transition_dataset(
        exp07=exp07,
        exp09=exp09,
        mod=mod,
        args=args,
        features=features,
        train_hist=train_hist,
    )

    transition_path = (
        DATA
        / "experiment12_verified_transition_tuples.csv"
    )

    transitions.to_csv(
        transition_path,
        index=False,
    )

    errors = transitions.loc[
        transitions["run_ok"].eq(0)
    ].copy()

    print()
    print(
        f"Transition collection errors: "
        f"{len(errors)}/{len(transitions)}"
    )

    if len(errors):
        print(
            errors[
                [
                    "stage",
                    "failure1",
                    "failure2",
                    "matched_seed",
                    "action",
                    "error",
                ]
            ]
            .head(30)
            .to_string(index=False)
        )
        raise RuntimeError(
            "Transition collection incomplete; stopping before model training."
        )

    transition_model, trans_ctx_cols, trans_state_cols, next_cols = (
        train_transition_model(
            transitions,
            features,
            cli.seed,
        )
    )

    burden_model, burden_ctx_cols, burden_state_cols, burden_rows = (
        train_burden_model(
            transitions,
            features,
            cli.seed,
        )
    )

    joblib.dump(
        {
            "pipeline": transition_model,
            "features": features,
            "context_columns": trans_ctx_cols,
            "state_columns": trans_state_cols,
            "next_state_columns": next_cols,
            "training_scope": "Experiment 09 train seeds only",
        },
        TRANSITION_MODEL_PATH,
    )

    joblib.dump(
        {
            "model": burden_model,
            "features": features,
            "context_columns": burden_ctx_cols,
            "state_columns": burden_state_cols,
            "target": "remaining_fault_count",
            "training_scope": "Experiment 09 train seeds only",
        },
        BURDEN_MODEL_PATH,
    )

    state_mae, burden_mae = transition_holdout_diagnostics(
        transition_model,
        burden_model,
        transitions,
        features,
        trans_ctx_cols,
        trans_state_cols,
        next_cols,
        burden_ctx_cols,
        burden_state_cols,
    )

    state_mae_path = (
        RESULTS
        / "experiment12_transition_feature_mae.csv"
    )

    state_mae.to_csv(
        state_mae_path,
        index=False,
    )

    print()
    print(
        "Transition-model training-set mean absolute error "
        "(diagnostic only; primary evaluation is held-out live execution):"
    )
    print(
        f"  Mean across 18 features: "
        f"{state_mae['mae'].mean():.6f}"
    )
    print(
        f"  Learned burden MAE:      "
        f"{burden_mae:.6f}"
    )

    if not HISTORY_MODEL_PATH.exists():
        raise FileNotFoundError(
            HISTORY_MODEL_PATH
        )

    hbundle = joblib.load(
        HISTORY_MODEL_PATH
    )
    history_model = hbundle["model"]
    history_feature_cols = list(
        hbundle["history_features"]
    )

    selectors = [
        "oracle_engineered_search",
        "learned_transition_search",
        "history_aware_adapted_value",
        "observation_only_search",
        "myopic_adapted_value",
    ]

    records = []

    for _, r in test_hist.iterrows():
        pair = (
            str(r["failure1"]),
            str(r["failure2"]),
        )
        seed = int(r["matched_seed"])

        for selector in selectors:
            result = run_live_test(
                exp07=exp07,
                exp08=exp08,
                exp09=exp09,
                mod=mod,
                args=args,
                pair=pair,
                seed=seed,
                selector=selector,
                transition_model=transition_model,
                burden_model=burden_model,
                value_pipeline=value_pipeline,
                history_model=history_model,
                history_feature_cols=history_feature_cols,
                features=features,
                trans_ctx_cols=trans_ctx_cols,
                trans_state_cols=trans_state_cols,
                burden_ctx_cols=burden_ctx_cols,
                burden_state_cols=burden_state_cols,
            )

            result["trial"] = int(
                r["trial"]
            )
            result["matched_seed"] = seed
            records.append(result)

    live = pd.DataFrame(records)
    summary = summarize_live(live)

    live_path = (
        RESULTS
        / "experiment12_live_learned_transition_episodes.csv"
    )
    errors_path = (
        RESULTS
        / "experiment12_live_learned_transition_errors.csv"
    )
    summary_path = (
        RESULTS
        / "experiment12_live_learned_transition_summary.csv"
    )

    live.to_csv(
        live_path,
        index=False,
    )

    live_errors = live.loc[
        live["run_ok"].eq(0)
    ].copy()

    live_errors.to_csv(
        errors_path,
        index=False,
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    print()
    print("=" * 148)
    print("EXPERIMENT 12 LIVE LEARNED-DYNAMICS SUMMARY")
    print("=" * 148)

    overall = summary.loc[
        summary["ordered_pair"].eq(
            "OVERALL"
        )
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
    print(
        f"Live backend errors: "
        f"{len(live_errors)}/{len(live)}"
    )

    print()
    print("LEARNED-TRANSITION SEARCH BY ORDERED PAIR")

    lp = summary.loc[
        summary["selector"].eq(
            "learned_transition_search"
        )
        & summary["ordered_pair"].ne(
            "OVERALL"
        )
    ]

    print(
        lp[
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
        transition_path,
        TRANSITION_MODEL_PATH,
        BURDEN_MODEL_PATH,
        state_mae_path,
        live_path,
        errors_path,
        summary_path,
    ]:
        print(f"  {path}")

    print()
    print(
        "Interpretation boundary: Experiment 12 learns recovery dynamics from "
        "verified transitions collected only on Experiment 09 training seeds. "
        "The live test uses held-out matched seeds. The model still operates "
        "inside the existing four-mechanism controlled simulator ontology."
    )


if __name__ == "__main__":
    main()
