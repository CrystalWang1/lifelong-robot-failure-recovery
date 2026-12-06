"""
Stage 2 Experiment 15A v2 — Burden-Only Horizon Adaptation

Self-contained with respect to Experiment 14/13.
Depends only on the already-working Experiment 07 and Experiment 09 infrastructure,
plus the frozen Experiment 10/12 models and Experiment 12 transition tuples.

Question
--------
Does fixing ONLY the residual-burden model's inability to represent 3 remaining
faults improve depth-3 learned-model search?

Frozen:
- transition model (Exp12)
- value model (Exp10)
- history representation
- search algorithm

Adapted:
- residual-burden model only

Run:
    py experiments\\15A_burden_horizon_adaptation_v2.py
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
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

EXP07_PATH = ROOT / "experiments" / "07_live_compound_execution.py"
EXP09_PATH = ROOT / "experiments" / "09_history_aware_search.py"

STAGE1_ROOT = ROOT.parent / "pybullet_failure_recover_mir250_ur5"

VALUE_PATH = MODELS / "stage2_transition_adapted_value_exp10.joblib"
TRANSITION_PATH = MODELS / "stage2_learned_transition_model_exp12.joblib"
ORIGINAL_BURDEN_PATH = MODELS / "stage2_residual_burden_model_exp12.joblib"
EXP12_TRANSITIONS = DATA / "experiment12_verified_transition_tuples.csv"

OUT_MODEL = MODELS / "stage2_residual_burden_model_exp15A.joblib"

ACTIONS = [
    "RETRY_MOTION",
    "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "RETRY_ARM_IK",
    "REACQUIRE_OBJECT",
]

JAM = "TRANSIENT_ACTUATOR_JAM"
IK = "TRANSIENT_IK_FAILURE"
TARGET = "POST_PLAN_TARGET_DISPLACEMENT"
LOSS = "POST_GRASP_OBJECT_LOSS"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train-trials-per-triple", type=int, default=5)
    p.add_argument("--test-trials-per-triple", type=int, default=5)
    p.add_argument("--train-seed", type=int, default=350027)
    p.add_argument("--test-seed", type=int, default=130027)
    p.add_argument("--model-seed", type=int, default=150027)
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
        raise RuntimeError(f"Stage1 Python missing: {py}")

    if os.environ.get("EXP15A_V2_REEXEC") == "1":
        raise RuntimeError("PyBullet unavailable after re-exec.")

    env = os.environ.copy()
    env["EXP15A_V2_REEXEC"] = "1"

    print(f"Re-running under Stage1 Python:\n  {py}\n")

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


def load_models():
    for p in [VALUE_PATH, TRANSITION_PATH, ORIGINAL_BURDEN_PATH]:
        if not p.exists():
            raise FileNotFoundError(p)

    vb = joblib.load(VALUE_PATH)
    tb = joblib.load(TRANSITION_PATH)
    bb = joblib.load(ORIGINAL_BURDEN_PATH)

    return {
        "value": vb["pipeline"],
        "features": list(vb["features"]),
        "transition": tb["pipeline"],
        "transition_ctx_cols": list(tb["context_columns"]),
        "transition_state_cols": list(tb["state_columns"]),
        "burden": bb["model"],
        "burden_ctx_cols": list(bb["context_columns"]),
        "burden_state_cols": list(bb["state_columns"]),
    }


def triple_families():
    triples = []
    for base in [(JAM, IK, TARGET), (JAM, IK, LOSS)]:
        triples.extend(itertools.permutations(base, 3))
    return list(triples)


def build_triple_episode(exp07, exp09, mod, args, features, triple, seed):
    exp07.safe_disconnect()
    rng = np.random.default_rng(seed)

    ctx = mod.setup_episode(args)

    h0 = exp09.observe_baseline(
        exp07, mod, ctx, features, args
    )

    state1 = exp09.inject_single_cue(
        exp07, mod, ctx, triple[0], rng, args
    )

    h1 = exp07.observe_state(
        mod, ctx, state1, features, args
    )

    state2 = exp09.extend_to_compound(
        exp07, mod, ctx, state1, triple[1], rng, args
    )

    h2 = exp07.observe_state(
        mod, ctx, state2, features, args
    )

    state3 = exp09.extend_to_compound(
        exp07, mod, ctx, state2, triple[2], rng, args
    )

    h3 = exp07.observe_state(
        mod, ctx, state3, features, args
    )

    context = exp09.history_vector(
        h0, h1, h3, features
    )

    return {
        "ctx": ctx,
        "episode_state": state3,
        "h0": h0,
        "h1": h1,
        "h2": h2,
        "h3": h3,
        "context": context,
    }


def make_transition_input(M, context, state, action):
    row = {}

    for c in M["transition_ctx_cols"]:
        key = c[len("ctx__"):] if c.startswith("ctx__") else c
        row[c] = float(context[key])

    for c in M["transition_state_cols"]:
        key = c[len("s__"):] if c.startswith("s__") else c
        row[c] = float(state[key])

    row["action"] = action

    cols = (
        M["transition_ctx_cols"]
        + M["transition_state_cols"]
        + ["action"]
    )

    return pd.DataFrame([row], columns=cols)


def predict_next(M, context, state, action):
    X = make_transition_input(M, context, state, action)
    y = M["transition"].predict(X)[0]

    return {
        f: float(v)
        for f, v in zip(M["features"], y)
    }


def make_burden_input(M, context, state):
    row = {}

    for c in M["burden_ctx_cols"]:
        key = c[len("ctx__"):] if c.startswith("ctx__") else c
        row[c] = float(context[key])

    for c in M["burden_state_cols"]:
        key = c[len("s__"):] if c.startswith("s__") else c
        row[c] = float(state[key])

    cols = M["burden_ctx_cols"] + M["burden_state_cols"]

    return pd.DataFrame([row], columns=cols)


def predict_burden(M, burden_model, context, state):
    X = make_burden_input(M, context, state)
    return float(burden_model.predict(X)[0])


def value_scores(M, state):
    rows = []

    for action in ACTIONS:
        row = {
            f: float(state[f])
            for f in M["features"]
        }
        row["recovery_skill"] = action
        rows.append(row)

    frame = pd.DataFrame(rows)
    probs = M["value"].predict_proba(frame)
    pos = list(M["value"].classes_).index(1)

    return {
        action: float(p)
        for action, p in zip(ACTIONS, probs[:, pos])
    }


def learned_depth3_search(M, burden_model, context, root_state):
    eps = 1e-12
    candidates = []

    v1 = value_scores(M, root_state)

    for a1 in ACTIONS:
        s1 = predict_next(
            M, context, root_state, a1
        )

        b1 = predict_burden(
            M, burden_model, context, s1
        )

        v2 = value_scores(M, s1)

        for a2 in ACTIONS:
            s2 = predict_next(
                M, context, s1, a2
            )

            b2 = predict_burden(
                M, burden_model, context, s2
            )

            v3 = value_scores(M, s2)

            for a3 in ACTIONS:
                s3 = predict_next(
                    M, context, s2, a3
                )

                b3 = predict_burden(
                    M, burden_model, context, s3
                )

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

    return [
        best["a1"],
        best["a2"],
        best["a3"],
    ]


def reconstruct_exp12_burden_rows(M):
    if not EXP12_TRANSITIONS.exists():
        raise FileNotFoundError(EXP12_TRANSITIONS)

    df = pd.read_csv(EXP12_TRANSITIONS)

    if "run_ok" in df.columns:
        df = df[df["run_ok"].eq(1)].copy()

    rows = []

    for _, r in df.iterrows():
        ctx_values = {}

        for c in M["burden_ctx_cols"]:
            if c not in r.index:
                raise RuntimeError(
                    f"Experiment12 transition data missing context column: {c}"
                )
            ctx_values[c] = float(r[c])

        cur = {
            "source": "exp12_current",
            "remaining": int(r["remaining_before"]),
            **ctx_values,
        }

        nxt = {
            "source": "exp12_next",
            "remaining": int(r["remaining_after"]),
            **ctx_values,
        }

        for c in M["burden_state_cols"]:
            f = c[len("s__"):] if c.startswith("s__") else c

            cur_source = f"s__{f}"
            nxt_source = f"sp__{f}"

            if cur_source not in r.index:
                raise RuntimeError(
                    f"Experiment12 transition data missing: {cur_source}"
                )

            if nxt_source not in r.index:
                raise RuntimeError(
                    f"Experiment12 transition data missing: {nxt_source}"
                )

            cur[c] = float(r[cur_source])
            nxt[c] = float(r[nxt_source])

        rows.extend([cur, nxt])

    return pd.DataFrame(rows)


def collect_verified_triple_burden_rows(
    exp07,
    exp09,
    mod,
    args,
    M,
    triples,
    trials,
    base_seed,
):
    rows = []
    errors = []

    total = len(triples) * trials
    done = 0

    for ti, triple in enumerate(triples):
        for trial in range(trials):
            seed = base_seed + ti * 10000 + trial
            exp07.safe_disconnect()

            try:
                ep = build_triple_episode(
                    exp07,
                    exp09,
                    mod,
                    args,
                    M["features"],
                    triple,
                    seed,
                )

                ctx = ep["ctx"]
                estate = ep["episode_state"]
                context = ep["context"]

                verified_states = [(3, ep["h3"])]

                for step, failure in enumerate(triple, start=1):
                    action = exp07.FAILURE_TO_ACTION[failure]

                    result = exp07.execute_credited_action(
                        mod,
                        ctx,
                        estate,
                        action,
                        args,
                    )

                    if int(result["fault_cleared"]) != 1:
                        raise RuntimeError(
                            f"Oracle training action failed: {action}"
                        )

                    obs = exp07.observe_state(
                        mod,
                        ctx,
                        estate,
                        M["features"],
                        args,
                    )

                    verified_states.append(
                        (3 - step, obs)
                    )

                for remaining, state in verified_states:
                    row = {
                        "source": "verified_triple_train",
                        "failure1": triple[0],
                        "failure2": triple[1],
                        "failure3": triple[2],
                        "matched_seed": int(seed),
                        "trial": int(trial),
                        "remaining": int(remaining),
                    }

                    for c in M["burden_ctx_cols"]:
                        key = c[len("ctx__"):] if c.startswith("ctx__") else c
                        row[c] = float(context[key])

                    for c in M["burden_state_cols"]:
                        key = c[len("s__"):] if c.startswith("s__") else c
                        row[c] = float(state[key])

                    rows.append(row)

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
                exp07.safe_disconnect()

            done += 1
            print(
                f"Training burden collection: {done}/{total}"
            )

    return pd.DataFrame(rows), pd.DataFrame(errors)


def train_adapted_burden(M, original_rows, triple_rows, seed):
    from sklearn.ensemble import RandomForestRegressor

    train = pd.concat(
        [original_rows, triple_rows],
        ignore_index=True,
        sort=False,
    )

    cols = (
        M["burden_ctx_cols"]
        + M["burden_state_cols"]
    )

    model = RandomForestRegressor(
        n_estimators=600,
        max_depth=12,
        min_samples_leaf=1,
        random_state=seed,
        n_jobs=-1,
    )

    model.fit(
        train[cols],
        train["remaining"].astype(float),
    )

    return model, train


def retention_summary(M, original_model, adapted_model, original_rows):
    cols = (
        M["burden_ctx_cols"]
        + M["burden_state_cols"]
    )

    X = original_rows[cols]
    y = original_rows["remaining"].to_numpy(dtype=float)

    rows = []

    for name, model in [
        ("original_burden", original_model),
        ("adapted_burden", adapted_model),
    ]:
        p = model.predict(X)

        rows.append(
            {
                "model": name,
                "n": len(y),
                "mae": float(
                    np.mean(np.abs(p - y))
                ),
                "rounded_accuracy": float(
                    np.mean(
                        np.rint(p).astype(int)
                        == y.astype(int)
                    )
                ),
            }
        )

    return pd.DataFrame(rows)


def heldout_burden_eval(
    exp07,
    exp09,
    mod,
    args,
    M,
    adapted_burden,
    triples,
    trials,
    base_seed,
):
    rows = []
    errors = []

    for ti, triple in enumerate(triples):
        for trial in range(trials):
            seed = base_seed + ti * 10000 + trial
            exp07.safe_disconnect()

            try:
                ep = build_triple_episode(
                    exp07,
                    exp09,
                    mod,
                    args,
                    M["features"],
                    triple,
                    seed,
                )

                ctx = ep["ctx"]
                estate = ep["episode_state"]
                context = ep["context"]

                verified_states = [(3, ep["h3"])]

                for step, failure in enumerate(triple, start=1):
                    action = exp07.FAILURE_TO_ACTION[failure]

                    result = exp07.execute_credited_action(
                        mod,
                        ctx,
                        estate,
                        action,
                        args,
                    )

                    if int(result["fault_cleared"]) != 1:
                        raise RuntimeError(
                            f"Held-out oracle action failed: {action}"
                        )

                    obs = exp07.observe_state(
                        mod,
                        ctx,
                        estate,
                        M["features"],
                        args,
                    )

                    verified_states.append(
                        (3 - step, obs)
                    )

                for remaining, state in verified_states:
                    for name, model in [
                        ("original_burden", M["burden"]),
                        ("adapted_burden", adapted_burden),
                    ]:
                        pred = predict_burden(
                            M,
                            model,
                            context,
                            state,
                        )

                        rows.append(
                            {
                                "model": name,
                                "failure1": triple[0],
                                "failure2": triple[1],
                                "failure3": triple[2],
                                "matched_seed": int(seed),
                                "trial": int(trial),
                                "true_remaining": int(remaining),
                                "predicted_burden": float(pred),
                                "abs_error": abs(
                                    float(pred)
                                    - float(remaining)
                                ),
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
                exp07.safe_disconnect()

    return pd.DataFrame(rows), pd.DataFrame(errors)


def run_live(
    exp07,
    exp09,
    mod,
    args,
    M,
    triple,
    seed,
    selector,
    burden_model,
):
    exp07.safe_disconnect()
    t0 = time.perf_counter()

    try:
        ep = build_triple_episode(
            exp07,
            exp09,
            mod,
            args,
            M["features"],
            triple,
            seed,
        )

        if selector == "oracle_engineered_depth3":
            plan = [
                exp07.FAILURE_TO_ACTION[f]
                for f in triple
            ]
        else:
            plan = learned_depth3_search(
                M,
                burden_model,
                ep["context"],
                ep["h3"],
            )

        selected = []
        clears = []

        for action in plan:
            result = exp07.execute_credited_action(
                mod,
                ep["ctx"],
                ep["episode_state"],
                action,
                args,
            )

            selected.append(action)
            clears.append(
                int(result["fault_cleared"])
            )

        success = int(
            len(
                ep["episode_state"]["active_failures"]
            ) == 0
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
            "live_triple_success": success,
            "runtime_s": time.perf_counter() - t0,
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
            n=("live_triple_success", "size"),
            live_triple_success=("live_triple_success", "mean"),
            step1_clear_rate=("step1_clear", "mean"),
            step2_clear_rate=("step2_clear", "mean"),
            step3_clear_rate=("step3_clear", "mean"),
            mean_runtime_s=("runtime_s", "mean"),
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
            live_triple_success=("live_triple_success", "mean"),
            step1_clear_rate=("step1_clear", "mean"),
            step2_clear_rate=("step2_clear", "mean"),
            step3_clear_rate=("step3_clear", "mean"),
            mean_runtime_s=("runtime_s", "mean"),
        )
        .reset_index()
    )

    return pd.concat(
        [overall, by_triple],
        ignore_index=True,
    )


def main():
    cli = parse_args()
    ensure_stage1_python()

    DATA.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    exp07 = load_script(
        EXP07_PATH,
        "exp07_exp15Av2",
    )

    exp09 = load_script(
        EXP09_PATH,
        "exp09_exp15Av2",
    )

    mod = exp07.load_stage1_module()
    stage1_args = exp07.stage1_args(
        mod,
        cli.gui,
    )

    M = load_models()
    triples = triple_families()

    print("=" * 132)
    print("STAGE 2 — EXPERIMENT 15A v2: BURDEN-ONLY HORIZON ADAPTATION")
    print("=" * 132)
    print(f"Ordered triples:             {len(triples)}")
    print(f"Training trials/triple:      {cli.train_trials_per_triple}")
    print(f"Held-out trials/triple:      {cli.test_trials_per_triple}")
    print("Transition model:            FROZEN")
    print("Value model:                 FROZEN")
    print("Only burden model retrained.\n")

    original_rows = reconstruct_exp12_burden_rows(M)

    triple_rows, train_errors = collect_verified_triple_burden_rows(
        exp07,
        exp09,
        mod,
        stage1_args,
        M,
        triples,
        cli.train_trials_per_triple,
        cli.train_seed,
    )

    if len(train_errors):
        print("\nTraining collection errors:")
        print(train_errors.to_string(index=False))
        raise RuntimeError(
            "Training collection had backend errors."
        )

    adapted_burden, combined = train_adapted_burden(
        M,
        original_rows,
        triple_rows,
        cli.model_seed,
    )

    joblib.dump(
        {
            "model": adapted_burden,
            "features": M["features"],
            "context_columns": M["burden_ctx_cols"],
            "state_columns": M["burden_state_cols"],
            "target": "remaining_fault_count",
            "adaptation": "Exp12 burden rows + verified triple burden states",
        },
        OUT_MODEL,
    )

    triple_rows_path = (
        DATA / "experiment15A_verified_triple_burden_states.csv"
    )
    combined_path = (
        DATA / "experiment15A_combined_burden_training_rows.csv"
    )

    triple_rows.to_csv(
        triple_rows_path,
        index=False,
    )
    combined.to_csv(
        combined_path,
        index=False,
    )

    retention = retention_summary(
        M,
        M["burden"],
        adapted_burden,
        original_rows,
    )

    retention_path = (
        RESULTS / "experiment15A_burden_retention_summary.csv"
    )

    retention.to_csv(
        retention_path,
        index=False,
    )

    heldout, heldout_errors = heldout_burden_eval(
        exp07,
        exp09,
        mod,
        stage1_args,
        M,
        adapted_burden,
        triples,
        cli.test_trials_per_triple,
        cli.test_seed,
    )

    if len(heldout_errors):
        print("\nHeld-out burden diagnostic errors:")
        print(heldout_errors.to_string(index=False))
        raise RuntimeError(
            "Held-out burden evaluation had backend errors."
        )

    heldout_path = (
        RESULTS / "experiment15A_heldout_burden_predictions.csv"
    )

    heldout.to_csv(
        heldout_path,
        index=False,
    )

    heldout_summary = (
        heldout.groupby(
            ["model", "true_remaining"]
        )
        .agg(
            n=("predicted_burden", "size"),
            mean_predicted_burden=("predicted_burden", "mean"),
            mean_abs_error=("abs_error", "mean"),
        )
        .reset_index()
    )

    heldout_summary_path = (
        RESULTS / "experiment15A_heldout_burden_summary.csv"
    )

    heldout_summary.to_csv(
        heldout_summary_path,
        index=False,
    )

    selectors = [
        ("oracle_engineered_depth3", None),
        ("learned_depth3_original_burden", M["burden"]),
        ("learned_depth3_adapted_burden", adapted_burden),
    ]

    live_rows = []

    total = (
        len(triples)
        * cli.test_trials_per_triple
        * len(selectors)
    )

    done = 0

    for ti, triple in enumerate(triples):
        for trial in range(cli.test_trials_per_triple):
            seed = (
                cli.test_seed
                + ti * 10000
                + trial
            )

            for selector, burden_model in selectors:
                row = run_live(
                    exp07,
                    exp09,
                    mod,
                    stage1_args,
                    M,
                    triple,
                    seed,
                    selector,
                    burden_model,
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
    summary = summarize_live(live)

    live_path = (
        RESULTS / "experiment15A_live_depth3_episodes.csv"
    )
    summary_path = (
        RESULTS / "experiment15A_live_depth3_summary.csv"
    )
    errors_path = (
        RESULTS / "experiment15A_live_depth3_errors.csv"
    )

    live.to_csv(
        live_path,
        index=False,
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    live_errors = live.loc[
        live["run_ok"].eq(0)
    ].copy()

    live_errors.to_csv(
        errors_path,
        index=False,
    )

    print()
    print("=" * 132)
    print("EXPERIMENT 15A BURDEN-ONLY ADAPTATION SUMMARY")
    print("=" * 132)

    print("\n1) ORIGINAL-DISTRIBUTION BURDEN RETENTION")
    print(retention.to_string(index=False))

    print("\n2) HELD-OUT TRUE-STATE BURDEN PREDICTIONS")
    print(heldout_summary.to_string(index=False))

    print("\n3) LIVE DEPTH-3 RECOVERY")

    overall = summary.loc[
        summary["ordered_triple"].eq("OVERALL")
    ].copy()

    order = {
        name: i
        for i, (name, _) in enumerate(selectors)
    }

    overall["_order"] = overall["selector"].map(order)

    overall = (
        overall.sort_values("_order")
        .drop(columns="_order")
    )

    print(overall.to_string(index=False))

    print(
        f"\nLive backend errors: "
        f"{len(live_errors)}/{len(live)}"
    )

    print("\nADAPTED-BURDEN SEARCH BY ORDERED TRIPLE")

    x = summary.loc[
        summary["selector"].eq(
            "learned_depth3_adapted_burden"
        )
        & summary["ordered_triple"].ne(
            "OVERALL"
        )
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
        triple_rows_path,
        combined_path,
        retention_path,
        heldout_path,
        heldout_summary_path,
        live_path,
        summary_path,
        errors_path,
    ]:
        print(f"  {p}")

    print(
        "\nInterpretation boundary: only the residual-burden model changed. "
        "Any live depth-3 improvement over the original-burden planner is "
        "therefore attributable to targeted horizon-aware burden adaptation "
        "within the same controlled simulator ontology."
    )


if __name__ == "__main__":
    main()
