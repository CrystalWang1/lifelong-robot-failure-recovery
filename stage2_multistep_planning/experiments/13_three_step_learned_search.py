"""
Stage 2 Experiment 13 — Zero-Shot Three-Step Compound Recovery

Purpose
-------
Test whether the frozen Stage 2 components learned only on one- and two-step
recovery generalize to a longer three-step recovery horizon.

No three-failure episodes are used to train the value, history, transition, or
burden models. The experiment evaluates new ordered triples in one continuous
PyBullet world.

Run:
    py experiments\\13_three_step_learned_search.py

Smoke test:
    py experiments\\13_three_step_learned_search.py --trials-per-triple 1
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
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
STAGE1_ROOT = ROOT.parent / "pybullet_failure_recover_mir250_ur5"

EXP07 = ROOT / "experiments" / "07_live_compound_execution.py"
EXP08 = ROOT / "experiments" / "08_oracle_order_ablation.py"
EXP09 = ROOT / "experiments" / "09_history_aware_search.py"

VALUE_PATH = MODELS / "stage2_transition_adapted_value_exp10.joblib"
HISTORY_PATH = MODELS / "stage2_history_order_model_exp09.joblib"
TRANSITION_PATH = MODELS / "stage2_learned_transition_model_exp12.joblib"
BURDEN_PATH = MODELS / "stage2_residual_burden_model_exp12.joblib"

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
    p.add_argument("--trials-per-triple", type=int, default=5)
    p.add_argument("--seed", type=int, default=130027)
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
        raise RuntimeError(f"Stage 1 Python not found: {py}")
    if os.environ.get("STAGE2_EXP13_REEXEC") == "1":
        raise RuntimeError("Re-executed under Stage 1 Python but PyBullet still cannot import.")
    print("PyBullet is not installed in the Stage 2 venv. Re-running Experiment 13 with the frozen Stage 1 venv:")
    print(f"  {py}\n")
    env = os.environ.copy()
    env["STAGE2_EXP13_REEXEC"] = "1"
    result = subprocess.run([str(py), str(Path(__file__).resolve()), *sys.argv[1:]], cwd=str(ROOT), env=env)
    raise SystemExit(result.returncode)


def load_script(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_models():
    for p in [VALUE_PATH, HISTORY_PATH, TRANSITION_PATH, BURDEN_PATH]:
        if not p.exists():
            raise FileNotFoundError(p)
    vb = joblib.load(VALUE_PATH)
    hb = joblib.load(HISTORY_PATH)
    tb = joblib.load(TRANSITION_PATH)
    bb = joblib.load(BURDEN_PATH)
    return {
        "value": vb["pipeline"],
        "features": list(vb["features"]),
        "history": hb["model"],
        "history_features": list(hb["history_features"]),
        "transition": tb["pipeline"],
        "t_ctx": list(tb["context_columns"]),
        "t_state": list(tb["state_columns"]),
        "burden": bb["model"],
        "b_ctx": list(bb["context_columns"]),
        "b_state": list(bb["state_columns"]),
    }


def triple_families():
    triples = []
    for base in [(JAM, IK, TARGET), (JAM, IK, LOSS)]:
        triples.extend(itertools.permutations(base, 3))
    return list(triples)


def build_triple(exp07, exp09, mod, args, features, triple, seed):
    exp07.safe_disconnect()
    rng = np.random.default_rng(seed)
    ctx = mod.setup_episode(args)
    h0 = exp09.observe_baseline(exp07, mod, ctx, features, args)
    s1 = exp09.inject_single_cue(exp07, mod, ctx, triple[0], rng, args)
    h1 = exp07.observe_state(mod, ctx, s1, features, args)
    s2 = exp09.extend_to_compound(exp07, mod, ctx, s1, triple[1], rng, args)
    h2 = exp07.observe_state(mod, ctx, s2, features, args)
    s3 = exp09.extend_to_compound(exp07, mod, ctx, s2, triple[2], rng, args)
    h3 = exp07.observe_state(mod, ctx, s3, features, args)
    # Frozen Exp09 schema: baseline, earliest cue, current full state.
    context = exp09.history_vector(h0, h1, h3, features)
    return {"ctx": ctx, "state": s3, "h0": h0, "h1": h1, "h2": h2, "h3": h3, "context": context}


def value_scores(pipe, state, features):
    frame = pd.DataFrame([{**{f: float(state[f]) for f in features}, "recovery_skill": a} for a in ACTIONS])
    probs = pipe.predict_proba(frame)
    pos = list(pipe.classes_).index(1)
    return {a: float(v) for a, v in zip(ACTIONS, probs[:, pos])}


def greedy_value(pipe, state, features):
    scores = value_scores(pipe, state, features)
    return max(ACTIONS, key=lambda a: (scores[a], a))


def batch_next(models, context, states, actions):
    rows = []
    for state, action in zip(states, actions):
        row = {}
        for c in models["t_ctx"]:
            row[c] = float(context[c[len("ctx__"):]])
        for c in models["t_state"]:
            row[c] = float(state[c[len("s__"):]])
        row["action"] = action
        rows.append(row)
    X = pd.DataFrame(rows, columns=models["t_ctx"] + models["t_state"] + ["action"])
    y = models["transition"].predict(X)
    return [{f: float(v) for f, v in zip(models["features"], row)} for row in y]


def batch_burden(models, context, states):
    rows = []
    for state in states:
        row = {}
        for c in models["b_ctx"]:
            row[c] = float(context[c[len("ctx__"):]])
        for c in models["b_state"]:
            row[c] = float(state[c[len("s__"):]])
        rows.append(row)
    X = pd.DataFrame(rows, columns=models["b_ctx"] + models["b_state"])
    return models["burden"].predict(X).astype(float)


def learned_depth3(models, context, root):
    """Enumerate all 64 plans using frozen Exp12 learned dynamics; no hidden order."""
    eps = 1e-12
    root_v = value_scores(models["value"], root, models["features"])

    # depth 1
    s1 = batch_next(models, context, [root] * 4, ACTIONS)
    b1 = batch_burden(models, context, s1)
    v1maps = [value_scores(models["value"], s, models["features"]) for s in s1]

    p2, st2, ac2 = [], [], []
    for i, a1 in enumerate(ACTIONS):
        for a2 in ACTIONS:
            p2.append((a1, a2, float(b1[i]), root_v[a1], v1maps[i][a2]))
            st2.append(s1[i]); ac2.append(a2)
    s2 = batch_next(models, context, st2, ac2)
    b2 = batch_burden(models, context, s2)
    v2maps = [value_scores(models["value"], s, models["features"]) for s in s2]

    p3, st3, ac3 = [], [], []
    for i, (a1, a2, bb1, vv1, vv2) in enumerate(p2):
        for a3 in ACTIONS:
            p3.append([a1, a2, a3, bb1, float(b2[i]), vv1, vv2, v2maps[i][a3]])
            st3.append(s2[i]); ac3.append(a3)
    s3 = batch_next(models, context, st3, ac3)
    b3 = batch_burden(models, context, s3)

    scored = []
    for i, p in enumerate(p3):
        a1, a2, a3, bb1, bb2, vv1, vv2, vv3 = p
        logv = math.log(max(vv1, eps)) + math.log(max(vv2, eps)) + math.log(max(vv3, eps))
        scored.append((float(b3[i]), bb2, bb1, -logv, a1, a2, a3))
    scored.sort()
    best = scored[0]
    return [best[4], best[5], best[6]]


def observation_depth3(exp08, value, state, features):
    eps = 1e-12
    root_v = value_scores(value, state, features)
    plans = []
    for a1 in ACTIONS:
        s1 = exp08.apply_observation_action(state, a1)
        v2 = value_scores(value, s1, features)
        for a2 in ACTIONS:
            s2 = exp08.apply_observation_action(s1, a2)
            v3 = value_scores(value, s2, features)
            for a3 in ACTIONS:
                s3 = exp08.apply_observation_action(s2, a3)
                residual = float(exp08.observable_failure_score(s3))
                logv = math.log(max(root_v[a1], eps)) + math.log(max(v2[a2], eps)) + math.log(max(v3[a3], eps))
                plans.append((residual, -logv, a1, a2, a3))
    plans.sort()
    b = plans[0]
    return [b[2], b[3], b[4]]


def history_first(models, exp09, ep, features):
    hv = exp09.history_vector(ep["h0"], ep["h1"], ep["h3"], features)
    cols = models["history_features"]
    X = pd.DataFrame([[hv[c] for c in cols]], columns=cols)
    return str(models["history"].predict(X)[0])


def run_episode(exp07, exp08, exp09, mod, args, models, triple, seed, selector):
    exp07.safe_disconnect()
    t0 = time.perf_counter()
    features = models["features"]
    try:
        ep = build_triple(exp07, exp09, mod, args, features, triple, seed)
        ctx, estate, root = ep["ctx"], ep["state"], ep["h3"]

        if selector == "oracle_engineered_depth3":
            plan = [exp07.FAILURE_TO_ACTION[f] for f in triple]
        elif selector == "learned_transition_depth3":
            plan = learned_depth3(models, ep["context"], root)
        elif selector == "history_reactive_pairtrained":
            plan = [history_first(models, exp09, ep, features), None, None]
        elif selector == "observation_only_depth3":
            plan = observation_depth3(exp08, models["value"], root, features)
        elif selector == "myopic_adapted_value":
            plan = [None, None, None]
        else:
            raise RuntimeError(selector)

        actions, clears = [], []
        for step in range(3):
            current = exp07.observe_state(mod, ctx, estate, features, args)
            if selector == "myopic_adapted_value" or (selector == "history_reactive_pairtrained" and step >= 1):
                action = greedy_value(models["value"], current, features)
            else:
                action = plan[step]
            res = exp07.execute_credited_action(mod, ctx, estate, action, args)
            actions.append(action); clears.append(int(res["fault_cleared"]))

        return {
            "run_ok": 1, "error": "", "selector": selector,
            "failure1": triple[0], "failure2": triple[1], "failure3": triple[2],
            "expected_action1": exp07.FAILURE_TO_ACTION[triple[0]],
            "expected_action2": exp07.FAILURE_TO_ACTION[triple[1]],
            "expected_action3": exp07.FAILURE_TO_ACTION[triple[2]],
            "selected_action1": actions[0], "selected_action2": actions[1], "selected_action3": actions[2],
            "step1_clear": clears[0], "step2_clear": clears[1], "step3_clear": clears[2],
            "live_triple_success": int(len(estate["active_failures"]) == 0),
            "remaining_failures": "|".join(estate["active_failures"]),
            "runtime_s": time.perf_counter() - t0,
        }
    except Exception as exc:
        return {
            "run_ok": 0, "error": f"{type(exc).__name__}: {exc}", "selector": selector,
            "failure1": triple[0], "failure2": triple[1], "failure3": triple[2],
            "expected_action1": exp07.FAILURE_TO_ACTION[triple[0]],
            "expected_action2": exp07.FAILURE_TO_ACTION[triple[1]],
            "expected_action3": exp07.FAILURE_TO_ACTION[triple[2]],
            "selected_action1": "", "selected_action2": "", "selected_action3": "",
            "step1_clear": np.nan, "step2_clear": np.nan, "step3_clear": np.nan,
            "live_triple_success": np.nan, "remaining_failures": "",
            "runtime_s": time.perf_counter() - t0,
        }
    finally:
        exp07.safe_disconnect()


def summarize(df):
    good = df.loc[df["run_ok"].eq(1)].copy()
    overall = good.groupby("selector").agg(
        n=("live_triple_success", "size"),
        live_triple_success=("live_triple_success", "mean"),
        step1_clear_rate=("step1_clear", "mean"),
        step2_clear_rate=("step2_clear", "mean"),
        step3_clear_rate=("step3_clear", "mean"),
        mean_runtime_s=("runtime_s", "mean"),
    ).reset_index()
    overall.insert(1, "ordered_triple", "OVERALL")
    good["ordered_triple"] = good["failure1"] + " -> " + good["failure2"] + " -> " + good["failure3"]
    by = good.groupby(["selector", "ordered_triple"]).agg(
        n=("live_triple_success", "size"),
        live_triple_success=("live_triple_success", "mean"),
        step1_clear_rate=("step1_clear", "mean"),
        step2_clear_rate=("step2_clear", "mean"),
        step3_clear_rate=("step3_clear", "mean"),
        mean_runtime_s=("runtime_s", "mean"),
    ).reset_index()
    return pd.concat([overall, by], ignore_index=True)


def main():
    cli = parse_args()
    ensure_stage1_python()
    RESULTS.mkdir(parents=True, exist_ok=True)

    exp07 = load_script(EXP07, "exp07_for_exp13")
    exp08 = load_script(EXP08, "exp08_for_exp13")
    exp09 = load_script(EXP09, "exp09_for_exp13")
    mod = exp07.load_stage1_module()
    args = exp07.stage1_args(mod, cli.gui)
    models = load_models()

    triples = triple_families()
    selectors = [
        "oracle_engineered_depth3",
        "learned_transition_depth3",
        "history_reactive_pairtrained",
        "observation_only_depth3",
        "myopic_adapted_value",
    ]

    print("=" * 156)
    print("STAGE 2 — EXPERIMENT 13: ZERO-SHOT THREE-STEP COMPOUND RECOVERY")
    print("=" * 156)
    print(f"Ordered triple families:       {len(triples)}")
    print(f"Trials per triple:             {cli.trials_per_triple}")
    print(f"Selectors:                     {len(selectors)}")
    print(f"Total live PyBullet episodes:  {len(triples) * cli.trials_per_triple * len(selectors)}")
    print("Three-failure training data:    NONE")
    print()

    rows = []
    for ti, triple in enumerate(triples):
        print("-" * 156)
        print(f"{triple[0]} -> {triple[1]} -> {triple[2]}")
        for trial in range(cli.trials_per_triple):
            seed = cli.seed + ti * 10000 + trial
            for selector in selectors:
                row = run_episode(exp07, exp08, exp09, mod, args, models, triple, seed, selector)
                row["trial"] = trial; row["matched_seed"] = seed
                rows.append(row)
                print(
                    f"  trial={trial:02d} seed={seed} {selector:31s} "
                    f"a1={row['selected_action1']:31s} a2={row['selected_action2']:31s} "
                    f"a3={row['selected_action3']:31s} success={row['live_triple_success']} "
                    f"{'OK' if row['run_ok'] else 'ERROR'}"
                )

    df = pd.DataFrame(rows)
    summary = summarize(df)
    episodes_path = RESULTS / "experiment13_live_three_step_episodes.csv"
    errors_path = RESULTS / "experiment13_live_three_step_errors.csv"
    summary_path = RESULTS / "experiment13_live_three_step_summary.csv"
    df.to_csv(episodes_path, index=False)
    errors = df.loc[df["run_ok"].eq(0)].copy()
    errors.to_csv(errors_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 156)
    print("EXPERIMENT 13 LIVE THREE-STEP SUMMARY")
    print("=" * 156)
    overall = summary.loc[summary["ordered_triple"].eq("OVERALL")].copy()
    order = {s: i for i, s in enumerate(selectors)}
    overall["_order"] = overall["selector"].map(order)
    overall = overall.sort_values(["_order", "selector"]).drop(columns="_order")
    print(overall.to_string(index=False))
    print(f"\nLive backend errors: {len(errors)}/{len(df)}")

    print("\nLEARNED-TRANSITION DEPTH-3 SEARCH BY ORDERED TRIPLE")
    lp = summary.loc[
        summary["selector"].eq("learned_transition_depth3")
        & summary["ordered_triple"].ne("OVERALL")
    ]
    print(lp[[
        "ordered_triple", "n", "live_triple_success",
        "step1_clear_rate", "step2_clear_rate", "step3_clear_rate"
    ]].to_string(index=False))

    print("\nSaved:")
    for p in [episodes_path, errors_path, summary_path]:
        print(f"  {p}")

    print(
        "\nInterpretation boundary: Experiment 13 is a zero-shot horizon-extension stress test. "
        "All learned components were trained only on shorter-horizon recovery experience. "
        "The three-failure tasks remain within the same controlled four-mechanism ontology."
    )


if __name__ == "__main__":
    main()
