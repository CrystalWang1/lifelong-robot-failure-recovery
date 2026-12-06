"""
Stage 2 Experiment 15F — Joint Recovery-State Transition Model

Purpose
-------
Experiment 15D showed that exact repair of a few decision-critical features can
greatly improve depth-3 planning. Experiment 15E showed that independent learned
post-hoc correctors can reduce pointwise MAE while making planning worse.

15F tests whether the key requirement is COHERENT JOINT prediction of a compact
recovery-progress state.

Joint block
-----------
1. repeated_no_progress_flag
2. no_progress_count
3. estimated_shift_m_filled
4. last_action_changed_state
5. state_change_magnitude
6. ik_failed

Design
------
- Freeze the Exp15B rollout-adapted transition as the base world model.
- Train ONE multi-output RandomForestRegressor with shared trees to predict all
  six recovery-state variables jointly.
- Inputs at inference are deployable:
    current 18-feature state
    frozen Exp15B predicted next 18-feature state
    chosen recovery action
- Replace only these six outputs in the Exp15B next-state prediction.
- Keep the other 12 Exp15B transition outputs unchanged.
- Compare base Exp15B, joint 15F, and exact semantic transition ceiling.

Run
---
py experiments\\15F_joint_recovery_state_transition.py
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
DATA = ROOT / "data"

EXP07_PATH = ROOT / "experiments" / "07_live_compound_execution.py"
EXP09_PATH = ROOT / "experiments" / "09_history_aware_search.py"
EXP15A_PATH = ROOT / "experiments" / "15A_burden_horizon_adaptation_v2.py"
EXP15D_PATH = ROOT / "experiments" / "15D_decision_critical_feature_repair_diagnostic_v4.py"

STAGE1_ROOT = ROOT.parent / "pybullet_failure_recover_mir250_ur5"

BASE_TRANSITION_PATH = MODELS / "stage2_rollout_adapted_transition_exp15B.joblib"
ADAPTED_BURDEN_PATH = MODELS / "stage2_residual_burden_model_exp15A.joblib"
TRAIN_ROWS_PATH = DATA / "experiment15B_combined_transition_training_rows.csv"
EXP12_ROWS_PATH = DATA / "experiment12_verified_transition_tuples.csv"
OUT_MODEL_PATH = MODELS / "stage2_joint_recovery_state_transition_exp15F.joblib"

JOINT_FEATURES = [
    "repeated_no_progress_flag",
    "no_progress_count",
    "estimated_shift_m_filled",
    "last_action_changed_state",
    "state_change_magnitude",
    "ik_failed",
]
BINARY_FEATURES = {
    "repeated_no_progress_flag",
    "last_action_changed_state",
    "ik_failed",
}
COUNT_FEATURES = {"no_progress_count"}
NONNEGATIVE_FEATURES = {
    "no_progress_count",
    "estimated_shift_m_filled",
    "state_change_magnitude",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--trials-per-triple", type=int, default=5)
    p.add_argument("--test-seed", type=int, default=130027)
    p.add_argument("--gui", action="store_true")
    p.add_argument("--skip-live", action="store_true")
    p.add_argument("--n-estimators", type=int, default=500)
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

    if os.environ.get("EXP15F_REEXEC") == "1":
        raise RuntimeError("PyBullet unavailable after re-exec.")

    env = os.environ.copy()
    env["EXP15F_REEXEC"] = "1"
    print(f"Re-running under Stage1 Python:\n  {py}\n")
    r = subprocess.run(
        [str(py), str(Path(__file__).resolve()), *sys.argv[1:]],
        cwd=str(ROOT),
        env=env,
    )
    raise SystemExit(r.returncode)


def load_module(path: Path, name: str):
    if not path.exists():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def get_artifact_pipeline(artifact):
    if isinstance(artifact, dict):
        for key in ("pipeline", "model", "transition", "estimator"):
            obj = artifact.get(key)
            if hasattr(obj, "predict"):
                return obj
    if hasattr(artifact, "predict"):
        return artifact
    raise KeyError("Could not locate a predict-capable transition model.")


def feature_names(M):
    f = M["features"]
    return list(f.keys()) if isinstance(f, dict) else list(f)


def load_models(base):
    M = base.load_models()

    trans_art = joblib.load(BASE_TRANSITION_PATH)
    M["transition"] = get_artifact_pipeline(trans_art)

    b_art = joblib.load(ADAPTED_BURDEN_PATH)
    if isinstance(b_art, dict):
        burden = b_art.get("model", b_art.get("pipeline"))
    else:
        burden = b_art
    if burden is None:
        raise RuntimeError("Could not load adapted Exp15A burden model.")

    return M, burden


def resolve_base_input_columns(df, pipeline):
    names = getattr(pipeline, "feature_names_in_", None)
    if names is not None:
        names = list(names)
        if all(c in df.columns for c in names):
            return names

    if hasattr(pipeline, "named_steps"):
        for step in pipeline.named_steps.values():
            names = getattr(step, "feature_names_in_", None)
            if names is not None:
                names = list(names)
                if all(c in df.columns for c in names):
                    return names

    cols = [
        c for c in df.columns
        if c.startswith("ctx__") or c.startswith("s__") or c == "action"
    ]
    if not cols:
        raise RuntimeError("Could not infer Exp15B transition input columns.")
    return cols


def predict_base_matrix(pipeline, df, input_cols, n_features):
    pred = np.asarray(pipeline.predict(df[input_cols]), dtype=float)
    if pred.ndim == 1:
        pred = pred.reshape(-1, 1)
    if pred.shape[1] != n_features:
        raise RuntimeError(
            f"Base transition predicted {pred.shape[1]} outputs; expected {n_features}."
        )
    return pred


def require_schema(df, fnames):
    missing = []
    for f in fnames:
        if f"s__{f}" not in df.columns:
            missing.append(f"s__{f}")
        if f"sp__{f}" not in df.columns:
            missing.append(f"sp__{f}")
    if "action" not in df.columns:
        missing.append("action")
    if missing:
        raise RuntimeError(
            "Expected Exp15B s__/sp__ schema. Missing:\n  "
            + "\n  ".join(missing)
        )


def joint_input_frame(current_matrix, base_pred_matrix, fnames, actions):
    X = pd.DataFrame()
    for j, f in enumerate(fnames):
        X[f"cur__{f}"] = current_matrix[:, j]
    for j, f in enumerate(fnames):
        X[f"base_next__{f}"] = base_pred_matrix[:, j]
    X["action"] = pd.Series(actions).astype(str).values
    return X


def train_joint_model(df, base_pipeline, base_input_cols, fnames, n_estimators):
    require_schema(df, fnames)

    current = np.column_stack([
        df[f"s__{f}"].astype(float).values for f in fnames
    ])
    base_pred = predict_base_matrix(
        base_pipeline, df, base_input_cols, len(fnames)
    )
    X = joint_input_frame(current, base_pred, fnames, df["action"].values)

    Y = np.column_stack([
        df[f"sp__{f}"].astype(float).values for f in JOINT_FEATURES
    ])

    pre = ColumnTransformer(
        [("action", OneHotEncoder(handle_unknown="ignore"), ["action"])],
        remainder="passthrough",
    )

    joint = Pipeline([
        ("pre", pre),
        ("rf", RandomForestRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=1,
            random_state=150627,
            n_jobs=-1,
            max_features=1.0,
        )),
    ])
    joint.fit(X, Y)
    return joint


def postprocess_joint(values):
    out = np.asarray(values, dtype=float).copy()
    for j, f in enumerate(JOINT_FEATURES):
        if f in BINARY_FEATURES:
            out[j] = float(np.clip(np.rint(out[j]), 0, 1))
        elif f in COUNT_FEATURES:
            out[j] = float(max(0, np.rint(out[j])))
        elif f in NONNEGATIVE_FEATURES:
            out[j] = float(max(0.0, out[j]))
    return out


def native_state_vector(v4, state, fnames):
    return np.asarray([
        v4.get_feature(state, f, i, fnames)
        for i, f in enumerate(fnames)
    ], dtype=float)


def set_native_feature(v4, state, fname, idx, value, fnames):
    out = copy.deepcopy(state)

    if isinstance(out, tuple):
        items = list(out)
        for j in range(len(items) - 1, -1, -1):
            candidate = copy.deepcopy(items[j])
            if v4._set_in_container(candidate, fname, idx, value, fnames):
                items[j] = candidate
                return type(out)(items)
        raise KeyError(fname)

    if not v4._set_in_container(out, fname, idx, value, fnames):
        raise KeyError(fname)
    return out


def apply_joint_model(v4, joint_model, current_state, base_next_state, action, fnames):
    cur = native_state_vector(v4, current_state, fnames).reshape(1, -1)
    base_next = native_state_vector(v4, base_next_state, fnames).reshape(1, -1)
    X = joint_input_frame(cur, base_next, fnames, [action])

    pred = postprocess_joint(
        np.asarray(joint_model.predict(X), dtype=float).reshape(-1)
    )

    out = base_next_state
    for j, f in enumerate(JOINT_FEATURES):
        idx = fnames.index(f)
        out = set_native_feature(v4, out, f, idx, pred[j], fnames)
    return out


def learned_step(base, M, context, state, action):
    return base.predict_next(M, context, state, action)


def joint_step(base, v4, M, joint_model, context, state, action, fnames):
    base_next = learned_step(base, M, context, state, action)
    return apply_joint_model(
        v4, joint_model, state, base_next, action, fnames
    )


def search_model(
    base, v4, M, burden_model, joint_model,
    context, root_state, exact_tree, mode,
):
    eps = 1e-12
    actions = list(base.ACTIONS)
    fnames = feature_names(M)
    candidates = []

    v1 = base.value_scores(M, root_state)

    for a1 in actions:
        if mode == "exact":
            s1 = exact_tree[(a1,)][1]
        elif mode == "joint":
            s1 = joint_step(
                base, v4, M, joint_model, context, root_state, a1, fnames
            )
        else:
            s1 = learned_step(base, M, context, root_state, a1)

        b1 = base.predict_burden(M, burden_model, context, s1)
        v2 = base.value_scores(M, s1)

        for a2 in actions:
            if mode == "exact":
                s2 = exact_tree[(a1, a2)][1]
            elif mode == "joint":
                s2 = joint_step(
                    base, v4, M, joint_model, context, s1, a2, fnames
                )
            else:
                s2 = learned_step(base, M, context, s1, a2)

            b2 = base.predict_burden(M, burden_model, context, s2)
            v3 = base.value_scores(M, s2)

            for a3 in actions:
                if mode == "exact":
                    s3 = exact_tree[(a1, a2, a3)][1]
                elif mode == "joint":
                    s3 = joint_step(
                        base, v4, M, joint_model, context, s2, a3, fnames
                    )
                else:
                    s3 = learned_step(base, M, context, s2, a3)

                b3 = base.predict_burden(M, burden_model, context, s3)

                value_log_score = (
                    math.log(max(v1[a1], eps))
                    + math.log(max(v2[a2], eps))
                    + math.log(max(v3[a3], eps))
                )

                candidates.append({
                    "a1": a1, "a2": a2, "a3": a3,
                    "b1": float(b1), "b2": float(b2), "b3": float(b3),
                    "value_log_score": float(value_log_score),
                })

    candidates.sort(key=lambda r: (
        r["b3"], r["b2"], r["b1"], -r["value_log_score"],
        r["a1"], r["a2"], r["a3"],
    ))
    best = candidates[0]
    return [best["a1"], best["a2"], best["a3"]], candidates


def find_rank(candidates, oracle):
    for i, r in enumerate(candidates, 1):
        if [r["a1"], r["a2"], r["a3"]] == list(oracle):
            return i, r
    raise RuntimeError("Oracle plan not found.")


def evaluate_transition_rows(
    df, base_pipeline, base_input_cols, joint_model, fnames
):
    require_schema(df, fnames)

    current = np.column_stack([
        df[f"s__{f}"].astype(float).values for f in fnames
    ])
    true_next = np.column_stack([
        df[f"sp__{f}"].astype(float).values for f in fnames
    ])
    base_pred = predict_base_matrix(
        base_pipeline, df, base_input_cols, len(fnames)
    )

    X = joint_input_frame(
        current, base_pred, fnames, df["action"].astype(str).values
    )
    jp = np.asarray(joint_model.predict(X), dtype=float)
    for i in range(len(jp)):
        jp[i, :] = postprocess_joint(jp[i, :])

    joint_full = base_pred.copy()
    for k, f in enumerate(JOINT_FEATURES):
        joint_full[:, fnames.index(f)] = jp[:, k]

    rows = []
    for name, pred in [
        ("base_exp15B", base_pred),
        ("joint6_exp15F", joint_full),
    ]:
        ae = np.abs(pred - true_next)
        row = {
            "model": name,
            "n": len(df),
            "mean_feature_mae": float(ae.mean()),
            "median_row_mae": float(np.median(ae.mean(axis=1))),
            "p90_row_mae": float(np.quantile(ae.mean(axis=1), .90)),
        }
        for f in JOINT_FEATURES:
            row[f"mae__{f}"] = float(ae[:, fnames.index(f)].mean())
        rows.append(row)

    return pd.DataFrame(rows)


def evaluate_depth3_ranking(
    base, e07, e09, v4, mod, stage1_args,
    M, burden_model, joint_model, triples, trials, seed0,
):
    rows, errors = [], []
    total = len(triples) * trials
    done = 0

    for ti, triple in enumerate(triples):
        for trial in range(trials):
            seed = seed0 + ti * 10000 + trial
            e07.safe_disconnect()

            try:
                ep = base.build_triple_episode(
                    e07, e09, mod, stage1_args, M["features"], triple, seed
                )
                oracle = [e07.FAILURE_TO_ACTION[f] for f in triple]
                exact_tree = v4.build_exact_tree(
                    base, e07, mod, stage1_args, M, ep["episode_state"]
                )

                for mode in ("base", "joint", "exact"):
                    plan, candidates = search_model(
                        base, v4, M, burden_model, joint_model,
                        ep["context"], ep["h3"], exact_tree, mode
                    )
                    rank, oracle_row = find_rank(candidates, oracle)
                    chosen = candidates[0]

                    rows.append({
                        "selector": {
                            "base": "base_exp15B",
                            "joint": "joint6_exp15F",
                            "exact": "exact_semantic_ceiling",
                        }[mode],
                        "seed": seed,
                        "failure1": triple[0],
                        "failure2": triple[1],
                        "failure3": triple[2],
                        "oracle_rank": rank,
                        "oracle_top1": int(rank <= 1),
                        "oracle_top3": int(rank <= 3),
                        "oracle_top5": int(rank <= 5),
                        "oracle_top10": int(rank <= 10),
                        "oracle_b1": oracle_row["b1"],
                        "oracle_b2": oracle_row["b2"],
                        "oracle_b3": oracle_row["b3"],
                        "chosen_b1": chosen["b1"],
                        "chosen_b2": chosen["b2"],
                        "chosen_b3": chosen["b3"],
                        "chosen_a1": plan[0],
                        "chosen_a2": plan[1],
                        "chosen_a3": plan[2],
                    })

            except Exception as ex:
                errors.append({
                    "phase": "depth3_ranking",
                    "seed": seed,
                    "failure1": triple[0],
                    "failure2": triple[1],
                    "failure3": triple[2],
                    "error": f"{type(ex).__name__}: {ex}",
                    "traceback": traceback.format_exc(),
                })
            finally:
                e07.safe_disconnect()

            done += 1
            print(f"Depth-3 ranking: {done}/{total}", flush=True)

    return pd.DataFrame(rows), pd.DataFrame(errors)


def summarize_ranking(df):
    return (
        df.groupby("selector")
        .agg(
            n=("oracle_rank", "size"),
            oracle_top1_rate=("oracle_top1", "mean"),
            oracle_top3_rate=("oracle_top3", "mean"),
            oracle_top5_rate=("oracle_top5", "mean"),
            oracle_top10_rate=("oracle_top10", "mean"),
            mean_oracle_rank=("oracle_rank", "mean"),
            median_oracle_rank=("oracle_rank", "median"),
            mean_oracle_b3=("oracle_b3", "mean"),
            mean_chosen_b3=("chosen_b3", "mean"),
        )
        .reset_index()
    )


def run_live_one(
    selector, base, e07, e09, v4, mod, stage1_args,
    M, burden_model, joint_model, triple, seed,
):
    e07.safe_disconnect()
    t0 = time.perf_counter()

    try:
        ep = base.build_triple_episode(
            e07, e09, mod, stage1_args, M["features"], triple, seed
        )
        exact_tree = v4.build_exact_tree(
            base, e07, mod, stage1_args, M, ep["episode_state"]
        )

        mode = {
            "base_exp15B": "base",
            "joint6_exp15F": "joint",
            "exact_semantic_ceiling": "exact",
        }[selector]

        plan, _ = search_model(
            base, v4, M, burden_model, joint_model,
            ep["context"], ep["h3"], exact_tree, mode
        )

        clears = []
        for action in plan:
            result = e07.execute_credited_action(
                mod, ep["ctx"], ep["episode_state"], action, stage1_args
            )
            clears.append(int(result["fault_cleared"]))

        return {
            "run_ok": 1,
            "error": "",
            "selector": selector,
            "seed": seed,
            "failure1": triple[0],
            "failure2": triple[1],
            "failure3": triple[2],
            "selected_action1": plan[0],
            "selected_action2": plan[1],
            "selected_action3": plan[2],
            "step1_clear": clears[0],
            "step2_clear": clears[1],
            "step3_clear": clears[2],
            "live_triple_success": int(
                len(ep["episode_state"]["active_failures"]) == 0
            ),
            "runtime_s": time.perf_counter() - t0,
        }

    except Exception as ex:
        return {
            "run_ok": 0,
            "error": f"{type(ex).__name__}: {ex}",
            "traceback": traceback.format_exc(),
            "selector": selector,
            "seed": seed,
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
        e07.safe_disconnect()


def evaluate_live(
    base, e07, e09, v4, mod, stage1_args,
    M, burden_model, joint_model, triples, trials, seed0,
):
    selectors = [
        "base_exp15B",
        "joint6_exp15F",
        "exact_semantic_ceiling",
    ]
    rows = []
    total = len(selectors) * len(triples) * trials
    done = 0

    for selector in selectors:
        for ti, triple in enumerate(triples):
            for trial in range(trials):
                seed = seed0 + ti * 10000 + trial
                rows.append(
                    run_live_one(
                        selector, base, e07, e09, v4, mod, stage1_args,
                        M, burden_model, joint_model, triple, seed
                    )
                )
                done += 1
                if done % 20 == 0 or done == total:
                    print(f"Depth-3 live: {done}/{total}", flush=True)

    return pd.DataFrame(rows)


def summarize_live(df):
    good = df[df["run_ok"].eq(1)].copy()
    return (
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


def main():
    cli = parse_args()
    ensure_pybullet()

    RESULTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    base = load_module(EXP15A_PATH, "exp15A_for_exp15F")
    e07 = load_module(EXP07_PATH, "exp07_for_exp15F")
    e09 = load_module(EXP09_PATH, "exp09_for_exp15F")
    v4 = load_module(EXP15D_PATH, "exp15D_v4_for_exp15F")

    mod = e07.load_stage1_module()
    stage1_args = e07.stage1_args(mod, cli.gui)

    M, burden_model = load_models(base)
    fnames = feature_names(M)
    triples = base.triple_families()

    if not TRAIN_ROWS_PATH.exists():
        raise FileNotFoundError(TRAIN_ROWS_PATH)

    train_df = pd.read_csv(TRAIN_ROWS_PATH)
    require_schema(train_df, fnames)
    base_input_cols = resolve_base_input_columns(
        train_df, M["transition"]
    )

    print("=" * 150)
    print("STAGE 2 — EXPERIMENT 15F: JOINT RECOVERY-STATE TRANSITION MODEL")
    print("=" * 150)
    print(f"Training rows:              {len(train_df)}")
    print(f"Base transition inputs:     {len(base_input_cols)}")
    print(f"Joint outputs:              {len(JOINT_FEATURES)}")
    for f in JOINT_FEATURES:
        print(f"  {f} -> sp__{f}")
    print(f"Random forest trees:        {cli.n_estimators}")
    print()

    joint_model = train_joint_model(
        train_df, M["transition"], base_input_cols, fnames, cli.n_estimators
    )

    joblib.dump({
        "experiment": "15F",
        "joint_features": JOINT_FEATURES,
        "feature_names": fnames,
        "base_transition_path": str(BASE_TRANSITION_PATH),
        "base_input_columns": base_input_cols,
        "joint_model": joint_model,
        "inference_inputs": (
            "current 18-feature state + frozen Exp15B predicted next "
            "18-feature state + chosen recovery action"
        ),
        "oracle_used_at_inference": False,
    }, OUT_MODEL_PATH)

    retention_df = pd.DataFrame()
    retention_path = RESULTS / "experiment15F_transition_retention_summary.csv"

    if EXP12_ROWS_PATH.exists():
        exp12_df = pd.read_csv(EXP12_ROWS_PATH)
        try:
            require_schema(exp12_df, fnames)
            exp12_inputs = resolve_base_input_columns(
                exp12_df, M["transition"]
            )
            retention_df = evaluate_transition_rows(
                exp12_df, M["transition"], exp12_inputs, joint_model, fnames
            )
        except Exception as ex:
            retention_df = pd.DataFrame([{
                "model": "RETENTION_DIAGNOSTIC_UNAVAILABLE",
                "n": 0,
                "mean_feature_mae": np.nan,
                "median_row_mae": np.nan,
                "p90_row_mae": np.nan,
                "error": f"{type(ex).__name__}: {ex}",
            }])

    retention_df.to_csv(retention_path, index=False)

    rank_df, rank_errors = evaluate_depth3_ranking(
        base, e07, e09, v4, mod, stage1_args,
        M, burden_model, joint_model,
        triples, cli.trials_per_triple, cli.test_seed,
    )
    rank_summary = summarize_ranking(rank_df)

    rank_detail_path = RESULTS / "experiment15F_depth3_ranking_detail.csv"
    rank_summary_path = RESULTS / "experiment15F_depth3_ranking_summary.csv"
    rank_errors_path = RESULTS / "experiment15F_depth3_ranking_errors.csv"

    rank_df.to_csv(rank_detail_path, index=False)
    rank_summary.to_csv(rank_summary_path, index=False)
    rank_errors.to_csv(rank_errors_path, index=False)

    if len(rank_errors):
        print(rank_errors[["seed", "error"]].to_string(index=False))
        raise RuntimeError("Experiment 15F depth-3 ranking errors.")

    live_df = pd.DataFrame()
    live_summary = pd.DataFrame()
    live_path = RESULTS / "experiment15F_live_depth3_episodes.csv"
    live_summary_path = RESULTS / "experiment15F_live_depth3_summary.csv"
    live_errors_path = RESULTS / "experiment15F_live_depth3_errors.csv"

    if not cli.skip_live:
        live_df = evaluate_live(
            base, e07, e09, v4, mod, stage1_args,
            M, burden_model, joint_model,
            triples, cli.trials_per_triple, cli.test_seed,
        )
        live_df.to_csv(live_path, index=False)

        live_errors = live_df[~live_df["run_ok"].eq(1)].copy()
        live_errors.to_csv(live_errors_path, index=False)

        if len(live_errors):
            print(
                live_errors[["selector", "seed", "error"]]
                .to_string(index=False)
            )
            raise RuntimeError("Experiment 15F live depth-3 errors.")

        live_summary = summarize_live(live_df)
        live_summary.to_csv(live_summary_path, index=False)

    print("\n" + "=" * 150)
    print("EXPERIMENT 15F SUMMARY")
    print("=" * 150)

    print("\n1) ORIGINAL-DISTRIBUTION TRANSITION RETENTION")
    print(retention_df.to_string(index=False))

    print("\n2) HELD-OUT DEPTH-3 ORACLE-PLAN RANKING")
    print(rank_summary.to_string(index=False))

    if not cli.skip_live:
        print("\n3) LIVE DEPTH-3 RECOVERY")
        print(live_summary.to_string(index=False))

    print("\nSaved:")
    paths = [
        OUT_MODEL_PATH,
        retention_path,
        rank_detail_path,
        rank_summary_path,
        rank_errors_path,
    ]
    if not cli.skip_live:
        paths += [live_path, live_summary_path, live_errors_path]

    for p in paths:
        print(f"  {p}")

    print(
        "\nInterpretation guide:\n"
        "- If joint6_exp15F improves over base_exp15B, the 15E failure supports "
        "the joint-state/coherence hypothesis.\n"
        "- If MAE improves but planning does not, do not keep optimizing pointwise "
        "prediction loss; move next to planning-aware or uncertainty-aware learning.\n"
        "- If joint6 approaches the exact ceiling, run full primitive/depth-2 "
        "retention plus one final generalization stress test, then freeze Stage 2.\n"
        "- exact_semantic_ceiling is an oracle diagnostic only."
    )


if __name__ == "__main__":
    main()
