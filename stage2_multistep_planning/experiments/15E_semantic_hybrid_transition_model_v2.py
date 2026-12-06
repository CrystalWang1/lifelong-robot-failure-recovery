"""
Stage 2 Experiment 15E v2 — Semantically Structured Hybrid Transition Model

Motivation
----------
Experiment 15D showed that tiny errors in a small number of recovery-state
features dominate depth-3 planning:
  repeated_no_progress_flag
  no_progress_count
  estimated_shift_m_filled

15E tests a DEPLOYABLE repair. No oracle feature values are used at inference.

Design
------
1. Freeze the Exp15B rollout-adapted transition model as the base world model.
2. Train small semantic correctors on the SAME verified Exp15B transition
   training rows:
      - repeated_no_progress_flag : classification
      - no_progress_count         : discrete classification
      - estimated_shift_m_filled  : regression
3. Correctors see only:
      - the base model's predicted next-state vector
      - recovery action
   They never see exact future state at inference.
4. Compare:
      A. Exp15B base learned transition
      B. 15E semantic hybrid transition
      C. exact semantic transition ceiling (diagnostic only)
5. Evaluate:
      - transition prediction on original Exp12 rows
      - held-out depth-3 oracle-plan ranking
      - held-out live depth-3 recovery
      - depth-2 live retention

Run
---
    py experiments\\15E_semantic_hybrid_transition_model_v2.py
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
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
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

COMBINED_ROWS_PATH = DATA / "experiment15B_combined_transition_training_rows.csv"
EXP12_ROWS_PATH = DATA / "experiment12_verified_transition_tuples.csv"

OUT_MODEL_PATH = MODELS / "stage2_semantic_hybrid_transition_exp15E_v2.joblib"

CRITICAL = [
    "repeated_no_progress_flag",
    "no_progress_count",
    "estimated_shift_m_filled",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--trials-per-triple", type=int, default=5)
    p.add_argument("--test-seed", type=int, default=130027)
    p.add_argument("--gui", action="store_true")
    p.add_argument("--skip-live", action="store_true")
    p.add_argument("--skip-depth2-retention", action="store_true")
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

    if os.environ.get("EXP15E_REEXEC") == "1":
        raise RuntimeError("PyBullet unavailable after re-exec.")

    env = os.environ.copy()
    env["EXP15E_REEXEC"] = "1"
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
    for key in ("pipeline", "model", "transition", "estimator"):
        if isinstance(artifact, dict) and key in artifact:
            obj = artifact[key]
            if hasattr(obj, "predict"):
                return obj
    if hasattr(artifact, "predict"):
        return artifact
    raise KeyError("Could not locate a predict-capable transition pipeline.")


def feature_names(M):
    f = M["features"]
    return list(f.keys()) if isinstance(f, dict) else list(f)


def load_models(base):
    M = base.load_models()

    if not BASE_TRANSITION_PATH.exists():
        raise FileNotFoundError(BASE_TRANSITION_PATH)
    if not ADAPTED_BURDEN_PATH.exists():
        raise FileNotFoundError(ADAPTED_BURDEN_PATH)

    art = joblib.load(BASE_TRANSITION_PATH)
    M["transition"] = get_artifact_pipeline(art)

    burden_art = joblib.load(ADAPTED_BURDEN_PATH)
    if isinstance(burden_art, dict):
        burden = burden_art.get("model", burden_art.get("pipeline"))
    else:
        burden = burden_art
    if burden is None:
        raise KeyError("Could not load Exp15A adapted burden model.")

    return M, burden, art


def candidate_target_names(fname):
    # Actual Exp15B combined-transition schema uses:
    #   s__<feature>   = current state
    #   sp__<feature>  = next state (s-prime)
    return [
        f"sp__{fname}",
        f"next_{fname}",
        f"next_state_{fname}",
        f"target_{fname}",
        f"y_{fname}",
        f"{fname}_next",
        f"{fname}_target",
        f"true_next_{fname}",
        f"verified_next_{fname}",
        f"s_next_{fname}",
        f"next__{fname}",
    ]


def resolve_target_columns(df, fnames, artifact):
    cols = list(df.columns)
    lower_map = {c.lower(): c for c in cols}

    if isinstance(artifact, dict):
        for key in ("target_cols", "target_columns", "y_cols", "output_cols"):
            vals = artifact.get(key)
            if isinstance(vals, (list, tuple)) and len(vals) == len(fnames):
                if all(v in df.columns for v in vals):
                    return dict(zip(fnames, vals))

    out = {}
    for fname in fnames:
        found = None
        for cand in candidate_target_names(fname):
            if cand.lower() in lower_map:
                found = lower_map[cand.lower()]
                break

        if found is None:
            fl = fname.lower()
            plausible = [
                c for c in cols
                if (
                    c.lower() == f"sp__{fl}"
                    or (
                        fl in c.lower()
                        and any(tok in c.lower() for tok in ("next", "target", "true", "verified", "y_"))
                    )
                )
            ]
            if len(plausible) == 1:
                found = plausible[0]

        if found is None:
            raise RuntimeError(
                f"Could not identify target column for feature '{fname}'.\n"
                "CSV columns:\n  " + "\n  ".join(cols)
            )
        out[fname] = found

    return out


def resolve_base_input_columns(df, pipeline, target_cols):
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

    exclude = set(target_cols.values())
    meta_prefixes = ("seed", "split", "source", "trial", "episode", "success", "world", "fold")
    candidates = [
        c for c in df.columns
        if c not in exclude
        and not any(c.lower() == m or c.lower().startswith(m + "_") for m in meta_prefixes)
    ]
    if not candidates:
        raise RuntimeError("Could not infer transition-model input columns.")
    return candidates


def predict_base_matrix(pipeline, df, input_cols, n_features):
    pred = np.asarray(pipeline.predict(df[input_cols]), dtype=float)
    if pred.ndim == 1:
        pred = pred.reshape(-1, 1)
    if pred.shape[1] != n_features:
        raise RuntimeError(
            f"Base transition predicts {pred.shape[1]} outputs; expected {n_features}."
        )
    return pred


def find_action_column(df, input_cols):
    exact = [c for c in input_cols if c.lower() in ("action", "recovery_action", "selected_action")]
    if exact:
        return exact[0]
    contains = [c for c in input_cols if "action" in c.lower()]
    for c in contains:
        if df[c].dtype == object:
            return c
    return contains[0] if len(contains) == 1 else None


def correction_frame(base_pred, fnames, action_values=None):
    z = pd.DataFrame(base_pred, columns=[f"pred__{f}" for f in fnames])
    if action_values is None:
        z["action"] = "UNKNOWN"
    else:
        z["action"] = pd.Series(action_values).astype(str).values
    return z


def make_classifier(random_state):
    pre = ColumnTransformer(
        [("action", OneHotEncoder(handle_unknown="ignore"), ["action"])],
        remainder="passthrough",
    )
    return Pipeline([
        ("pre", pre),
        ("rf", RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=1,
            random_state=random_state,
            n_jobs=-1,
            class_weight="balanced_subsample",
        )),
    ])


def make_regressor(random_state):
    pre = ColumnTransformer(
        [("action", OneHotEncoder(handle_unknown="ignore"), ["action"])],
        remainder="passthrough",
    )
    return Pipeline([
        ("pre", pre),
        ("rf", RandomForestRegressor(
            n_estimators=500,
            min_samples_leaf=1,
            random_state=random_state,
            n_jobs=-1,
        )),
    ])


def train_correctors(df, pipeline, input_cols, target_cols, fnames):
    action_col = find_action_column(df, input_cols)
    base_pred = predict_base_matrix(pipeline, df, input_cols, len(fnames))
    actions = df[action_col].astype(str).values if action_col else None
    Z = correction_frame(base_pred, fnames, actions)

    models = {}

    y = np.rint(df[target_cols["repeated_no_progress_flag"]].astype(float)).astype(int)
    models["repeated_no_progress_flag"] = make_classifier(150027)
    models["repeated_no_progress_flag"].fit(Z, y)

    y = np.rint(df[target_cols["no_progress_count"]].astype(float)).astype(int)
    models["no_progress_count"] = make_classifier(150127)
    models["no_progress_count"].fit(Z, y)

    y = df[target_cols["estimated_shift_m_filled"]].astype(float).values
    models["estimated_shift_m_filled"] = make_regressor(150227)
    models["estimated_shift_m_filled"].fit(Z, y)

    return models, action_col


def hybrid_correct_state(v4, correctors, state, action, fnames):
    pred_vec = np.asarray(
        [v4.get_feature(state, f, i, fnames) for i, f in enumerate(fnames)],
        dtype=float,
    ).reshape(1, -1)
    Z = correction_frame(pred_vec, fnames, [action])

    out = state
    for fname in CRITICAL:
        idx = fnames.index(fname)
        val = correctors[fname].predict(Z)[0]

        if fname == "repeated_no_progress_flag":
            val = int(round(float(val)))
        elif fname == "no_progress_count":
            val = max(0, int(round(float(val))))
        else:
            val = float(val)

        out = copy.deepcopy(out)
        if isinstance(out, tuple):
            items = list(out)
            done = False
            for j in range(len(items) - 1, -1, -1):
                candidate = copy.deepcopy(items[j])
                if v4._set_in_container(candidate, fname, idx, val, fnames):
                    items[j] = candidate
                    out = type(out)(items)
                    done = True
                    break
            if not done:
                raise KeyError(fname)
        else:
            if not v4._set_in_container(out, fname, idx, val, fnames):
                raise KeyError(fname)

    return out


def learned_step(base, M, context, state, action):
    return base.predict_next(M, context, state, action)


def hybrid_step(base, v4, M, correctors, context, state, action, fnames):
    return hybrid_correct_state(
        v4,
        correctors,
        learned_step(base, M, context, state, action),
        action,
        fnames,
    )


def search_model(
    base, v4, M, burden_model, correctors,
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
        else:
            s1 = learned_step(base, M, context, root_state, a1)
            if mode == "hybrid":
                s1 = hybrid_correct_state(v4, correctors, s1, a1, fnames)

        b1 = base.predict_burden(M, burden_model, context, s1)
        v2 = base.value_scores(M, s1)

        for a2 in actions:
            if mode == "exact":
                s2 = exact_tree[(a1, a2)][1]
            else:
                s2 = learned_step(base, M, context, s1, a2)
                if mode == "hybrid":
                    s2 = hybrid_correct_state(v4, correctors, s2, a2, fnames)

            b2 = base.predict_burden(M, burden_model, context, s2)
            v3 = base.value_scores(M, s2)

            for a3 in actions:
                if mode == "exact":
                    s3 = exact_tree[(a1, a2, a3)][1]
                else:
                    s3 = learned_step(base, M, context, s2, a3)
                    if mode == "hybrid":
                        s3 = hybrid_correct_state(v4, correctors, s3, a3, fnames)

                b3 = base.predict_burden(M, burden_model, context, s3)

                score = (
                    math.log(max(v1[a1], eps))
                    + math.log(max(v2[a2], eps))
                    + math.log(max(v3[a3], eps))
                )
                candidates.append({
                    "a1": a1, "a2": a2, "a3": a3,
                    "b1": float(b1), "b2": float(b2), "b3": float(b3),
                    "value_log_score": float(score),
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
            return i
    raise RuntimeError("Oracle plan not found.")


def transition_prediction_retention(
    df, pipeline, correctors, input_cols, target_cols, fnames, action_col
):
    base_pred = predict_base_matrix(pipeline, df, input_cols, len(fnames))
    actions = df[action_col].astype(str).values if action_col else np.array(["UNKNOWN"] * len(df))
    Z = correction_frame(base_pred, fnames, actions)

    hybrid_pred = base_pred.copy()
    for fname in CRITICAL:
        j = fnames.index(fname)
        vals = correctors[fname].predict(Z)
        if fname == "repeated_no_progress_flag":
            vals = np.rint(vals).clip(0, 1)
        elif fname == "no_progress_count":
            vals = np.rint(vals).clip(0, None)
        hybrid_pred[:, j] = vals

    y = np.column_stack([df[target_cols[f]].astype(float).values for f in fnames])

    rows = []
    for name, pred in [
        ("base_exp15B", base_pred),
        ("semantic_hybrid_exp15E", hybrid_pred),
    ]:
        abs_err = np.abs(pred - y)
        rows.append({
            "model": name,
            "n": len(df),
            "mean_feature_mae": float(abs_err.mean()),
            "median_row_mae": float(np.median(abs_err.mean(axis=1))),
            "p90_row_mae": float(np.quantile(abs_err.mean(axis=1), .90)),
            "critical_mae_repeated_no_progress_flag": float(
                abs_err[:, fnames.index("repeated_no_progress_flag")].mean()
            ),
            "critical_mae_no_progress_count": float(
                abs_err[:, fnames.index("no_progress_count")].mean()
            ),
            "critical_mae_estimated_shift_m_filled": float(
                abs_err[:, fnames.index("estimated_shift_m_filled")].mean()
            ),
        })
    return pd.DataFrame(rows)


def evaluate_depth3_rankings(
    base, e07, e09, v4, mod, stage1_args,
    M, burden_model, correctors, triples, trials, seed0,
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

                for mode in ("base", "hybrid", "exact"):
                    plan, cand = search_model(
                        base, v4, M, burden_model, correctors,
                        ep["context"], ep["h3"], exact_tree, mode,
                    )
                    rank = find_rank(cand, oracle)
                    rows.append({
                        "selector": {
                            "base": "base_exp15B",
                            "hybrid": "semantic_hybrid_exp15E",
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
        )
        .reset_index()
    )


def run_live_depth3_one(
    selector, base, e07, e09, v4, mod, stage1_args,
    M, burden_model, correctors, triple, seed,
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
            "semantic_hybrid_exp15E": "hybrid",
            "exact_semantic_ceiling": "exact",
        }[selector]

        plan, _ = search_model(
            base, v4, M, burden_model, correctors,
            ep["context"], ep["h3"], exact_tree, mode,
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


def evaluate_live_depth3(
    base, e07, e09, v4, mod, stage1_args,
    M, burden_model, correctors, triples, trials, seed0,
):
    selectors = [
        "base_exp15B",
        "semantic_hybrid_exp15E",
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
                    run_live_depth3_one(
                        selector, base, e07, e09, v4, mod, stage1_args,
                        M, burden_model, correctors, triple, seed,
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

    base = load_module(EXP15A_PATH, "exp15A_for_exp15E")
    e07 = load_module(EXP07_PATH, "exp07_for_exp15E")
    e09 = load_module(EXP09_PATH, "exp09_for_exp15E")
    v4 = load_module(EXP15D_PATH, "exp15D_v4_for_exp15E")

    mod = e07.load_stage1_module()
    stage1_args = e07.stage1_args(mod, cli.gui)

    M, burden_model, base_artifact = load_models(base)
    fnames = feature_names(M)
    triples = base.triple_families()

    if not COMBINED_ROWS_PATH.exists():
        raise FileNotFoundError(COMBINED_ROWS_PATH)

    train_df = pd.read_csv(COMBINED_ROWS_PATH)
    target_cols = resolve_target_columns(train_df, fnames, base_artifact)
    input_cols = resolve_base_input_columns(train_df, M["transition"], target_cols)

    print("=" * 150)
    print("STAGE 2 — EXPERIMENT 15E v2: SEMANTICALLY STRUCTURED HYBRID TRANSITION MODEL")
    print("=" * 150)
    print(f"Training rows:              {len(train_df)}")
    print(f"Base input columns:         {len(input_cols)}")
    print(f"State outputs:              {len(fnames)}")
    print("Critical semantic outputs:")
    for f in CRITICAL:
        print(f"  {f} -> {target_cols[f]}")
    print()

    correctors, action_col = train_correctors(
        train_df, M["transition"], input_cols, target_cols, fnames
    )

    model_artifact = {
        "experiment": "15E_v2",
        "base_transition_path": str(BASE_TRANSITION_PATH),
        "critical_features": list(CRITICAL),
        "feature_names": fnames,
        "action_column": action_col,
        "input_columns": input_cols,
        "target_columns": target_cols,
        "correctors": correctors,
        "note": (
            "Inference uses only Exp15B base transition prediction plus recovery action; "
            "no oracle/exact future state is used."
        ),
    }
    joblib.dump(model_artifact, OUT_MODEL_PATH)

    retention_df = pd.DataFrame()
    if EXP12_ROWS_PATH.exists():
        exp12_df = pd.read_csv(EXP12_ROWS_PATH)
        try:
            exp12_targets = resolve_target_columns(exp12_df, fnames, base_artifact)
            exp12_inputs = resolve_base_input_columns(
                exp12_df, M["transition"], exp12_targets
            )
            retention_df = transition_prediction_retention(
                exp12_df, M["transition"], correctors,
                exp12_inputs, exp12_targets, fnames,
                find_action_column(exp12_df, exp12_inputs),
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

    retention_path = RESULTS / "experiment15E_v2_transition_retention_summary.csv"
    retention_df.to_csv(retention_path, index=False)

    rank_df, rank_errors = evaluate_depth3_rankings(
        base, e07, e09, v4, mod, stage1_args,
        M, burden_model, correctors, triples,
        cli.trials_per_triple, cli.test_seed,
    )
    rank_summary = summarize_ranking(rank_df)

    rank_detail_path = RESULTS / "experiment15E_v2_depth3_ranking_detail.csv"
    rank_summary_path = RESULTS / "experiment15E_v2_depth3_ranking_summary.csv"
    rank_errors_path = RESULTS / "experiment15E_v2_depth3_ranking_errors.csv"

    rank_df.to_csv(rank_detail_path, index=False)
    rank_summary.to_csv(rank_summary_path, index=False)
    rank_errors.to_csv(rank_errors_path, index=False)

    if len(rank_errors):
        print(rank_errors[["seed", "error"]].to_string(index=False))
        raise RuntimeError("15E depth-3 ranking errors.")

    live_df = pd.DataFrame()
    live_summary = pd.DataFrame()
    live_path = RESULTS / "experiment15E_v2_live_depth3_episodes.csv"
    live_summary_path = RESULTS / "experiment15E_v2_live_depth3_summary.csv"
    live_errors_path = RESULTS / "experiment15E_v2_live_depth3_errors.csv"

    if not cli.skip_live:
        live_df = evaluate_live_depth3(
            base, e07, e09, v4, mod, stage1_args,
            M, burden_model, correctors, triples,
            cli.trials_per_triple, cli.test_seed,
        )
        live_df.to_csv(live_path, index=False)
        live_errors = live_df[~live_df["run_ok"].eq(1)].copy()
        live_errors.to_csv(live_errors_path, index=False)
        if len(live_errors):
            print(live_errors[["selector", "seed", "error"]].to_string(index=False))
            raise RuntimeError("15E depth-3 live errors.")
        live_summary = summarize_live(live_df)
        live_summary.to_csv(live_summary_path, index=False)

    print("\n" + "=" * 150)
    print("EXPERIMENT 15E SUMMARY")
    print("=" * 150)

    print("\n1) ORIGINAL-DISTRIBUTION TRANSITION RETENTION")
    print(retention_df.to_string(index=False))

    print("\n2) HELD-OUT DEPTH-3 ORACLE-PLAN RANKING")
    print(rank_summary.to_string(index=False))

    if not cli.skip_live:
        print("\n3) LIVE DEPTH-3 RECOVERY")
        print(live_summary.to_string(index=False))

    print("\nSaved:")
    for p in [
        OUT_MODEL_PATH,
        retention_path,
        rank_detail_path,
        rank_summary_path,
        rank_errors_path,
        live_path,
        live_summary_path,
        live_errors_path,
    ]:
        print(f"  {p}")

    print(
        "\nInterpretation boundary:\n"
        "- Exp15E is deployable in the experimental sense: corrections use only "
        "the learned next-state prediction and chosen recovery action.\n"
        "- Exact semantic transition remains an oracle diagnostic ceiling.\n"
        "- The main causal test is whether semantic-hybrid depth-3 ranking/live success "
        "improves over Exp15B without harming original-distribution transition retention."
    )


if __name__ == "__main__":
    main()
