"""
Stage 2 Experiment 15D v4 — Decision-Critical Feature Repair Diagnostic

Why v3
------
v1 treated Stage2 state objects as raw numeric vectors and hit float(dict).
v2 over-corrected by converting states to ndarrays; the existing Stage2 helper
functions expect dictionary-like state objects, producing string-index-on-array
IndexErrors.

v3 PRESERVES the native state object throughout value/burden/search. It only
reads or replaces ONE feature inside a copied state object for the oracle
counterfactual repair.

Scientific question
-------------------
Which individual learned transition-state feature errors are decision-critical
for the remaining depth-3 planning gap after Exp15C?

Run:
    py experiments\\15D_decision_critical_feature_repair_diagnostic_v4.py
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


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

EXP07_PATH = ROOT / "experiments" / "07_live_compound_execution.py"
EXP09_PATH = ROOT / "experiments" / "09_history_aware_search.py"
EXP15A_PATH = ROOT / "experiments" / "15A_burden_horizon_adaptation_v2.py"

STAGE1_ROOT = ROOT.parent / "pybullet_failure_recover_mir250_ur5"

ADAPTED_TRANSITION_PATH = MODELS / "stage2_rollout_adapted_transition_exp15B.joblib"
ADAPTED_BURDEN_PATH = MODELS / "stage2_residual_burden_model_exp15A.joblib"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--trials-per-triple", type=int, default=5)
    p.add_argument("--test-seed", type=int, default=130027)
    p.add_argument("--gui", action="store_true")
    p.add_argument("--top-k-live", type=int, default=3)
    p.add_argument("--skip-live", action="store_true")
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

    if os.environ.get("EXP15D_V4_REEXEC") == "1":
        raise RuntimeError("PyBullet unavailable after re-exec.")

    env = os.environ.copy()
    env["EXP15D_V4_REEXEC"] = "1"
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


def load_models(base):
    M = base.load_models()

    if not ADAPTED_TRANSITION_PATH.exists():
        raise FileNotFoundError(ADAPTED_TRANSITION_PATH)
    if not ADAPTED_BURDEN_PATH.exists():
        raise FileNotFoundError(ADAPTED_BURDEN_PATH)

    t15b = joblib.load(ADAPTED_TRANSITION_PATH)
    b15a = joblib.load(ADAPTED_BURDEN_PATH)

    M["transition"] = t15b["pipeline"]
    adapted_burden = b15a["model"]
    return M, adapted_burden


def feature_names(M):
    f = M["features"]
    if isinstance(f, dict):
        return list(f.keys())
    return list(f)


def _get_from_container(container, fname, idx, all_features):
    """Read one scalar feature without changing the native state representation."""
    if isinstance(container, dict):
        if fname in container:
            return float(container[fname])

        for key in ("features", "state", "feature_vector", "vector", "obs", "observation"):
            if key in container:
                try:
                    return _get_from_container(container[key], fname, idx, all_features)
                except (KeyError, TypeError, ValueError, IndexError):
                    pass

        raise KeyError(
            f"Feature '{fname}' not found in dict keys: {list(container.keys())[:30]}"
        )

    if isinstance(container, np.ndarray):
        a = container.reshape(-1)
        return float(a[idx])

    if isinstance(container, (list, tuple)):
        if len(container) == len(all_features):
            return float(container[idx])

        # Some helpers wrap state in tuples. Search components from the end.
        for item in reversed(container):
            try:
                return _get_from_container(item, fname, idx, all_features)
            except (KeyError, TypeError, ValueError, IndexError):
                pass

    raise TypeError(
        f"Unsupported state container {type(container).__name__} "
        f"while reading feature '{fname}'"
    )


def get_feature(state, fname, idx, all_features):
    return _get_from_container(state, fname, idx, all_features)


def _set_in_container(container, fname, idx, value, all_features):
    """
    Return True after changing one feature IN PLACE inside a copied native state.
    """
    if isinstance(container, dict):
        if fname in container:
            container[fname] = float(value)
            return True

        for key in ("features", "state", "feature_vector", "vector", "obs", "observation"):
            if key not in container:
                continue

            sub = container[key]

            if isinstance(sub, np.ndarray):
                a = sub.copy()
                a.reshape(-1)[idx] = float(value)
                container[key] = a
                return True

            if isinstance(sub, list) and len(sub) == len(all_features):
                sub[idx] = float(value)
                return True

            if isinstance(sub, tuple) and len(sub) == len(all_features):
                x = list(sub)
                x[idx] = float(value)
                container[key] = type(sub)(x)
                return True

            if isinstance(sub, dict):
                if _set_in_container(sub, fname, idx, value, all_features):
                    return True

        return False

    if isinstance(container, np.ndarray):
        container.reshape(-1)[idx] = float(value)
        return True

    if isinstance(container, list):
        if len(container) == len(all_features):
            container[idx] = float(value)
            return True
        for item in reversed(container):
            if _set_in_container(item, fname, idx, value, all_features):
                return True
        return False

    # Tuples are immutable; top-level tuple states are handled by repair_state.
    return False


def repair_state(learned_state, exact_state, fname, idx, all_features):
    """
    Preserve the learned state's native representation and replace exactly one
    scalar feature with its exact semantic value.
    """
    exact_value = get_feature(exact_state, fname, idx, all_features)
    repaired = copy.deepcopy(learned_state)

    if isinstance(repaired, tuple):
        items = list(repaired)
        for j in range(len(items) - 1, -1, -1):
            candidate = copy.deepcopy(items[j])
            if _set_in_container(candidate, fname, idx, exact_value, all_features):
                items[j] = candidate
                return type(repaired)(items)
        raise KeyError(f"Could not set feature '{fname}' in tuple state")

    if not _set_in_container(repaired, fname, idx, exact_value, all_features):
        raise KeyError(
            f"Could not set feature '{fname}' in state type {type(repaired).__name__}"
        )

    return repaired


def exact_step(e07, mod, ep_state, action, features, stage1_args):
    """
    Keep the exact Experiment 15C behavior: return the simulator's native state
    object without converting it.
    """
    out = e07.simulate_state_after_action(
        mod, ep_state, action, features, stage1_args
    )
    if not (isinstance(out, tuple) and len(out) >= 2):
        raise TypeError(
            "simulate_state_after_action did not return (episode_state, state)"
        )
    return out[0], out[1]


def learned_step(base, M, context, state, action):
    """Keep native output from the working Exp15B/15C predict_next helper."""
    return base.predict_next(M, context, state, action)


def candidate_sort_key(r):
    return (
        float(r["b3"]),
        float(r["b2"]),
        float(r["b1"]),
        -float(r["value_log_score"]),
        r["a1"], r["a2"], r["a3"],
    )


def build_exact_tree(
    base, e07, mod, stage1_args, M, root_episode_state
):
    """
    Precompute the exact semantic transition tree ONCE per held-out episode.

    Keys are action-prefix tuples:
      (a1,)
      (a1,a2)
      (a1,a2,a3)

    v3 recomputed these exact transitions separately for every one of the
    20 selectors (baseline + 18 feature repairs + exact ceiling), which made
    the first held-out case extremely slow.
    """
    actions = list(base.ACTIONS)
    tree = {}

    for a1 in actions:
        ep1, s1 = exact_step(
            e07, mod, root_episode_state, a1, M["features"], stage1_args
        )
        tree[(a1,)] = (ep1, s1)

        for a2 in actions:
            ep2, s2 = exact_step(
                e07, mod, ep1, a2, M["features"], stage1_args
            )
            tree[(a1, a2)] = (ep2, s2)

            for a3 in actions:
                ep3, s3 = exact_step(
                    e07, mod, ep2, a3, M["features"], stage1_args
                )
                tree[(a1, a2, a3)] = (ep3, s3)

    return tree


def search_hybrid(
    base, M, burden_model, context, root_state, exact_tree,
    repair_idx=None, exact_all=False,
):
    """
    Full depth-3 search using a precomputed exact semantic tree.

    No PyBullet/exact-transition calls occur inside this function.
    """
    eps = 1e-12
    actions = list(base.ACTIONS)
    fnames = feature_names(M)
    candidates = []

    v1 = base.value_scores(M, root_state)

    for a1 in actions:
        exact1 = exact_tree[(a1,)][1]
        learned1 = learned_step(base, M, context, root_state, a1)

        if exact_all:
            s1 = exact1
        elif repair_idx is None:
            s1 = learned1
        else:
            s1 = repair_state(
                learned1, exact1, fnames[repair_idx], repair_idx, fnames
            )

        b1 = base.predict_burden(M, burden_model, context, s1)
        v2 = base.value_scores(M, s1)

        for a2 in actions:
            exact2 = exact_tree[(a1, a2)][1]
            learned2 = learned_step(base, M, context, s1, a2)

            if exact_all:
                s2 = exact2
            elif repair_idx is None:
                s2 = learned2
            else:
                s2 = repair_state(
                    learned2, exact2, fnames[repair_idx], repair_idx, fnames
                )

            b2 = base.predict_burden(M, burden_model, context, s2)
            v3 = base.value_scores(M, s2)

            for a3 in actions:
                exact3 = exact_tree[(a1, a2, a3)][1]
                learned3 = learned_step(base, M, context, s2, a3)

                if exact_all:
                    s3 = exact3
                elif repair_idx is None:
                    s3 = learned3
                else:
                    s3 = repair_state(
                        learned3, exact3, fnames[repair_idx], repair_idx, fnames
                    )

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

    candidates.sort(key=candidate_sort_key)
    best = candidates[0]
    return [best["a1"], best["a2"], best["a3"]], candidates

def find_rank(candidates, oracle):
    for i, r in enumerate(candidates, start=1):
        if [r["a1"], r["a2"], r["a3"]] == list(oracle):
            return i, r
    raise RuntimeError(f"Oracle plan not found: {oracle}")


def oracle_rollout_feature_errors(
    base, M, context, root_state, oracle_actions, exact_tree,
):
    """
    Recursive learned rollout along the oracle action sequence.
    Exact states are read from the already cached exact tree.
    """
    fnames = feature_names(M)
    pred_state = root_state
    rows = []

    for depth, action in enumerate(oracle_actions, start=1):
        prefix = tuple(oracle_actions[:depth])
        exact_state = exact_tree[prefix][1]
        pred_next = learned_step(base, M, context, pred_state, action)

        for j, fname in enumerate(fnames):
            pv = get_feature(pred_next, fname, j, fnames)
            ev = get_feature(exact_state, fname, j, fnames)
            rows.append({
                "depth": depth,
                "action": action,
                "feature": fname,
                "predicted": pv,
                "exact": ev,
                "abs_error": abs(pv - ev),
            })

        pred_state = pred_next

    return rows

def evaluate_rankings(
    base, e07, e09, mod, stage1_args,
    M, burden_model, triples, trials, seed0,
):
    ranking_rows = []
    feature_error_rows = []
    error_rows = []
    fnames = feature_names(M)

    selectors = [("baseline_learned", None, False)]
    selectors += [(f"repair__{fname}", i, False) for i, fname in enumerate(fnames)]
    selectors += [("exact_semantic_transition", None, True)]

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

                exact_tree = build_exact_tree(
                    base, e07, mod, stage1_args, M, ep["episode_state"]
                )

                ferr = oracle_rollout_feature_errors(
                    base, M, ep["context"], ep["h3"], oracle, exact_tree,
                )
                for rr in ferr:
                    rr.update({
                        "seed": seed,
                        "failure1": triple[0],
                        "failure2": triple[1],
                        "failure3": triple[2],
                    })
                feature_error_rows.extend(ferr)

                for selector, repair_idx, exact_all in selectors:
                    plan, candidates = search_hybrid(
                        base, M, burden_model,
                        ep["context"], ep["h3"], exact_tree,
                        repair_idx=repair_idx, exact_all=exact_all,
                    )
                    rank, oracle_row = find_rank(candidates, oracle)
                    chosen = candidates[0]

                    ranking_rows.append({
                        "selector": selector,
                        "repaired_feature": (
                            "" if repair_idx is None else fnames[repair_idx]
                        ),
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
                        "oracle_value_log_score": oracle_row["value_log_score"],
                        "chosen_b1": chosen["b1"],
                        "chosen_b2": chosen["b2"],
                        "chosen_b3": chosen["b3"],
                        "chosen_value_log_score": chosen["value_log_score"],
                        "chosen_a1": plan[0],
                        "chosen_a2": plan[1],
                        "chosen_a3": plan[2],
                        "oracle_a1": oracle[0],
                        "oracle_a2": oracle[1],
                        "oracle_a3": oracle[2],
                    })

            except Exception as ex:
                tb = traceback.format_exc()
                error_rows.append({
                    "phase": "ranking",
                    "seed": seed,
                    "failure1": triple[0],
                    "failure2": triple[1],
                    "failure3": triple[2],
                    "error": f"{type(ex).__name__}: {ex}",
                    "traceback": tb,
                })
                # First failure should be maximally informative.
                if len(error_rows) == 1:
                    print("\nFIRST ERROR TRACEBACK\n" + tb)

            finally:
                e07.safe_disconnect()

            done += 1
            print(f"Ranking/feature diagnostic: {done}/{total}", flush=True)

    return (
        pd.DataFrame(ranking_rows),
        pd.DataFrame(feature_error_rows),
        pd.DataFrame(error_rows),
    )


def summarize_rankings(df):
    return (
        df.groupby(["selector", "repaired_feature"], dropna=False)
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


def choose_top_repairs(summary, k):
    x = summary[summary["selector"].str.startswith("repair__", na=False)].copy()
    x = x.sort_values(
        ["oracle_top1_rate", "oracle_top3_rate", "mean_oracle_rank"],
        ascending=[False, False, True],
    )
    return x.head(k)["selector"].tolist()


def selector_to_params(selector, fnames):
    if selector == "baseline_learned":
        return None, False
    if selector == "exact_semantic_transition":
        return None, True
    if selector.startswith("repair__"):
        fname = selector[len("repair__"):]
        return fnames.index(fname), False
    raise RuntimeError(selector)


def run_live_one(
    selector, base, e07, e09, mod, stage1_args,
    M, burden_model, triple, seed,
):
    e07.safe_disconnect()
    t0 = time.perf_counter()
    fnames = feature_names(M)

    try:
        ep = base.build_triple_episode(
            e07, e09, mod, stage1_args, M["features"], triple, seed
        )
        repair_idx, exact_all = selector_to_params(selector, fnames)

        exact_tree = build_exact_tree(
            base, e07, mod, stage1_args, M, ep["episode_state"]
        )
        plan, _ = search_hybrid(
            base, M, burden_model,
            ep["context"], ep["h3"], exact_tree,
            repair_idx=repair_idx, exact_all=exact_all,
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
    selectors, base, e07, e09, mod, stage1_args,
    M, burden_model, triples, trials, seed0,
):
    rows = []
    total = len(selectors) * len(triples) * trials
    done = 0

    for selector in selectors:
        for ti, triple in enumerate(triples):
            for trial in range(trials):
                seed = seed0 + ti * 10000 + trial
                rows.append(
                    run_live_one(
                        selector, base, e07, e09, mod, stage1_args,
                        M, burden_model, triple, seed,
                    )
                )
                done += 1
                if done % 20 == 0 or done == total:
                    print(f"Live validation: {done}/{total}")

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

    base = load_module(EXP15A_PATH, "exp15A_for_exp15D_v4")
    e07 = load_module(EXP07_PATH, "exp07_for_exp15D_v4")
    e09 = load_module(EXP09_PATH, "exp09_for_exp15D_v4")

    mod = e07.load_stage1_module()
    stage1_args = e07.stage1_args(mod, cli.gui)

    M, burden_model = load_models(base)
    triples = base.triple_families()
    fnames = feature_names(M)

    print("=" * 150)
    print("STAGE 2 — EXPERIMENT 15D v4: DECISION-CRITICAL FEATURE REPAIR DIAGNOSTIC")
    print("=" * 150)
    print(f"Features tested singly:     {len(fnames)}")
    print(f"Ordered triples:            {len(triples)}")
    print(f"Held-out trials/triple:     {cli.trials_per_triple}")
    print(f"Held-out seed base:         {cli.test_seed}")
    print("Transition:                 FROZEN Exp15B learned model")
    print("Burden:                     EXPLICIT Exp15A adapted model")
    print("Value/search/history:       FROZEN")
    print("Native state representation: PRESERVED")
    print()

    rank_df, ferr_df, errors_df = evaluate_rankings(
        base, e07, e09, mod, stage1_args,
        M, burden_model, triples,
        cli.trials_per_triple, cli.test_seed,
    )

    rank_detail_path = RESULTS / "experiment15D_v4_feature_repair_ranking_detail.csv"
    rank_summary_path = RESULTS / "experiment15D_v4_feature_repair_ranking_summary.csv"
    ferr_detail_path = RESULTS / "experiment15D_v4_oracle_rollout_feature_error_detail.csv"
    ferr_summary_path = RESULTS / "experiment15D_v4_oracle_rollout_feature_error_summary.csv"
    errors_path = RESULTS / "experiment15D_v4_errors.csv"

    rank_df.to_csv(rank_detail_path, index=False)
    ferr_df.to_csv(ferr_detail_path, index=False)
    errors_df.to_csv(errors_path, index=False)

    if len(errors_df):
        print("\nERROR SUMMARY")
        print(errors_df[["seed", "failure1", "failure2", "failure3", "error"]].to_string(index=False))
        print(f"\nFull traceback(s) saved to:\n  {errors_path}")
        raise RuntimeError("15D v4 ranking diagnostic errors")

    rank_summary = summarize_rankings(rank_df)
    rank_summary.to_csv(rank_summary_path, index=False)

    ferr_summary = (
        ferr_df.groupby(["feature", "depth"])
        .agg(
            n=("abs_error", "size"),
            mean_abs_error=("abs_error", "mean"),
            median_abs_error=("abs_error", "median"),
            p90_abs_error=("abs_error", lambda x: float(np.quantile(x, 0.90))),
            max_abs_error=("abs_error", "max"),
        )
        .reset_index()
    )
    ferr_summary.to_csv(ferr_summary_path, index=False)

    best_repairs = choose_top_repairs(rank_summary, cli.top_k_live)

    live_df = pd.DataFrame()
    live_summary = pd.DataFrame()
    live_path = RESULTS / "experiment15D_v4_live_depth3_episodes.csv"
    live_summary_path = RESULTS / "experiment15D_v4_live_depth3_summary.csv"
    live_errors_path = RESULTS / "experiment15D_v4_live_depth3_errors.csv"

    if not cli.skip_live:
        live_selectors = list(dict.fromkeys(
            ["baseline_learned"] + best_repairs + ["exact_semantic_transition"]
        ))

        print("\nLive selectors:")
        for s in live_selectors:
            print(f"  {s}")

        live_df = evaluate_live(
            live_selectors, base, e07, e09, mod, stage1_args,
            M, burden_model, triples,
            cli.trials_per_triple, cli.test_seed,
        )
        live_df.to_csv(live_path, index=False)

        live_errors = live_df[~live_df["run_ok"].eq(1)].copy()
        live_errors.to_csv(live_errors_path, index=False)

        if len(live_errors):
            print(live_errors[["selector", "seed", "error"]].to_string(index=False))
            raise RuntimeError("15D v4 live validation errors")

        live_summary = summarize_live(live_df)
        live_summary.to_csv(live_summary_path, index=False)

    display = rank_summary[
        [
            "selector", "repaired_feature", "n",
            "oracle_top1_rate", "oracle_top3_rate",
            "oracle_top5_rate", "oracle_top10_rate",
            "mean_oracle_rank", "median_oracle_rank",
            "mean_oracle_b3", "mean_chosen_b3",
        ]
    ].copy()

    baseline = display[display["selector"].eq("baseline_learned")]
    exact = display[display["selector"].eq("exact_semantic_transition")]
    repaired = display[display["selector"].str.startswith("repair__", na=False)]
    repaired = repaired.sort_values(
        ["oracle_top1_rate", "oracle_top3_rate", "mean_oracle_rank"],
        ascending=[False, False, True],
    )

    overall_ferr = (
        ferr_df.groupby("feature")
        .agg(
            n=("abs_error", "size"),
            mean_abs_error=("abs_error", "mean"),
            median_abs_error=("abs_error", "median"),
            p90_abs_error=("abs_error", lambda x: float(np.quantile(x, 0.90))),
            max_abs_error=("abs_error", "max"),
        )
        .reset_index()
        .sort_values("mean_abs_error", ascending=False)
    )

    print("\n" + "=" * 150)
    print("EXPERIMENT 15D v4 SUMMARY")
    print("=" * 150)

    print("\n1) SEARCH RANKING — BASELINE")
    print(baseline.to_string(index=False))

    print("\n2) SINGLE-FEATURE REPAIRS — SORTED BY TOP-1")
    print(repaired.to_string(index=False))

    print("\n3) EXACT-TRANSITION CEILING")
    print(exact.to_string(index=False))

    print("\n4) ORACLE-PLAN RECURSIVE FEATURE ERRORS — SORTED BY MEAN ABS ERROR")
    print(overall_ferr.to_string(index=False))

    if not cli.skip_live:
        print("\n5) LIVE DEPTH-3 VALIDATION")
        print(live_summary.to_string(index=False))

    print("\nBest single-feature repairs selected for live validation:")
    for s in best_repairs:
        print(f"  {s}")

    print("\nSaved:")
    paths = [
        rank_detail_path, rank_summary_path,
        ferr_detail_path, ferr_summary_path, errors_path,
    ]
    if not cli.skip_live:
        paths += [live_path, live_summary_path, live_errors_path]
    for p in paths:
        print(f"  {p}")

    print(
        "\nInterpretation boundary:\n"
        "- Single-feature repair is an ORACLE COUNTERFACTUAL diagnostic.\n"
        "- Rank improvement, not raw MAE alone, identifies decision-critical features.\n"
        "- Exact semantic transition remains a diagnostic ceiling, not a deployable planner."
    )


if __name__ == "__main__":
    main()
