"""
Stage 2 Experiment 15C — Search-Objective / Exact-Transition Diagnostic

Purpose
-------
Experiment 15B showed:
- rollout-aware transition adaptation nearly eliminated recursive transition MAE,
- oracle-plan rank improved strongly,
- live depth-3 recovery improved from 8.3% to 33.3%,
- but a large gap remained.

This diagnostic asks:
1) Did Experiment 15B actually use the intended Exp15A adapted burden model?
2) With the SAME value model and SAME lexicographic search objective, what happens if
   the learned transition model is replaced by the simulator's exact semantic
   transition for the controlled ordered-failure latch?

Selectors compared
------------------
A. learned15B + original Exp12 burden
B. learned15B + adapted Exp15A burden
C. exact semantic transition + adapted Exp15A burden

Everything else is held fixed:
- Exp10 value model
- history representation
- depth-3 action set
- lexicographic objective: (b3, b2, b1, -value_log_score, action names)
- held-out triple seeds from Exp13/15A/15B

Important interpretation boundary
---------------------------------
The exact semantic transition is an ORACLE DIAGNOSTIC because it directly uses the
simulator's ordered active-failure latch. It is NOT a deployable planner. Its purpose
is to isolate whether the remaining depth-3 error is caused by learned transition
prediction or by the downstream value/burden/search ranking objective.

Run
---
    py experiments\\15C_search_objective_exact_transition_diagnostic.py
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
    p.add_argument(
        "--skip-live",
        action="store_true",
        help="Run ranking diagnostic only; skip live execution comparison.",
    )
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

    if os.environ.get("EXP15C_REEXEC") == "1":
        raise RuntimeError("PyBullet unavailable after re-exec.")

    env = os.environ.copy()
    env["EXP15C_REEXEC"] = "1"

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


def load_all_models(base):
    """
    Start from 15A's frozen Exp10/Exp12 bundle, then explicitly load:
      - Exp15B rollout-adapted transition
      - Exp15A adapted burden

    This explicit loading is intentional. It also audits the 15B wiring because
    base.load_models() itself points its 'burden' entry to the Exp12 burden model.
    """
    M = base.load_models()

    if not ADAPTED_TRANSITION_PATH.exists():
        raise FileNotFoundError(
            f"Experiment 15B adapted transition missing:\n{ADAPTED_TRANSITION_PATH}"
        )
    if not ADAPTED_BURDEN_PATH.exists():
        raise FileNotFoundError(
            f"Experiment 15A adapted burden missing:\n{ADAPTED_BURDEN_PATH}"
        )

    t15b = joblib.load(ADAPTED_TRANSITION_PATH)
    b15a = joblib.load(ADAPTED_BURDEN_PATH)

    adapted_transition = t15b["pipeline"]
    adapted_burden = b15a["model"]

    return M, adapted_transition, adapted_burden


def candidate_sort_key(r):
    return (
        float(r["b3"]),
        float(r["b2"]),
        float(r["b1"]),
        -float(r["value_log_score"]),
        r["a1"],
        r["a2"],
        r["a3"],
    )


def learned_search(
    base,
    M,
    transition_model,
    burden_model,
    context,
    root_state,
):
    """
    Same depth-3 objective as Exp15A/15B, but transition and burden are passed
    explicitly so the diagnostic cannot silently use the wrong burden model.
    """
    eps = 1e-12
    actions = list(base.ACTIONS)
    candidates = []

    Mx = dict(M)
    Mx["transition"] = transition_model

    v1 = base.value_scores(Mx, root_state)

    for a1 in actions:
        s1 = base.predict_next(Mx, context, root_state, a1)
        b1 = base.predict_burden(Mx, burden_model, context, s1)
        v2 = base.value_scores(Mx, s1)

        for a2 in actions:
            s2 = base.predict_next(Mx, context, s1, a2)
            b2 = base.predict_burden(Mx, burden_model, context, s2)
            v3 = base.value_scores(Mx, s2)

            for a3 in actions:
                s3 = base.predict_next(Mx, context, s2, a3)
                b3 = base.predict_burden(Mx, burden_model, context, s3)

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
                        "v1_selected": float(v1[a1]),
                        "v2_selected": float(v2[a2]),
                        "v3_selected": float(v3[a3]),
                        "value_log_score": float(value_log_score),
                    }
                )

    candidates.sort(key=candidate_sort_key)
    best = candidates[0]
    return [best["a1"], best["a2"], best["a3"]], candidates


def exact_semantic_search(
    base,
    e07,
    mod,
    stage1_args,
    M,
    burden_model,
    context,
    root_episode_state,
    root_state,
):
    """
    ORACLE DIAGNOSTIC.

    Uses the exact symbolic transition already implemented by Experiment 07:
      e07.simulate_state_after_action(...)

    That function mirrors the live ordered semantic fault latch:
    a matching recovery clears the first active failure; a wrong action is a no-op.

    Value, burden, and ranking objective are otherwise identical to learned_search.
    """
    eps = 1e-12
    actions = list(base.ACTIONS)
    candidates = []

    v1 = base.value_scores(M, root_state)

    for a1 in actions:
        ep1, s1 = e07.simulate_state_after_action(
            mod,
            root_episode_state,
            a1,
            M["features"],
            stage1_args,
        )
        b1 = base.predict_burden(M, burden_model, context, s1)
        v2 = base.value_scores(M, s1)

        for a2 in actions:
            ep2, s2 = e07.simulate_state_after_action(
                mod,
                ep1,
                a2,
                M["features"],
                stage1_args,
            )
            b2 = base.predict_burden(M, burden_model, context, s2)
            v3 = base.value_scores(M, s2)

            for a3 in actions:
                ep3, s3 = e07.simulate_state_after_action(
                    mod,
                    ep2,
                    a3,
                    M["features"],
                    stage1_args,
                )
                b3 = base.predict_burden(M, burden_model, context, s3)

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
                        "v1_selected": float(v1[a1]),
                        "v2_selected": float(v2[a2]),
                        "v3_selected": float(v3[a3]),
                        "value_log_score": float(value_log_score),
                    }
                )

    candidates.sort(key=candidate_sort_key)
    best = candidates[0]
    return [best["a1"], best["a2"], best["a3"]], candidates


def find_plan_row(candidates, plan):
    for rank, r in enumerate(candidates, start=1):
        if [r["a1"], r["a2"], r["a3"]] == list(plan):
            return rank, r
    raise RuntimeError(f"Plan not found in candidate list: {plan}")


def ranking_record(
    selector,
    triple,
    seed,
    oracle,
    chosen,
    candidates,
):
    oracle_rank, oracle_row = find_plan_row(candidates, oracle)
    chosen_rank, chosen_row = find_plan_row(candidates, chosen)

    return {
        "selector": selector,
        "seed": seed,
        "failure1": triple[0],
        "failure2": triple[1],
        "failure3": triple[2],
        "oracle_a1": oracle[0],
        "oracle_a2": oracle[1],
        "oracle_a3": oracle[2],
        "chosen_a1": chosen[0],
        "chosen_a2": chosen[1],
        "chosen_a3": chosen[2],
        "oracle_rank": oracle_rank,
        "oracle_top1": int(oracle_rank <= 1),
        "oracle_top3": int(oracle_rank <= 3),
        "oracle_top5": int(oracle_rank <= 5),
        "oracle_top10": int(oracle_rank <= 10),
        "chosen_rank": chosen_rank,
        "oracle_b1": oracle_row["b1"],
        "oracle_b2": oracle_row["b2"],
        "oracle_b3": oracle_row["b3"],
        "oracle_value_log_score": oracle_row["value_log_score"],
        "chosen_b1": chosen_row["b1"],
        "chosen_b2": chosen_row["b2"],
        "chosen_b3": chosen_row["b3"],
        "chosen_value_log_score": chosen_row["value_log_score"],
        "oracle_minus_chosen_b1": oracle_row["b1"] - chosen_row["b1"],
        "oracle_minus_chosen_b2": oracle_row["b2"] - chosen_row["b2"],
        "oracle_minus_chosen_b3": oracle_row["b3"] - chosen_row["b3"],
        "oracle_minus_chosen_value_log_score": (
            oracle_row["value_log_score"] - chosen_row["value_log_score"]
        ),
    }


def evaluate_rankings(
    base,
    e07,
    e09,
    mod,
    stage1_args,
    M,
    adapted_transition,
    original_burden,
    adapted_burden,
    triples,
    trials,
    seed0,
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

                oracle = [
                    e07.FAILURE_TO_ACTION[f]
                    for f in triple
                ]

                selectors = []

                plan, candidates = learned_search(
                    base,
                    M,
                    adapted_transition,
                    original_burden,
                    ep["context"],
                    ep["h3"],
                )
                selectors.append(
                    (
                        "learned15B_transition__original_exp12_burden",
                        plan,
                        candidates,
                    )
                )

                plan, candidates = learned_search(
                    base,
                    M,
                    adapted_transition,
                    adapted_burden,
                    ep["context"],
                    ep["h3"],
                )
                selectors.append(
                    (
                        "learned15B_transition__adapted_exp15A_burden",
                        plan,
                        candidates,
                    )
                )

                plan, candidates = exact_semantic_search(
                    base,
                    e07,
                    mod,
                    stage1_args,
                    M,
                    adapted_burden,
                    ep["context"],
                    ep["episode_state"],
                    ep["h3"],
                )
                selectors.append(
                    (
                        "exact_semantic_transition__adapted_exp15A_burden",
                        plan,
                        candidates,
                    )
                )

                for selector, chosen, candidates in selectors:
                    rows.append(
                        ranking_record(
                            selector,
                            triple,
                            seed,
                            oracle,
                            chosen,
                            candidates,
                        )
                    )

            except Exception as ex:
                errors.append(
                    {
                        "phase": "ranking",
                        "seed": seed,
                        "failure1": triple[0],
                        "failure2": triple[1],
                        "failure3": triple[2],
                        "error": f"{type(ex).__name__}: {ex}",
                    }
                )
            finally:
                e07.safe_disconnect()

            done += 1
            if done % 10 == 0 or done == total:
                print(f"Ranking diagnostic: {done}/{total}")

    return pd.DataFrame(rows), pd.DataFrame(errors)


def plan_for_selector(
    selector,
    base,
    e07,
    mod,
    stage1_args,
    M,
    adapted_transition,
    original_burden,
    adapted_burden,
    ep,
):
    if selector == "learned15B_transition__original_exp12_burden":
        plan, _ = learned_search(
            base,
            M,
            adapted_transition,
            original_burden,
            ep["context"],
            ep["h3"],
        )
        return plan

    if selector == "learned15B_transition__adapted_exp15A_burden":
        plan, _ = learned_search(
            base,
            M,
            adapted_transition,
            adapted_burden,
            ep["context"],
            ep["h3"],
        )
        return plan

    if selector == "exact_semantic_transition__adapted_exp15A_burden":
        plan, _ = exact_semantic_search(
            base,
            e07,
            mod,
            stage1_args,
            M,
            adapted_burden,
            ep["context"],
            ep["episode_state"],
            ep["h3"],
        )
        return plan

    raise RuntimeError(f"Unknown selector: {selector}")


def run_live_selector(
    selector,
    triple,
    seed,
    base,
    e07,
    e09,
    mod,
    stage1_args,
    M,
    adapted_transition,
    original_burden,
    adapted_burden,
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

        plan = plan_for_selector(
            selector,
            base,
            e07,
            mod,
            stage1_args,
            M,
            adapted_transition,
            original_burden,
            adapted_burden,
            ep,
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
            clears.append(int(result["fault_cleared"]))

        return {
            "run_ok": 1,
            "error": "",
            "selector": selector,
            "seed": seed,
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
                len(ep["episode_state"]["active_failures"]) == 0
            ),
            "runtime_s": time.perf_counter() - t0,
        }

    except Exception as ex:
        return {
            "run_ok": 0,
            "error": f"{type(ex).__name__}: {ex}",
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
    base,
    e07,
    e09,
    mod,
    stage1_args,
    M,
    adapted_transition,
    original_burden,
    adapted_burden,
    triples,
    trials,
    seed0,
):
    selectors = [
        "learned15B_transition__original_exp12_burden",
        "learned15B_transition__adapted_exp15A_burden",
        "exact_semantic_transition__adapted_exp15A_burden",
    ]

    rows = []
    total = len(selectors) * len(triples) * trials
    done = 0

    for selector in selectors:
        for ti, triple in enumerate(triples):
            for trial in range(trials):
                seed = seed0 + ti * 10000 + trial
                rows.append(
                    run_live_selector(
                        selector,
                        triple,
                        seed,
                        base,
                        e07,
                        e09,
                        mod,
                        stage1_args,
                        M,
                        adapted_transition,
                        original_burden,
                        adapted_burden,
                    )
                )
                done += 1
                if done % 20 == 0 or done == total:
                    print(f"Live diagnostic: {done}/{total}")

    return pd.DataFrame(rows)


def summarize_rankings(df):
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
            mean_oracle_value_log_score=("oracle_value_log_score", "mean"),
            mean_chosen_value_log_score=("chosen_value_log_score", "mean"),
        )
        .reset_index()
    )


def summarize_live(df):
    good = df[df["run_ok"].eq(1)].copy()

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
    overall.insert(1, "ordered_triple", "OVERALL")

    good["ordered_triple"] = (
        good["failure1"]
        + " -> "
        + good["failure2"]
        + " -> "
        + good["failure3"]
    )

    by_triple = (
        good.groupby(["selector", "ordered_triple"])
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

    return pd.concat([overall, by_triple], ignore_index=True)


def burden_wiring_audit(base, M, adapted_burden):
    """
    Explicitly document what 15A's loader returns versus the separately saved
    Exp15A adapted burden artifact.
    """
    return pd.DataFrame(
        [
            {
                "item": "base.load_models()['burden']",
                "source_expected_from_15A_code": "stage2_residual_burden_model_exp12.joblib",
                "object_id": id(M["burden"]),
            },
            {
                "item": "explicit adapted burden",
                "source_expected_from_15A_code": "stage2_residual_burden_model_exp15A.joblib",
                "object_id": id(adapted_burden),
            },
        ]
    )


def main():
    cli = parse_args()
    ensure_pybullet()

    RESULTS.mkdir(parents=True, exist_ok=True)

    base = load_module(EXP15A_PATH, "exp15A_base_for_exp15C")
    e07 = load_module(EXP07_PATH, "exp07_for_exp15C")
    e09 = load_module(EXP09_PATH, "exp09_for_exp15C")

    mod = e07.load_stage1_module()
    stage1_args = e07.stage1_args(mod, cli.gui)

    M, adapted_transition, adapted_burden = load_all_models(base)
    original_burden = M["burden"]
    triples = base.triple_families()

    print("=" * 150)
    print("STAGE 2 — EXPERIMENT 15C: SEARCH-OBJECTIVE / EXACT-TRANSITION DIAGNOSTIC")
    print("=" * 150)
    print(f"Ordered triples:            {len(triples)}")
    print(f"Held-out trials/triple:     {cli.trials_per_triple}")
    print(f"Held-out seed base:         {cli.test_seed}")
    print("Value model:                FROZEN Exp10")
    print("Transition A/B:             FROZEN rollout-adapted Exp15B")
    print("Transition C:               EXACT semantic simulator transition (oracle diagnostic)")
    print("Burden A:                   original Exp12")
    print("Burden B/C:                 adapted Exp15A")
    print("Search objective:           IDENTICAL across all selectors")
    print()

    audit = burden_wiring_audit(base, M, adapted_burden)
    audit_path = RESULTS / "experiment15C_burden_wiring_audit.csv"
    audit.to_csv(audit_path, index=False)

    rank_df, rank_errors = evaluate_rankings(
        base,
        e07,
        e09,
        mod,
        stage1_args,
        M,
        adapted_transition,
        original_burden,
        adapted_burden,
        triples,
        cli.trials_per_triple,
        cli.test_seed,
    )

    rank_path = RESULTS / "experiment15C_search_ranking_detail.csv"
    rank_summary_path = RESULTS / "experiment15C_search_ranking_summary.csv"
    rank_errors_path = RESULTS / "experiment15C_ranking_errors.csv"

    rank_df.to_csv(rank_path, index=False)
    rank_errors.to_csv(rank_errors_path, index=False)

    if len(rank_errors):
        print(rank_errors.to_string(index=False))
        raise RuntimeError("Experiment 15C ranking diagnostic had backend errors.")

    rank_summary = summarize_rankings(rank_df)
    rank_summary.to_csv(rank_summary_path, index=False)

    live_df = pd.DataFrame()
    live_summary = pd.DataFrame()
    live_path = RESULTS / "experiment15C_live_depth3_episodes.csv"
    live_summary_path = RESULTS / "experiment15C_live_depth3_summary.csv"
    live_errors_path = RESULTS / "experiment15C_live_depth3_errors.csv"

    if not cli.skip_live:
        live_df = evaluate_live(
            base,
            e07,
            e09,
            mod,
            stage1_args,
            M,
            adapted_transition,
            original_burden,
            adapted_burden,
            triples,
            cli.trials_per_triple,
            cli.test_seed,
        )
        live_df.to_csv(live_path, index=False)

        live_errors = live_df[~live_df["run_ok"].eq(1)].copy()
        live_errors.to_csv(live_errors_path, index=False)

        if len(live_errors):
            print(live_errors.to_string(index=False))
            raise RuntimeError("Experiment 15C live diagnostic had backend errors.")

        live_summary = summarize_live(live_df)
        live_summary.to_csv(live_summary_path, index=False)

    print("\n" + "=" * 150)
    print("EXPERIMENT 15C SUMMARY")
    print("=" * 150)

    print("\n1) BURDEN-MODEL WIRING AUDIT")
    print(audit.to_string(index=False))

    print("\n2) HELD-OUT ORACLE-PLAN SEARCH RANKING")
    print(rank_summary.to_string(index=False))

    if not cli.skip_live:
        print("\n3) LIVE DEPTH-3 RECOVERY")
        overall = live_summary[live_summary["ordered_triple"].eq("OVERALL")]
        print(overall.to_string(index=False))

        print("\n4) EXACT-TRANSITION SEARCH BY ORDERED TRIPLE")
        exact_rows = live_summary[
            live_summary["selector"].eq(
                "exact_semantic_transition__adapted_exp15A_burden"
            )
            & ~live_summary["ordered_triple"].eq("OVERALL")
        ]
        print(
            exact_rows[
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
    paths = [
        audit_path,
        rank_path,
        rank_summary_path,
        rank_errors_path,
    ]
    if not cli.skip_live:
        paths += [
            live_path,
            live_summary_path,
            live_errors_path,
        ]
    for p in paths:
        print(f"  {p}")

    print(
        "\nInterpretation guide:\n"
        "- First compare learned15B+original burden vs learned15B+adapted burden. "
        "If they differ, the 15B burden wiring mattered and the corrected result "
        "should be used going forward.\n"
        "- Then compare learned15B+adapted burden vs exact semantic transition+adapted burden. "
        "If exact-transition top-1/live success is near 1.0, the remaining small transition "
        "errors are decision-critical. If exact-transition ranking is still poor, the "
        "value/burden/search objective is the remaining bottleneck.\n"
        "- The exact semantic selector is an oracle diagnostic only; do not present it "
        "as a deployable learned planner."
    )


if __name__ == "__main__":
    main()
