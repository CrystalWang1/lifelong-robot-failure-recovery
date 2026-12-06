"""
Stage 2 Experiment 14 v2 — Horizon-Failure Diagnostic

Fixes v1 failure by:
1. saving raw diagnostic rows BEFORE any aggregation,
2. never assuming root one-step diagnostics contain successful rows,
3. printing the actual root-action exception if all root rows fail,
4. continuing to summarize burden, rollout, and ranking diagnostics even if one
   diagnostic block has problems.

Run:
    py experiments\14_horizon_failure_diagnostic_v2.py
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

EXP07 = ROOT / "experiments" / "07_live_compound_execution.py"
EXP09 = ROOT / "experiments" / "09_history_aware_search.py"
EXP13 = ROOT / "experiments" / "13_three_step_learned_search.py"

STAGE1 = ROOT.parent / "pybullet_failure_recover_mir250_ur5"

VALUE = MODELS / "stage2_transition_adapted_value_exp10.joblib"
TRANS = MODELS / "stage2_learned_transition_model_exp12.joblib"
BURDEN = MODELS / "stage2_residual_burden_model_exp12.joblib"

ACTIONS = [
    "RETRY_MOTION",
    "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "RETRY_ARM_IK",
    "REACQUIRE_OBJECT",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--trials-per-triple", type=int, default=5)
    p.add_argument("--seed", type=int, default=130027)
    p.add_argument("--gui", action="store_true")
    return p.parse_args()


def ensure_pybullet():
    try:
        import pybullet  # noqa: F401
        return
    except Exception:
        pass

    py = STAGE1 / ".venv" / "Scripts" / "python.exe"

    if not py.exists():
        raise RuntimeError(f"Stage1 Python missing: {py}")

    if os.environ.get("EXP14V2_REEXEC") == "1":
        raise RuntimeError("PyBullet still unavailable after re-exec.")

    env = os.environ.copy()
    env["EXP14V2_REEXEC"] = "1"

    print(f"Re-running under Stage1 Python:\n  {py}\n")

    r = subprocess.run(
        [str(py), str(Path(__file__).resolve()), *sys.argv[1:]],
        cwd=str(ROOT),
        env=env,
    )
    raise SystemExit(r.returncode)


def load_script(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(path)

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_models():
    vb = joblib.load(VALUE)
    tb = joblib.load(TRANS)
    bb = joblib.load(BURDEN)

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


def mean_state_mae(a, b, features):
    return float(
        np.mean(
            [
                abs(float(a[f]) - float(b[f]))
                for f in features
            ]
        )
    )


def pred_next(e13, M, ctx, state, action):
    return e13.batch_predict_next(
        M["transition"],
        [ctx],
        [state],
        [action],
        M["features"],
        M["transition_ctx_cols"],
        M["transition_state_cols"],
    )[0]


def pred_burden(e13, M, ctx, state):
    return float(
        e13.batch_predict_burden(
            M["burden"],
            [ctx],
            [state],
            M["features"],
            M["burden_ctx_cols"],
            M["burden_state_cols"],
        )[0]
    )


def fresh(e13, e07, e09, mod, args, M, triple, seed):
    return e13.build_triple_episode(
        e07,
        e09,
        mod,
        args,
        M["features"],
        triple,
        seed,
    )


def root_action_diag(e13, e07, e09, mod, args, M, triple, seed):
    rows = []
    expected = e07.FAILURE_TO_ACTION[triple[0]]

    for action in ACTIONS:
        e07.safe_disconnect()

        base = {
            "failure1": triple[0],
            "failure2": triple[1],
            "failure3": triple[2],
            "matched_seed": int(seed),
            "action": action,
            "is_oracle_first_action": int(action == expected),
        }

        try:
            ep = fresh(
                e13,
                e07,
                e09,
                mod,
                args,
                M,
                triple,
                seed,
            )

            pred = pred_next(
                e13,
                M,
                ep["context"],
                ep["h3"],
                action,
            )

            result = e07.execute_credited_action(
                mod,
                ep["ctx"],
                ep["episode_state"],
                action,
                args,
            )

            true_next = e07.observe_state(
                mod,
                ep["ctx"],
                ep["episode_state"],
                M["features"],
                args,
            )

            row = {
                **base,
                "run_ok": 1,
                "error": "",
                "fault_cleared": int(result["fault_cleared"]),
                "transition_mae": mean_state_mae(
                    pred,
                    true_next,
                    M["features"],
                ),
            }

            for f in M["features"]:
                row[f"abs_err__{f}"] = abs(
                    float(pred[f]) - float(true_next[f])
                )

            rows.append(row)

        except Exception as ex:
            rows.append(
                {
                    **base,
                    "run_ok": 0,
                    "error": f"{type(ex).__name__}: {ex}",
                    "fault_cleared": np.nan,
                    "transition_mae": np.nan,
                }
            )

        finally:
            e07.safe_disconnect()

    return rows


def rollout_diag(e13, e07, e09, mod, args, M, triple, seed):
    e07.safe_disconnect()

    ep = fresh(
        e13,
        e07,
        e09,
        mod,
        args,
        M,
        triple,
        seed,
    )

    try:
        ctx = ep["ctx"]
        episode_state = ep["episode_state"]
        context = ep["context"]

        oracle = [
            e07.FAILURE_TO_ACTION[f]
            for f in triple
        ]

        chosen, plans = e13.learned_depth3_search(
            M,
            context,
            ep["h3"],
        )

        oracle_rank = None
        oracle_record = None

        for i, r in enumerate(plans, start=1):
            if (
                r["a1"],
                r["a2"],
                r["a3"],
            ) == tuple(oracle):
                oracle_rank = i
                oracle_record = r
                break

        if oracle_rank is None:
            raise RuntimeError("Oracle plan missing from candidate list.")

        true_states = [ep["h3"]]

        for a in oracle:
            result = e07.execute_credited_action(
                mod,
                ctx,
                episode_state,
                a,
                args,
            )

            if int(result["fault_cleared"]) != 1:
                raise RuntimeError(
                    f"Oracle action failed to clear fault: {a}"
                )

            true_states.append(
                e07.observe_state(
                    mod,
                    ctx,
                    episode_state,
                    M["features"],
                    args,
                )
            )

        burden_rows = []

        for depth, state in enumerate(true_states):
            true_remaining = 3 - depth
            pb = pred_burden(
                e13,
                M,
                context,
                state,
            )

            burden_rows.append(
                {
                    "failure1": triple[0],
                    "failure2": triple[1],
                    "failure3": triple[2],
                    "matched_seed": int(seed),
                    "depth": int(depth),
                    "true_remaining": int(true_remaining),
                    "predicted_burden": float(pb),
                    "abs_burden_error": abs(
                        float(pb) - float(true_remaining)
                    ),
                }
            )

        tf_rows = []
        rec_rows = []
        imagined = true_states[0]

        for depth, action in enumerate(oracle, start=1):
            # teacher forced
            p_tf = pred_next(
                e13,
                M,
                context,
                true_states[depth - 1],
                action,
            )

            tf_rows.append(
                {
                    "failure1": triple[0],
                    "failure2": triple[1],
                    "failure3": triple[2],
                    "matched_seed": int(seed),
                    "depth": depth,
                    "action": action,
                    "teacher_forced_mae": mean_state_mae(
                        p_tf,
                        true_states[depth],
                        M["features"],
                    ),
                }
            )

            # recursive rollout
            imagined = pred_next(
                e13,
                M,
                context,
                imagined,
                action,
            )

            rec_rows.append(
                {
                    "failure1": triple[0],
                    "failure2": triple[1],
                    "failure3": triple[2],
                    "matched_seed": int(seed),
                    "depth": depth,
                    "action": action,
                    "recursive_mae": mean_state_mae(
                        imagined,
                        true_states[depth],
                        M["features"],
                    ),
                }
            )

        rank_row = {
            "failure1": triple[0],
            "failure2": triple[1],
            "failure3": triple[2],
            "matched_seed": int(seed),
            "oracle_rank": int(oracle_rank),
            "oracle_top1": int(oracle_rank == 1),
            "oracle_top3": int(oracle_rank <= 3),
            "oracle_top5": int(oracle_rank <= 5),
            "oracle_top10": int(oracle_rank <= 10),
            "selected_action1": chosen[0],
            "selected_action2": chosen[1],
            "selected_action3": chosen[2],
            "oracle_pred_burden1": float(oracle_record["b1"]),
            "oracle_pred_burden2": float(oracle_record["b2"]),
            "oracle_pred_burden3": float(oracle_record["b3"]),
        }

        return burden_rows, tf_rows, rec_rows, rank_row

    finally:
        e07.safe_disconnect()


def summarize_root(rdf):
    good = rdf.loc[rdf["run_ok"].eq(1)].copy()

    if good.empty:
        return pd.DataFrame(
            columns=[
                "group",
                "n",
                "mean_transition_mae",
                "median_transition_mae",
                "actual_clear_rate",
            ]
        )

    out = (
        good.groupby("is_oracle_first_action")
        .agg(
            n=("transition_mae", "size"),
            mean_transition_mae=("transition_mae", "mean"),
            median_transition_mae=("transition_mae", "median"),
            actual_clear_rate=("fault_cleared", "mean"),
        )
        .reset_index()
    )

    out["group"] = out["is_oracle_first_action"].map(
        {
            0: "wrong_candidate_actions",
            1: "oracle_first_action",
        }
    )

    return out[
        [
            "group",
            "n",
            "mean_transition_mae",
            "median_transition_mae",
            "actual_clear_rate",
        ]
    ]


def summarize_burden(bdf):
    if bdf.empty:
        return pd.DataFrame()

    return (
        bdf.groupby("true_remaining")
        .agg(
            n=("predicted_burden", "size"),
            mean_predicted_burden=("predicted_burden", "mean"),
            mean_abs_error=("abs_burden_error", "mean"),
            median_abs_error=("abs_burden_error", "median"),
        )
        .reset_index()
        .sort_values("true_remaining", ascending=False)
    )


def summarize_rollout(tdf, rdf):
    if tdf.empty or rdf.empty:
        return pd.DataFrame()

    a = (
        tdf.groupby("depth")
        .agg(
            teacher_forced_mae=("teacher_forced_mae", "mean")
        )
        .reset_index()
    )

    b = (
        rdf.groupby("depth")
        .agg(
            recursive_mae=("recursive_mae", "mean")
        )
        .reset_index()
    )

    out = a.merge(b, on="depth")

    out["recursive_minus_teacher_forced"] = (
        out["recursive_mae"] - out["teacher_forced_mae"]
    )

    return out


def summarize_rank(rkdf):
    if rkdf.empty:
        return pd.DataFrame()

    return pd.DataFrame(
        [
            {
                "n": len(rkdf),
                "oracle_top1_rate": float(rkdf["oracle_top1"].mean()),
                "oracle_top3_rate": float(rkdf["oracle_top3"].mean()),
                "oracle_top5_rate": float(rkdf["oracle_top5"].mean()),
                "oracle_top10_rate": float(rkdf["oracle_top10"].mean()),
                "mean_oracle_rank": float(rkdf["oracle_rank"].mean()),
                "median_oracle_rank": float(rkdf["oracle_rank"].median()),
            }
        ]
    )


def main():
    cli = parse_args()
    ensure_pybullet()
    RESULTS.mkdir(parents=True, exist_ok=True)

    e07 = load_script(EXP07, "e07x14v2")
    e09 = load_script(EXP09, "e09x14v2")
    e13 = load_script(EXP13, "e13x14v2")

    mod = e07.load_stage1_module()
    args = e07.stage1_args(mod, cli.gui)
    M = load_models()

    triples = e13.triple_families()
    total = len(triples) * cli.trials_per_triple

    print("=" * 126)
    print("STAGE 2 — EXPERIMENT 14 v2: HORIZON-FAILURE DIAGNOSTIC")
    print("=" * 126)
    print(f"Diagnostic triple tasks: {total}")
    print("No model retraining occurs.\n")

    root_rows = []
    burden_rows = []
    tf_rows = []
    rec_rows = []
    rank_rows = []
    errors = []

    k = 0

    for ti, triple in enumerate(triples):
        for trial in range(cli.trials_per_triple):
            seed = cli.seed + ti * 10000 + trial

            rr = root_action_diag(
                e13,
                e07,
                e09,
                mod,
                args,
                M,
                triple,
                seed,
            )

            for r in rr:
                r["trial"] = trial
                root_rows.append(r)
                if not r["run_ok"]:
                    errors.append(
                        {
                            "diagnostic": "root_action",
                            **r,
                        }
                    )

            try:
                b, tf, rec, rank = rollout_diag(
                    e13,
                    e07,
                    e09,
                    mod,
                    args,
                    M,
                    triple,
                    seed,
                )

                for r in b:
                    r["trial"] = trial
                    burden_rows.append(r)

                for r in tf:
                    r["trial"] = trial
                    tf_rows.append(r)

                for r in rec:
                    r["trial"] = trial
                    rec_rows.append(r)

                rank["trial"] = trial
                rank_rows.append(rank)

            except Exception as ex:
                errors.append(
                    {
                        "diagnostic": "oracle_rollout",
                        "failure1": triple[0],
                        "failure2": triple[1],
                        "failure3": triple[2],
                        "matched_seed": seed,
                        "trial": trial,
                        "error": f"{type(ex).__name__}: {ex}",
                    }
                )

            k += 1
            print(
                f"completed {k}/{total}: "
                f"{triple[0]} -> {triple[1]} -> {triple[2]} "
                f"seed={seed}"
            )

    rdf = pd.DataFrame(root_rows)
    bdf = pd.DataFrame(burden_rows)
    tdf = pd.DataFrame(tf_rows)
    rcdf = pd.DataFrame(rec_rows)
    rkdf = pd.DataFrame(rank_rows)
    edf = pd.DataFrame(errors)

    # Save raw data FIRST, before any aggregation.
    raw_paths = {
        "root": RESULTS / "experiment14_v2_root_all_action_transitions.csv",
        "burden": RESULTS / "experiment14_v2_burden_diagnostic.csv",
        "teacher": RESULTS / "experiment14_v2_teacher_forced_rollout.csv",
        "recursive": RESULTS / "experiment14_v2_recursive_rollout.csv",
        "rank": RESULTS / "experiment14_v2_search_ranking.csv",
        "errors": RESULTS / "experiment14_v2_errors.csv",
    }

    rdf.to_csv(raw_paths["root"], index=False)
    bdf.to_csv(raw_paths["burden"], index=False)
    tdf.to_csv(raw_paths["teacher"], index=False)
    rcdf.to_csv(raw_paths["recursive"], index=False)
    rkdf.to_csv(raw_paths["rank"], index=False)
    edf.to_csv(raw_paths["errors"], index=False)

    print()
    print("RAW DATA SAVED BEFORE AGGREGATION.")
    print(
        f"Root diagnostic successes: "
        f"{int(rdf['run_ok'].sum()) if 'run_ok' in rdf.columns else 0}"
        f"/{len(rdf)}"
    )

    if (
        "run_ok" in rdf.columns
        and int(rdf["run_ok"].sum()) == 0
    ):
        print("\nROOT DIAGNOSTIC FAILED FOR ALL ACTIONS.")
        print("First unique errors:")
        if "error" in rdf.columns:
            print(
                rdf["error"]
                .dropna()
                .drop_duplicates()
                .head(10)
                .to_string(index=False)
            )

    rsum = summarize_root(rdf)
    bsum = summarize_burden(bdf)
    rolsum = summarize_rollout(tdf, rcdf)
    sk = summarize_rank(rkdf)

    summary_paths = {
        "root_summary": RESULTS / "experiment14_v2_root_transition_summary.csv",
        "burden_summary": RESULTS / "experiment14_v2_burden_summary.csv",
        "rollout_summary": RESULTS / "experiment14_v2_rollout_summary.csv",
        "rank_summary": RESULTS / "experiment14_v2_search_ranking_summary.csv",
    }

    rsum.to_csv(summary_paths["root_summary"], index=False)
    bsum.to_csv(summary_paths["burden_summary"], index=False)
    rolsum.to_csv(summary_paths["rollout_summary"], index=False)
    sk.to_csv(summary_paths["rank_summary"], index=False)

    print()
    print("=" * 126)
    print("EXPERIMENT 14 v2 DIAGNOSTIC SUMMARY")
    print("=" * 126)

    print("\n1) TRIPLE-ROOT ONE-STEP TRANSITION EXTRAPOLATION")
    print(
        rsum.to_string(index=False)
        if not rsum.empty
        else "No successful root transition diagnostics."
    )

    print("\n2) RESIDUAL-BURDEN EXTRAPOLATION")
    print(
        bsum.to_string(index=False)
        if not bsum.empty
        else "No burden diagnostics available."
    )

    print("\n3) TEACHER-FORCED VS RECURSIVE ROLLOUT ERROR")
    print(
        rolsum.to_string(index=False)
        if not rolsum.empty
        else "No rollout diagnostics available."
    )

    print("\n4) ORACLE-SEQUENCE SEARCH RANKING")
    print(
        sk.to_string(index=False)
        if not sk.empty
        else "No search-ranking diagnostics available."
    )

    print(f"\nDiagnostic backend errors: {len(edf)}")

    print("\nSaved:")
    for p in list(raw_paths.values()) + list(summary_paths.values()):
        print(f"  {p}")

    print("\nInterpretation:")
    print("  High root MAE => triple-state dynamics extrapolation problem.")
    print("  Burden 3/2/1/0 collapse => burden extrapolation problem.")
    print("  Recursive MAE >> teacher-forced MAE => recursive rollout compounding.")
    print("  Good prediction metrics but poor oracle rank => search objective/ranking problem.")


if __name__ == "__main__":
    main()
