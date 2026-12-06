
"""
Stage 2 Experiment 15L — Final Multi-Seed Robustness Validation

Purpose
-------
Freeze architecture development and validate the two strongest methods on the
same independent held-out episodes:

    Exp15J   : direct whole-plan outcome scoring, OPEN LOOP
    Exp15K-v2: context-preserving direct outcome scoring + VERIFIED REPLANNING

Default design
--------------
5 NEW independent seed bases
12 ordered triple conditions
5 trials per triple per seed base
= 60 episodes per seed base
= 300 paired held-out episodes total

Default test seed bases intentionally avoid the 15J and 15K-v2 training bases.

Primary outputs
---------------
- success rate by seed set and method
- mean and SD across seed sets
- paired episode-level win/loss table
- exact two-sided McNemar/binomial test
- first-step and per-step clear rates
- runtime comparison

No retraining occurs in 15L.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import os
import subprocess
import sys
import time
import traceback
import warnings
from pathlib import Path

warnings.filterwarnings(
    "ignore",
    message=r"`sklearn\.utils\.parallel\.delayed` should be used with "
            r"`sklearn\.utils\.parallel\.Parallel`.*",
    category=UserWarning,
)

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

EXP07_PATH = ROOT / "experiments" / "07_live_compound_execution.py"
EXP09_PATH = ROOT / "experiments" / "09_history_aware_search.py"
EXP15A_PATH = ROOT / "experiments" / "15A_burden_horizon_adaptation_v2.py"
EXP15D_PATH = ROOT / "experiments" / "15D_decision_critical_feature_repair_diagnostic_v4.py"
EXP15J_PATH = ROOT / "experiments" / "15J_direct_sequence_outcome_model.py"
EXP15K2_PATH = ROOT / "experiments" / "15K_v2_context_preserving_direct_outcome_replanning.py"

STAGE1_ROOT = ROOT.parent / "pybullet_failure_recover_mir250_ur5"

J_MODEL_PATH = MODELS / "stage2_direct_sequence_outcome_exp15J.joblib"
K2_MODEL_PATH = MODELS / "stage2_context_preserving_direct_outcome_exp15K_v2.joblib"

DEFAULT_SEED_BASES = [230027, 330027, 530027, 730027, 830027]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--seed-bases",
        type=int,
        nargs="+",
        default=DEFAULT_SEED_BASES,
        help="Independent held-out seed bases. Default: 230027 330027 530027 730027 830027",
    )
    p.add_argument("--trials-per-triple", type=int, default=5)
    p.add_argument("--gui", action="store_true")
    return p.parse_args()


def ensure_pybullet():
    try:
        import pybullet  # noqa
        return
    except Exception:
        pass

    py = STAGE1_ROOT / ".venv" / "Scripts" / "python.exe"
    if not py.exists():
        raise RuntimeError(f"Stage1 Python missing: {py}")

    if os.environ.get("EXP15L_REEXEC") == "1":
        raise RuntimeError("PyBullet unavailable after re-exec.")

    env = os.environ.copy()
    env["EXP15L_REEXEC"] = "1"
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


def exact_two_sided_binomial_pvalue(k, n, p=0.5):
    """
    Exact two-sided binomial test for McNemar discordant pairs.
    Equivalent to scipy.stats.binomtest(k, n, p=.5).pvalue for p=.5,
    implemented here so 15L does not depend on SciPy.
    """
    if n == 0:
        return 1.0

    probs = []
    pk = math.comb(n, k) * (p ** k) * ((1 - p) ** (n - k))
    tol = 1e-15

    for i in range(n + 1):
        pi = math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i))
        if pi <= pk + tol:
            probs.append(pi)

    return min(1.0, float(sum(probs)))


def load_models(jmod):
    j_art = joblib.load(J_MODEL_PATH)
    j_model = j_art.get("model") if isinstance(j_art, dict) else None
    if j_model is None:
        raise RuntimeError("Could not load Exp15J model.")

    k_art = joblib.load(K2_MODEL_PATH)
    if not isinstance(k_art, dict):
        raise RuntimeError("Unexpected Exp15K-v2 artifact format.")

    h3 = k_art.get("h3_model")
    h2 = k_art.get("h2_model")
    h1 = k_art.get("h1_model")

    if h3 is None or h2 is None or h1 is None:
        raise RuntimeError("Exp15K-v2 artifact missing H=3/H=2/H=1 models.")

    return j_model, h3, h2, h1


def run_all(
    jmod,
    k2mod,
    base,
    e07,
    e09,
    v4,
    mod,
    stage1_args,
    M,
    j_model,
    h3,
    h2,
    h1,
    triples,
    seed_bases,
    trials_per_triple,
):
    rows = []
    errors = []

    total_pairs = len(seed_bases) * len(triples) * trials_per_triple
    done = 0

    for set_index, seed_base in enumerate(seed_bases, 1):
        for ti, triple in enumerate(triples):
            for trial in range(trials_per_triple):
                seed = seed_base + ti * 10000 + trial

                # Run Exp15J open-loop.
                try:
                    jrow = jmod.live_one(
                        j_model,
                        base,
                        e07,
                        e09,
                        v4,
                        mod,
                        stage1_args,
                        M,
                        triple,
                        seed,
                    )
                except Exception as ex:
                    jrow = {
                        "run_ok": 0,
                        "error": f"{type(ex).__name__}: {ex}",
                        "traceback": traceback.format_exc(),
                    }

                # Run Exp15K-v2 closed-loop on the SAME condition/seed.
                try:
                    krow, _ = k2mod.run_episode(
                        h3,
                        h2,
                        h1,
                        base,
                        e07,
                        e09,
                        v4,
                        mod,
                        stage1_args,
                        M,
                        triple,
                        seed,
                        expected_first=None,
                    )
                except Exception as ex:
                    krow = {
                        "run_ok": 0,
                        "error": f"{type(ex).__name__}: {ex}",
                        "traceback": traceback.format_exc(),
                    }

                if int(jrow.get("run_ok", 0)) != 1 or int(krow.get("run_ok", 0)) != 1:
                    errors.append(
                        {
                            "seed_set": set_index,
                            "seed_base": seed_base,
                            "seed": seed,
                            "failure1": triple[0],
                            "failure2": triple[1],
                            "failure3": triple[2],
                            "15J_error": jrow.get("error", ""),
                            "15K_v2_error": krow.get("error", ""),
                            "15J_traceback": jrow.get("traceback", ""),
                            "15K_v2_traceback": krow.get("traceback", ""),
                        }
                    )
                else:
                    rows.append(
                        {
                            "seed_set": set_index,
                            "seed_base": seed_base,
                            "seed": seed,
                            "trial": trial,
                            "failure1": triple[0],
                            "failure2": triple[1],
                            "failure3": triple[2],

                            "15J_success": int(jrow["live_triple_success"]),
                            "15J_step1": float(jrow["step1_clear"]),
                            "15J_step2": float(jrow["step2_clear"]),
                            "15J_step3": float(jrow["step3_clear"]),
                            "15J_runtime_s": float(jrow["runtime_s"]),

                            "15K_v2_success": int(krow["live_triple_success"]),
                            "15K_v2_step1": float(krow["step1_clear"]),
                            "15K_v2_step2": float(krow["step2_clear"]),
                            "15K_v2_step3": float(krow["step3_clear"]),
                            "15K_v2_runtime_s": float(krow["runtime_s"]),
                        }
                    )

                done += 1
                print(
                    f"15L paired held-out episodes: {done}/{total_pairs}",
                    flush=True,
                )

    return pd.DataFrame(rows), pd.DataFrame(errors)


def per_seed_summary(df):
    out_rows = []
    for seed_set, g in df.groupby("seed_set"):
        seed_base = int(g["seed_base"].iloc[0])

        for method in ("15J", "15K_v2"):
            out_rows.append(
                {
                    "seed_set": seed_set,
                    "seed_base": seed_base,
                    "method": method,
                    "n": len(g),
                    "success_rate": g[f"{method}_success"].mean(),
                    "step1_clear_rate": g[f"{method}_step1"].mean(),
                    "step2_clear_rate": g[f"{method}_step2"].mean(),
                    "step3_clear_rate": g[f"{method}_step3"].mean(),
                    "mean_runtime_s": g[f"{method}_runtime_s"].mean(),
                }
            )

    return pd.DataFrame(out_rows)


def aggregate_summary(per_seed):
    return (
        per_seed.groupby("method")
        .agg(
            seed_sets=("seed_set", "size"),
            total_episodes=("n", "sum"),
            mean_success_rate_across_seed_sets=("success_rate", "mean"),
            sd_success_rate_across_seed_sets=("success_rate", "std"),
            min_seed_success_rate=("success_rate", "min"),
            max_seed_success_rate=("success_rate", "max"),
            mean_step1_clear_rate=("step1_clear_rate", "mean"),
            mean_step2_clear_rate=("step2_clear_rate", "mean"),
            mean_step3_clear_rate=("step3_clear_rate", "mean"),
            mean_runtime_s=("mean_runtime_s", "mean"),
        )
        .reset_index()
    )


def paired_summary(df):
    j = df["15J_success"].astype(int)
    k = df["15K_v2_success"].astype(int)

    both_success = int(((j == 1) & (k == 1)).sum())
    both_fail = int(((j == 0) & (k == 0)).sum())
    j_only = int(((j == 1) & (k == 0)).sum())
    k_only = int(((j == 0) & (k == 1)).sum())

    discordant = j_only + k_only
    pvalue = exact_two_sided_binomial_pvalue(min(j_only, k_only), discordant, 0.5)

    j_rate = float(j.mean())
    k_rate = float(k.mean())

    return pd.DataFrame(
        [
            {
                "n_paired_episodes": len(df),
                "15J_success_rate": j_rate,
                "15K_v2_success_rate": k_rate,
                "absolute_improvement": k_rate - j_rate,
                "relative_failure_reduction": (
                    ((1 - j_rate) - (1 - k_rate)) / (1 - j_rate)
                    if j_rate < 1
                    else np.nan
                ),
                "both_success": both_success,
                "both_fail": both_fail,
                "15J_only_success": j_only,
                "15K_v2_only_success": k_only,
                "discordant_pairs": discordant,
                "mcnemar_exact_two_sided_p": pvalue,
            }
        ]
    )


def main():
    cli = parse_args()
    ensure_pybullet()
    RESULTS.mkdir(parents=True, exist_ok=True)

    base = load_module(EXP15A_PATH, "e15a_l")
    e07 = load_module(EXP07_PATH, "e07_l")
    e09 = load_module(EXP09_PATH, "e09_l")
    v4 = load_module(EXP15D_PATH, "e15d_l")
    jmod = load_module(EXP15J_PATH, "e15j_l")
    k2mod = load_module(EXP15K2_PATH, "e15k2_l")

    mod = e07.load_stage1_module()
    stage1_args = e07.stage1_args(mod, cli.gui)
    M = base.load_models()
    triples = base.triple_families()

    j_model, h3, h2, h1 = load_models(jmod)

    print("=" * 150)
    print("STAGE 2 — EXPERIMENT 15L: FINAL MULTI-SEED ROBUSTNESS VALIDATION")
    print("=" * 150)
    print(f"Seed bases:              {cli.seed_bases}")
    print(f"Seed sets:               {len(cli.seed_bases)}")
    print(f"Triple orders/set:       {len(triples)}")
    print(f"Trials/triple/set:       {cli.trials_per_triple}")
    print(
        f"Paired episodes total:   "
        f"{len(cli.seed_bases) * len(triples) * cli.trials_per_triple}"
    )
    print("Methods:                 15J open-loop vs 15K-v2 verified replanning")
    print("Retraining:              NONE")
    print()

    df, errors = run_all(
        jmod,
        k2mod,
        base,
        e07,
        e09,
        v4,
        mod,
        stage1_args,
        M,
        j_model,
        h3,
        h2,
        h1,
        triples,
        cli.seed_bases,
        cli.trials_per_triple,
    )

    detail_path = RESULTS / "experiment15L_multiseed_paired_episodes.csv"
    errors_path = RESULTS / "experiment15L_multiseed_errors.csv"
    per_seed_path = RESULTS / "experiment15L_multiseed_per_seed_summary.csv"
    aggregate_path = RESULTS / "experiment15L_multiseed_aggregate_summary.csv"
    paired_path = RESULTS / "experiment15L_multiseed_paired_comparison.csv"

    df.to_csv(detail_path, index=False)
    errors.to_csv(errors_path, index=False)

    if len(errors):
        print("\nERRORS")
        print(
            errors[
                ["seed_set", "seed", "15J_error", "15K_v2_error"]
            ].to_string(index=False)
        )
        raise RuntimeError(
            "15L had execution errors. Inspect experiment15L_multiseed_errors.csv."
        )

    per_seed = per_seed_summary(df)
    aggregate = aggregate_summary(per_seed)
    paired = paired_summary(df)

    per_seed.to_csv(per_seed_path, index=False)
    aggregate.to_csv(aggregate_path, index=False)
    paired.to_csv(paired_path, index=False)

    print("\n" + "=" * 150)
    print("EXPERIMENT 15L SUMMARY")
    print("=" * 150)

    print("\n1) SUCCESS BY INDEPENDENT SEED SET")
    pivot = per_seed.pivot(
        index=["seed_set", "seed_base"],
        columns="method",
        values="success_rate",
    ).reset_index()
    if "15J" in pivot.columns and "15K_v2" in pivot.columns:
        pivot["K2_minus_J"] = pivot["15K_v2"] - pivot["15J"]
    print(pivot.to_string(index=False))

    print("\n2) ACROSS-SEED ROBUSTNESS")
    print(aggregate.to_string(index=False))

    print("\n3) PAIRED EPISODE-LEVEL COMPARISON")
    print(paired.to_string(index=False))

    print("\n4) STEP CLEAR RATES BY SEED SET")
    cols = [
        "seed_set",
        "seed_base",
        "method",
        "step1_clear_rate",
        "step2_clear_rate",
        "step3_clear_rate",
        "mean_runtime_s",
    ]
    print(per_seed[cols].to_string(index=False))

    print("\nSaved:")
    for p in (
        detail_path,
        errors_path,
        per_seed_path,
        aggregate_path,
        paired_path,
    ):
        print(f"  {p}")

    print(
        "\nInterpretation guide:\n"
        "- The architecture is robust if 15K-v2 remains consistently strong across "
        "independent seed sets and beats 15J on most/all sets.\n"
        "- The paired McNemar exact test uses only episodes where the methods differ; "
        "a small p-value supports a systematic performance difference rather than "
        "seed-specific fluctuation.\n"
        "- If results are stable, freeze the Stage 2 architecture and move to "
        "retention + one generalization stress test rather than additional planner tuning."
    )


if __name__ == "__main__":
    main()
