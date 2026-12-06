"""
V26.17 MULTI-SEED REPLICATION OF V26.16

Runs V26.16 independently across multiple seeds, archives each seed's artifacts,
and produces aggregate evidence for three-skill continual recovery learning.

Default seeds:
    52027, 53027, 54027

Primary replication criteria per seed:
1) at least one promotion occurs,
2) post-promotion local solve rate approaches 1.0,
3) post-promotion teacher escalation approaches 0.0,
4) promotion replay agreement >= configured threshold,
5) new-skill teaching fit >= configured threshold,
6) prior jam and target exact-memory retention >= 0.95,
7) held-out jam and target joint execution retention >= configured thresholds.

This wrapper does not alter V26.16. It invokes V26.16 as a subprocess so each
seed starts from the same frozen V26.10 student and prior validated KB.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
DATA = ROOT / "data"
RES = ROOT / "results"
MOD = ROOT / "models"

V2616 = EXP / "research_v26_16_invariant_preserving_memory_expansion.py"

SEED_RES_DIR = RES / "v26_17_multiseed"
SEED_DATA_DIR = DATA / "v26_17_multiseed"
SEED_MODEL_DIR = MOD / "v26_17_multiseed"

SEED_SUMMARY_OUT = RES / "research_v26_17_seed_summary.csv"
ROUND_SUMMARY_OUT = RES / "research_v26_17_round_summary.csv"
AGG_SUMMARY_OUT = RES / "research_v26_17_aggregate_summary.csv"
PROMOTION_SUMMARY_OUT = RES / "research_v26_17_promotion_summary.csv"

V16_ROUND = RES / "research_v26_16_round_summary.csv"
V16_PROMO = RES / "research_v26_16_promotion_history.csv"
V16_EPISODES = DATA / "research_v26_16_episodes.csv"
V16_MEMORY = DATA / "research_v26_16_new_validated_teacher_memory.csv"
V16_TRAIN = DATA / "research_v26_16_training_history.csv"
V16_KB = DATA / "research_v26_16_validated_recovery_kb.csv"
V16_AUDIT = RES / "research_v26_16_invariant_training_audit.csv"
V16_CURVE = RES / "research_v26_16_learning_curve.png"
V16_MODEL = MOD / "open_world_v26_16_invariant_coverage_adaptive_xgb.joblib"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--seeds",
        type=str,
        default="52027,53027,54027",
        help="Comma-separated independent seeds.",
    )
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--episodes-per-round", type=int, default=12)
    ap.add_argument("--model", type=str, default="qwen3:8b")

    # Pass-through V26.16 thresholds/settings.
    ap.add_argument("--min-replay-agreement", type=float, default=0.995)
    ap.add_argument("--min-teaching-fit", type=float, default=0.95)
    ap.add_argument("--min-jam-joint-retention", type=float, default=0.95)
    ap.add_argument("--min-target-joint-retention", type=float, default=0.95)
    ap.add_argument("--jam-retention-episodes", type=int, default=20)
    ap.add_argument("--target-retention-episodes", type=int, default=20)

    return ap.parse_args()


def parse_seeds(text):
    vals = []
    for x in text.split(","):
        x = x.strip()
        if not x:
            continue
        vals.append(int(x))
    if not vals:
        raise ValueError("No seeds supplied.")
    if len(set(vals)) != len(vals):
        raise ValueError("Seeds must be unique.")
    return vals


def ensure_dirs():
    for d in [SEED_RES_DIR, SEED_DATA_DIR, SEED_MODEL_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def run_seed(seed, args):
    cmd = [
        sys.executable,
        str(V2616),
        "--rounds", str(args.rounds),
        "--episodes-per-round", str(args.episodes_per_round),
        "--seed", str(seed),
        "--model", str(args.model),
        "--min-replay-agreement", str(args.min_replay_agreement),
        "--min-teaching-fit", str(args.min_teaching_fit),
        "--min-jam-joint-retention", str(args.min_jam_joint_retention),
        "--min-target-joint-retention", str(args.min_target_joint_retention),
        "--jam-retention-episodes", str(args.jam_retention_episodes),
        "--target-retention-episodes", str(args.target_retention_episodes),
    ]

    print()
    print("=" * 150)
    print(f"V26.17 RUNNING SEED {seed}")
    print("=" * 150)
    print(" ".join(cmd))
    print()

    completed = subprocess.run(
        cmd,
        cwd=str(ROOT),
        check=False,
    )

    if completed.returncode != 0:
        raise RuntimeError(
            f"V26.16 failed for seed {seed} with exit code "
            f"{completed.returncode}."
        )


def archive_seed(seed):
    tag = f"seed_{seed}"

    rdir = SEED_RES_DIR / tag
    ddir = SEED_DATA_DIR / tag
    mdir = SEED_MODEL_DIR / tag

    for d in [rdir, ddir, mdir]:
        d.mkdir(parents=True, exist_ok=True)

    mappings = [
        (V16_ROUND, rdir / V16_ROUND.name),
        (V16_PROMO, rdir / V16_PROMO.name),
        (V16_AUDIT, rdir / V16_AUDIT.name),
        (V16_CURVE, rdir / V16_CURVE.name),
        (V16_EPISODES, ddir / V16_EPISODES.name),
        (V16_MEMORY, ddir / V16_MEMORY.name),
        (V16_TRAIN, ddir / V16_TRAIN.name),
        (V16_KB, ddir / V16_KB.name),
        (V16_MODEL, mdir / V16_MODEL.name),
    ]

    for src, dst in mappings:
        if src.exists():
            shutil.copy2(src, dst)

    if not (rdir / V16_ROUND.name).exists():
        raise RuntimeError(
            f"Missing round summary after seed {seed}: {V16_ROUND}"
        )

    return rdir, ddir, mdir


def safe_mean(series):
    x = pd.to_numeric(series, errors="coerce")
    return float(x.mean()) if x.notna().any() else np.nan


def summarize_seed(seed, rdir):
    round_df = pd.read_csv(rdir / V16_ROUND.name)

    promo_path = rdir / V16_PROMO.name
    promo_df = (
        pd.read_csv(promo_path)
        if promo_path.exists()
        else pd.DataFrame()
    )

    round_df["seed"] = seed

    promoted_rows = round_df.loc[
        pd.to_numeric(
            round_df["model_promoted_after_round"],
            errors="coerce",
        ).fillna(0).eq(1)
    ].copy()

    promotion_occurred = int(len(promoted_rows) > 0)

    if promotion_occurred:
        first_promotion_round = int(promoted_rows["round"].min())
        pr = promoted_rows.sort_values("round").iloc[0]
        validated_at_promotion = float(
            pr["validated_memory_total"]
        )

        post = round_df.loc[
            round_df["round"] > first_promotion_round
        ].copy()
    else:
        first_promotion_round = np.nan
        validated_at_promotion = np.nan
        post = round_df.iloc[0:0].copy()

    r1 = round_df.sort_values("round").iloc[0]
    rf = round_df.sort_values("round").iloc[-1]

    # Promotion metrics are taken from the actual promoted row only.
    def pval(col):
        if not promotion_occurred or col not in promoted_rows.columns:
            return np.nan
        return float(
            promoted_rows.sort_values("round").iloc[0][col]
        )

    teacher_timeout_count = 0
    teacher_parse_error_count = 0
    teacher_wrong_action_count = 0

    episodes_path = (
        SEED_DATA_DIR
        / f"seed_{seed}"
        / V16_EPISODES.name
    )
    if episodes_path.exists():
        ep = pd.read_csv(episodes_path)

        if "teacher_error_type" in ep.columns:
            et = ep["teacher_error_type"].fillna("").astype(str)
            teacher_timeout_count = int(et.eq("TIMEOUT").sum())
            teacher_parse_error_count = int(et.eq("PARSE_ERROR").sum())

        if {"teacher_called", "teacher_action", "failure_family"}.issubset(ep.columns):
            called = pd.to_numeric(
                ep["teacher_called"], errors="coerce"
            ).fillna(0).eq(1)
            expected = np.where(
                ep["failure_family"].astype(str).eq(
                    "TRANSIENT_IK_FAILURE"
                ),
                "RETRY_ARM_IK",
                "",
            )
            wrong = (
                called
                & pd.Series(expected, index=ep.index).ne("")
                & ep["teacher_action"].fillna("").astype(str).ne(expected)
            )
            teacher_wrong_action_count = int(wrong.sum())

        validated_total = int(
            pd.to_numeric(
                ep.get(
                    "teacher_success",
                    pd.Series(0, index=ep.index),
                ),
                errors="coerce",
            ).fillna(0).sum()
        )
    else:
        validated_total = int(
            pd.to_numeric(
                round_df["new_validated_teacher_examples"],
                errors="coerce",
            ).fillna(0).sum()
        )

    summary = {
        "seed": seed,
        "n_episodes": int(round_df["n"].sum()),
        "promotion_occurred": promotion_occurred,
        "first_promotion_round": first_promotion_round,
        "validated_memory_at_promotion": validated_at_promotion,

        "round1_local_solve_rate": float(r1["local_solve_rate"]),
        "round1_teacher_escalation_rate": float(
            r1["teacher_escalation_rate"]
        ),
        "final_local_solve_rate": float(rf["local_solve_rate"]),
        "final_teacher_escalation_rate": float(
            rf["teacher_escalation_rate"]
        ),
        "final_overall_success_rate": float(
            rf["overall_success_rate"]
        ),

        "post_promotion_local_solve_rate": (
            safe_mean(post["local_solve_rate"])
            if len(post)
            else np.nan
        ),
        "post_promotion_teacher_escalation_rate": (
            safe_mean(post["teacher_escalation_rate"])
            if len(post)
            else np.nan
        ),

        "promotion_replay_agreement": pval(
            "promotion_replay_agreement"
        ),
        "promotion_teaching_fit": pval(
            "promotion_teaching_fit"
        ),
        "promotion_jam_joint_retention": pval(
            "promotion_jam_execution_joint_retention_rate"
        ),
        "promotion_target_joint_retention": pval(
            "promotion_target_execution_joint_retention_rate"
        ),
        "promotion_prior_validated_retention": pval(
            "promotion_prior_validated_retention"
        ),
        "promotion_prior_jam_memory_retention": pval(
            "promotion_prior_jam_memory_retention"
        ),
        "promotion_prior_target_memory_retention": pval(
            "promotion_prior_target_memory_retention"
        ),

        "teacher_timeout_count": teacher_timeout_count,
        "teacher_parse_error_count": teacher_parse_error_count,
        "teacher_wrong_action_count": teacher_wrong_action_count,
        "validated_teacher_examples_total": validated_total,
    }

    if len(promo_df):
        promo_df["seed"] = seed

    return summary, round_df, promo_df


def aggregate_seed_summaries(seed_df):
    promoted = seed_df.loc[
        seed_df["promotion_occurred"].eq(1)
    ].copy()

    return pd.DataFrame([{
        "n_seeds": len(seed_df),
        "n_total_episodes": int(seed_df["n_episodes"].sum()),
        "promotion_rate": float(
            seed_df["promotion_occurred"].mean()
        ),
        "mean_first_promotion_round": safe_mean(
            promoted["first_promotion_round"]
        ) if len(promoted) else np.nan,
        "mean_validated_memory_at_promotion": safe_mean(
            promoted["validated_memory_at_promotion"]
        ) if len(promoted) else np.nan,

        "mean_round1_local_solve_rate": safe_mean(
            seed_df["round1_local_solve_rate"]
        ),
        "mean_final_local_solve_rate": safe_mean(
            seed_df["final_local_solve_rate"]
        ),
        "mean_round1_teacher_escalation_rate": safe_mean(
            seed_df["round1_teacher_escalation_rate"]
        ),
        "mean_final_teacher_escalation_rate": safe_mean(
            seed_df["final_teacher_escalation_rate"]
        ),
        "mean_final_overall_success_rate": safe_mean(
            seed_df["final_overall_success_rate"]
        ),

        "mean_post_promotion_local_solve_rate": safe_mean(
            promoted["post_promotion_local_solve_rate"]
        ) if len(promoted) else np.nan,
        "mean_post_promotion_teacher_escalation_rate": safe_mean(
            promoted["post_promotion_teacher_escalation_rate"]
        ) if len(promoted) else np.nan,

        "mean_promotion_replay_agreement": safe_mean(
            promoted["promotion_replay_agreement"]
        ) if len(promoted) else np.nan,
        "mean_promotion_teaching_fit": safe_mean(
            promoted["promotion_teaching_fit"]
        ) if len(promoted) else np.nan,
        "mean_promotion_jam_joint_retention": safe_mean(
            promoted["promotion_jam_joint_retention"]
        ) if len(promoted) else np.nan,
        "mean_promotion_target_joint_retention": safe_mean(
            promoted["promotion_target_joint_retention"]
        ) if len(promoted) else np.nan,
        "mean_promotion_prior_validated_retention": safe_mean(
            promoted["promotion_prior_validated_retention"]
        ) if len(promoted) else np.nan,
        "mean_promotion_prior_jam_memory_retention": safe_mean(
            promoted["promotion_prior_jam_memory_retention"]
        ) if len(promoted) else np.nan,
        "mean_promotion_prior_target_memory_retention": safe_mean(
            promoted["promotion_prior_target_memory_retention"]
        ) if len(promoted) else np.nan,

        "teacher_timeout_count": int(
            seed_df["teacher_timeout_count"].sum()
        ),
        "teacher_parse_error_count": int(
            seed_df["teacher_parse_error_count"].sum()
        ),
        "teacher_wrong_action_count": int(
            seed_df["teacher_wrong_action_count"].sum()
        ),
        "validated_teacher_examples_total": int(
            seed_df["validated_teacher_examples_total"].sum()
        ),
    }])


def main():
    args = parse_args()
    seeds = parse_seeds(args.seeds)

    if not V2616.exists():
        raise FileNotFoundError(
            f"V26.16 script not found:\n  {V2616}"
        )

    ensure_dirs()

    seed_summaries = []
    all_rounds = []
    all_promotions = []

    for seed in seeds:
        run_seed(seed, args)
        rdir, _, _ = archive_seed(seed)

        summary, rounds, promotions = summarize_seed(
            seed,
            rdir,
        )

        seed_summaries.append(summary)
        all_rounds.append(rounds)

        if len(promotions):
            all_promotions.append(promotions)

    seed_df = pd.DataFrame(seed_summaries)
    round_df = pd.concat(
        all_rounds,
        ignore_index=True,
        sort=False,
    )

    promo_df = (
        pd.concat(
            all_promotions,
            ignore_index=True,
            sort=False,
        )
        if all_promotions
        else pd.DataFrame()
    )

    agg_df = aggregate_seed_summaries(seed_df)

    seed_df.to_csv(SEED_SUMMARY_OUT, index=False)
    round_df.to_csv(ROUND_SUMMARY_OUT, index=False)
    agg_df.to_csv(AGG_SUMMARY_OUT, index=False)

    if len(promo_df):
        promo_df.to_csv(PROMOTION_SUMMARY_OUT, index=False)

    print()
    print("=" * 150)
    print("V26.17 MULTI-SEED V26.16 REPLICATION: SEED SUMMARY")
    print("=" * 150)
    print(seed_df.to_string(index=False))

    print()
    print("=" * 150)
    print("V26.17 AGGREGATE SUMMARY")
    print("=" * 150)
    print(agg_df.to_string(index=False))

    print()
    print("Saved:")
    print(f"  {SEED_SUMMARY_OUT}")
    print(f"  {ROUND_SUMMARY_OUT}")
    print(f"  {AGG_SUMMARY_OUT}")
    if len(promo_df):
        print(f"  {PROMOTION_SUMMARY_OUT}")
    print(f"  {SEED_RES_DIR}")
    print(f"  {SEED_DATA_DIR}")
    print(f"  {SEED_MODEL_DIR}")


if __name__ == "__main__":
    main()
