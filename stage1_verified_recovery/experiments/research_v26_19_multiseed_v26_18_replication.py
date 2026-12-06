"""
V26.19 MULTI-SEED REPLICATION OF V26.18 FOURTH-SKILL LEARNING

Runs the frozen V26.18 experiment independently across multiple seeds and
archives each seed's artifacts before the next run overwrites the default files.

Default seeds:
    56027, 57027, 58027

Primary replication questions:
1) Does POST_GRASP_OBJECT_LOSS initially require the LLM teacher?
2) Is REACQUIRE_OBJECT execution-validated and distilled locally?
3) Does teacher escalation fall to zero after promotion?
4) Are all three old recovery skills retained at exact-memory and held-out
   execution levels?
5) Is the result reproducible across independent random seeds?

V26.18 script expected in:
    experiments/research_v26_18_fourth_skill_post_grasp_object_loss_FIXED.py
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

V2618 = EXP / "research_v26_18_fourth_skill_post_grasp_object_loss_FIXED.py"

SEED_RES_DIR = RES / "v26_19_multiseed"
SEED_DATA_DIR = DATA / "v26_19_multiseed"
SEED_MODEL_DIR = MOD / "v26_19_multiseed"

SEED_SUMMARY_OUT = RES / "research_v26_19_seed_summary.csv"
ROUND_SUMMARY_OUT = RES / "research_v26_19_round_summary.csv"
AGG_SUMMARY_OUT = RES / "research_v26_19_aggregate_summary.csv"
PROMOTION_SUMMARY_OUT = RES / "research_v26_19_promotion_summary.csv"

V18_ROUND = RES / "research_v26_18_round_summary.csv"
V18_PROMO = RES / "research_v26_18_promotion_history.csv"
V18_EPISODES = DATA / "research_v26_18_episodes.csv"
V18_MEMORY = DATA / "research_v26_18_new_validated_teacher_memory.csv"
V18_TRAIN = DATA / "research_v26_18_training_history.csv"
V18_KB = DATA / "research_v26_18_validated_recovery_kb.csv"
V18_AUDIT = RES / "research_v26_18_invariant_training_audit.csv"
V18_CURVE = RES / "research_v26_18_learning_curve.png"
V18_MODEL = MOD / "open_world_v26_18_four_skill_adaptive_xgb.joblib"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--seeds",
        type=str,
        default="56027,57027,58027",
        help="Comma-separated independent seeds.",
    )
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--episodes-per-round", type=int, default=12)
    ap.add_argument("--model", type=str, default="qwen3:8b")

    ap.add_argument("--min-replay-agreement", type=float, default=0.995)
    ap.add_argument("--min-teaching-fit", type=float, default=0.95)
    ap.add_argument("--min-jam-joint-retention", type=float, default=0.95)
    ap.add_argument("--min-target-joint-retention", type=float, default=0.95)
    ap.add_argument("--min-ik-joint-retention", type=float, default=0.95)

    ap.add_argument("--jam-retention-episodes", type=int, default=20)
    ap.add_argument("--target-retention-episodes", type=int, default=20)
    ap.add_argument("--ik-retention-episodes", type=int, default=20)

    return ap.parse_args()


def parse_seeds(text):
    vals = []
    for x in text.split(","):
        x = x.strip()
        if x:
            vals.append(int(x))
    if not vals:
        raise ValueError("No seeds supplied.")
    if len(vals) != len(set(vals)):
        raise ValueError("Seeds must be unique.")
    return vals


def ensure_dirs():
    for d in [SEED_RES_DIR, SEED_DATA_DIR, SEED_MODEL_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def run_seed(seed, args):
    cmd = [
        sys.executable,
        str(V2618),
        "--rounds", str(args.rounds),
        "--episodes-per-round", str(args.episodes_per_round),
        "--seed", str(seed),
        "--model", str(args.model),
        "--min-replay-agreement", str(args.min_replay_agreement),
        "--min-teaching-fit", str(args.min_teaching_fit),
        "--min-jam-joint-retention", str(args.min_jam_joint_retention),
        "--min-target-joint-retention", str(args.min_target_joint_retention),
        "--min-ik-joint-retention", str(args.min_ik_joint_retention),
        "--jam-retention-episodes", str(args.jam_retention_episodes),
        "--target-retention-episodes", str(args.target_retention_episodes),
        "--ik-retention-episodes", str(args.ik_retention_episodes),
    ]

    print()
    print("=" * 160)
    print(f"V26.19 RUNNING V26.18 SEED {seed}")
    print("=" * 160)
    print(" ".join(cmd))
    print()

    completed = subprocess.run(
        cmd,
        cwd=str(ROOT),
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"V26.18 failed for seed {seed} with exit code "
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
        (V18_ROUND, rdir / V18_ROUND.name),
        (V18_PROMO, rdir / V18_PROMO.name),
        (V18_AUDIT, rdir / V18_AUDIT.name),
        (V18_CURVE, rdir / V18_CURVE.name),

        (V18_EPISODES, ddir / V18_EPISODES.name),
        (V18_MEMORY, ddir / V18_MEMORY.name),
        (V18_TRAIN, ddir / V18_TRAIN.name),
        (V18_KB, ddir / V18_KB.name),

        (V18_MODEL, mdir / V18_MODEL.name),
    ]

    for src, dst in mappings:
        if src.exists():
            shutil.copy2(src, dst)

    archived_round = rdir / V18_ROUND.name
    if not archived_round.exists():
        raise RuntimeError(
            f"Missing V26.18 round summary after seed {seed}: {V18_ROUND}"
        )

    return rdir, ddir, mdir


def safe_mean(series):
    x = pd.to_numeric(series, errors="coerce")
    return float(x.mean()) if x.notna().any() else np.nan


def promoted_value(promoted_rows, col):
    if promoted_rows.empty or col not in promoted_rows.columns:
        return np.nan
    return float(
        promoted_rows.sort_values("round").iloc[0][col]
    )


def summarize_seed(seed, rdir, ddir):
    round_df = pd.read_csv(rdir / V18_ROUND.name)
    round_df["seed"] = seed

    promo_path = rdir / V18_PROMO.name
    promo_df = (
        pd.read_csv(promo_path)
        if promo_path.exists()
        else pd.DataFrame()
    )
    if not promo_df.empty:
        promo_df["seed"] = seed

    promoted_rows = round_df.loc[
        pd.to_numeric(
            round_df["model_promoted_after_round"],
            errors="coerce",
        ).fillna(0).eq(1)
    ].copy()

    promotion_occurred = int(not promoted_rows.empty)

    if promotion_occurred:
        first_promotion_round = int(
            promoted_rows["round"].min()
        )
        first_promoted = (
            promoted_rows
            .sort_values("round")
            .iloc[0]
        )
        validated_at_promotion = float(
            first_promoted["validated_memory_total"]
        )
        post = round_df.loc[
            round_df["round"] > first_promotion_round
        ].copy()
    else:
        first_promotion_round = np.nan
        validated_at_promotion = np.nan
        post = round_df.iloc[0:0].copy()

    ordered = round_df.sort_values("round")
    r1 = ordered.iloc[0]
    rf = ordered.iloc[-1]

    episodes_path = ddir / V18_EPISODES.name
    teacher_timeout_count = 0
    teacher_parse_error_count = 0
    teacher_wrong_action_count = 0
    reacquire_teacher_calls = 0
    reacquire_teacher_correct = 0

    if episodes_path.exists():
        ep = pd.read_csv(episodes_path)

        called = pd.to_numeric(
            ep.get("teacher_called", pd.Series(0, index=ep.index)),
            errors="coerce",
        ).fillna(0).eq(1)

        if "teacher_error_type" in ep.columns:
            et = ep["teacher_error_type"].fillna("").astype(str)
            teacher_timeout_count = int(et.eq("TIMEOUT").sum())
            teacher_parse_error_count = int(et.eq("PARSE_ERROR").sum())

        newskill = ep.get(
            "failure_family",
            pd.Series("", index=ep.index),
        ).astype(str).eq("POST_GRASP_OBJECT_LOSS")

        reacquire_teacher_calls = int((called & newskill).sum())

        teacher_action = ep.get(
            "teacher_action",
            pd.Series("", index=ep.index),
        ).fillna("").astype(str)

        reacquire_teacher_correct = int(
            (
                called
                & newskill
                & teacher_action.eq("REACQUIRE_OBJECT")
            ).sum()
        )

        teacher_wrong_action_count = int(
            (
                called
                & newskill
                & teacher_action.ne("REACQUIRE_OBJECT")
            ).sum()
        )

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

        "round1_reacquire_local_solve_rate": float(
            r1.get("reacquire_local_solve_rate", np.nan)
        ),
        "round1_reacquire_teacher_escalation_rate": float(
            r1.get("reacquire_teacher_escalation_rate", np.nan)
        ),
        "final_reacquire_local_solve_rate": float(
            rf.get("reacquire_local_solve_rate", np.nan)
        ),
        "final_reacquire_teacher_escalation_rate": float(
            rf.get("reacquire_teacher_escalation_rate", np.nan)
        ),

        "post_promotion_local_solve_rate": (
            safe_mean(post["local_solve_rate"])
            if len(post) else np.nan
        ),
        "post_promotion_teacher_escalation_rate": (
            safe_mean(post["teacher_escalation_rate"])
            if len(post) else np.nan
        ),
        "post_promotion_reacquire_local_solve_rate": (
            safe_mean(post["reacquire_local_solve_rate"])
            if len(post) and "reacquire_local_solve_rate" in post.columns
            else np.nan
        ),
        "post_promotion_reacquire_teacher_escalation_rate": (
            safe_mean(post["reacquire_teacher_escalation_rate"])
            if len(post) and "reacquire_teacher_escalation_rate" in post.columns
            else np.nan
        ),

        "promotion_replay_agreement": promoted_value(
            promoted_rows,
            "promotion_replay_agreement",
        ),
        "promotion_teaching_fit": promoted_value(
            promoted_rows,
            "promotion_teaching_fit",
        ),

        "promotion_jam_joint_retention": promoted_value(
            promoted_rows,
            "promotion_jam_execution_joint_retention_rate",
        ),
        "promotion_target_joint_retention": promoted_value(
            promoted_rows,
            "promotion_target_execution_joint_retention_rate",
        ),
        "promotion_ik_joint_retention": promoted_value(
            promoted_rows,
            "promotion_ik_execution_joint_retention_rate",
        ),

        "promotion_prior_validated_retention": promoted_value(
            promoted_rows,
            "promotion_prior_validated_retention",
        ),
        "promotion_prior_jam_memory_retention": promoted_value(
            promoted_rows,
            "promotion_prior_jam_memory_retention",
        ),
        "promotion_prior_target_memory_retention": promoted_value(
            promoted_rows,
            "promotion_prior_target_memory_retention",
        ),
        "promotion_prior_ik_memory_retention": promoted_value(
            promoted_rows,
            "promotion_prior_ik_memory_retention",
        ),

        "teacher_timeout_count": teacher_timeout_count,
        "teacher_parse_error_count": teacher_parse_error_count,
        "teacher_wrong_action_count": teacher_wrong_action_count,
        "reacquire_teacher_calls": reacquire_teacher_calls,
        "reacquire_teacher_correct": reacquire_teacher_correct,
        "validated_teacher_examples_total": validated_total,
    }

    return summary, round_df, promo_df


def aggregate(seed_df):
    promoted = seed_df.loc[
        seed_df["promotion_occurred"].eq(1)
    ].copy()

    row = {
        "n_seeds": len(seed_df),
        "n_total_episodes": int(seed_df["n_episodes"].sum()),
        "promotion_rate": float(
            seed_df["promotion_occurred"].mean()
        ),

        "mean_first_promotion_round": (
            safe_mean(promoted["first_promotion_round"])
            if len(promoted) else np.nan
        ),
        "mean_validated_memory_at_promotion": (
            safe_mean(promoted["validated_memory_at_promotion"])
            if len(promoted) else np.nan
        ),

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

        "mean_round1_reacquire_local_solve_rate": safe_mean(
            seed_df["round1_reacquire_local_solve_rate"]
        ),
        "mean_final_reacquire_local_solve_rate": safe_mean(
            seed_df["final_reacquire_local_solve_rate"]
        ),
        "mean_round1_reacquire_teacher_escalation_rate": safe_mean(
            seed_df["round1_reacquire_teacher_escalation_rate"]
        ),
        "mean_final_reacquire_teacher_escalation_rate": safe_mean(
            seed_df["final_reacquire_teacher_escalation_rate"]
        ),

        "mean_post_promotion_local_solve_rate": (
            safe_mean(promoted["post_promotion_local_solve_rate"])
            if len(promoted) else np.nan
        ),
        "mean_post_promotion_teacher_escalation_rate": (
            safe_mean(promoted["post_promotion_teacher_escalation_rate"])
            if len(promoted) else np.nan
        ),
        "mean_post_promotion_reacquire_local_solve_rate": (
            safe_mean(promoted["post_promotion_reacquire_local_solve_rate"])
            if len(promoted) else np.nan
        ),
        "mean_post_promotion_reacquire_teacher_escalation_rate": (
            safe_mean(
                promoted[
                    "post_promotion_reacquire_teacher_escalation_rate"
                ]
            )
            if len(promoted) else np.nan
        ),

        "mean_promotion_replay_agreement": (
            safe_mean(promoted["promotion_replay_agreement"])
            if len(promoted) else np.nan
        ),
        "mean_promotion_teaching_fit": (
            safe_mean(promoted["promotion_teaching_fit"])
            if len(promoted) else np.nan
        ),

        "mean_promotion_jam_joint_retention": (
            safe_mean(promoted["promotion_jam_joint_retention"])
            if len(promoted) else np.nan
        ),
        "mean_promotion_target_joint_retention": (
            safe_mean(promoted["promotion_target_joint_retention"])
            if len(promoted) else np.nan
        ),
        "mean_promotion_ik_joint_retention": (
            safe_mean(promoted["promotion_ik_joint_retention"])
            if len(promoted) else np.nan
        ),

        "mean_promotion_prior_validated_retention": (
            safe_mean(promoted["promotion_prior_validated_retention"])
            if len(promoted) else np.nan
        ),
        "mean_promotion_prior_jam_memory_retention": (
            safe_mean(promoted["promotion_prior_jam_memory_retention"])
            if len(promoted) else np.nan
        ),
        "mean_promotion_prior_target_memory_retention": (
            safe_mean(promoted["promotion_prior_target_memory_retention"])
            if len(promoted) else np.nan
        ),
        "mean_promotion_prior_ik_memory_retention": (
            safe_mean(promoted["promotion_prior_ik_memory_retention"])
            if len(promoted) else np.nan
        ),

        "teacher_timeout_count": int(
            seed_df["teacher_timeout_count"].sum()
        ),
        "teacher_parse_error_count": int(
            seed_df["teacher_parse_error_count"].sum()
        ),
        "teacher_wrong_action_count": int(
            seed_df["teacher_wrong_action_count"].sum()
        ),
        "reacquire_teacher_calls": int(
            seed_df["reacquire_teacher_calls"].sum()
        ),
        "reacquire_teacher_correct": int(
            seed_df["reacquire_teacher_correct"].sum()
        ),
        "validated_teacher_examples_total": int(
            seed_df["validated_teacher_examples_total"].sum()
        ),
    }

    return pd.DataFrame([row])


def main():
    args = parse_args()
    seeds = parse_seeds(args.seeds)

    if not V2618.exists():
        raise FileNotFoundError(
            f"V26.18 fixed script not found:\n  {V2618}"
        )

    ensure_dirs()

    seed_summaries = []
    all_rounds = []
    all_promotions = []

    for seed in seeds:
        run_seed(seed, args)
        rdir, ddir, _ = archive_seed(seed)

        summary, rounds, promotions = summarize_seed(
            seed,
            rdir,
            ddir,
        )

        seed_summaries.append(summary)
        all_rounds.append(rounds)

        if not promotions.empty:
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

    agg_df = aggregate(seed_df)

    seed_df.to_csv(SEED_SUMMARY_OUT, index=False)
    round_df.to_csv(ROUND_SUMMARY_OUT, index=False)
    agg_df.to_csv(AGG_SUMMARY_OUT, index=False)

    if not promo_df.empty:
        promo_df.to_csv(PROMOTION_SUMMARY_OUT, index=False)

    print()
    print("=" * 160)
    print("V26.19 MULTI-SEED V26.18 REPLICATION: SEED SUMMARY")
    print("=" * 160)
    print(seed_df.to_string(index=False))

    print()
    print("=" * 160)
    print("V26.19 AGGREGATE SUMMARY")
    print("=" * 160)
    print(agg_df.to_string(index=False))

    print()
    print("Saved:")
    print(f"  {SEED_SUMMARY_OUT}")
    print(f"  {ROUND_SUMMARY_OUT}")
    print(f"  {AGG_SUMMARY_OUT}")
    if not promo_df.empty:
        print(f"  {PROMOTION_SUMMARY_OUT}")
    print(f"  {SEED_RES_DIR}")
    print(f"  {SEED_DATA_DIR}")
    print(f"  {SEED_MODEL_DIR}")


if __name__ == "__main__":
    main()
