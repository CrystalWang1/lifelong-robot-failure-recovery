r"""
experiments/research_v26_8_multiseed_continual_validation.py

V26.8 RESEARCH
--------------
Multi-seed replication of the successful V26.7 continual recovery-learning
flywheel.

Each seed starts fresh from the same initial student and prior validated memory.
The wrapper runs V26.7 independently for each seed, then archives the outputs
before starting the next seed so there is no cross-seed leakage.

Recommended pilot
-----------------
py experiments\research_v26_8_multiseed_continual_validation.py --seeds 44027,45027,46027 --rounds 4 --episodes-per-round 12 --model qwen3:8b

Larger run
----------
py experiments\research_v26_8_multiseed_continual_validation.py --seeds 44027,45027,46027,47027,48027 --rounds 4 --episodes-per-round 12 --model qwen3:8b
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

V267 = EXP / "research_v26_7_cumulative_validated_memory.py"

ARCHIVE_RES = RES / "v26_8_multiseed"
ARCHIVE_DATA = DATA / "v26_8_multiseed"
ARCHIVE_MOD = MOD / "v26_8_multiseed"

SEED_SUMMARY_OUT = RES / "research_v26_8_seed_summary.csv"
ROUND_SUMMARY_OUT = RES / "research_v26_8_round_summary.csv"
AGG_OUT = RES / "research_v26_8_aggregate_summary.csv"
CURVE_OUT = RES / "research_v26_8_learning_curve.png"

V267_FILES = {
    "episodes": DATA / "research_v26_7_episodes.csv",
    "new_memory": DATA / "research_v26_7_new_validated_teacher_memory.csv",
    "training_history": DATA / "research_v26_7_training_history.csv",
    "kb": DATA / "research_v26_7_validated_recovery_kb.csv",
    "round_summary": RES / "research_v26_7_round_summary.csv",
    "promotion_history": RES / "research_v26_7_promotion_history.csv",
    "curve": RES / "research_v26_7_learning_curve.png",
    "model": MOD / "open_world_v26_7_cumulative_adaptive_xgb.joblib",
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="44027,45027,46027")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--episodes-per-round", type=int, default=12)
    ap.add_argument("--model", type=str, default="qwen3:8b")
    ap.add_argument("--target-fraction", type=float, default=1.0)
    ap.add_argument(
        "--prior-validated-memory",
        type=str,
        default=str(DATA / "research_v19_validated_llm_teaching.csv"),
    )
    ap.add_argument("--update-min-new-validated", type=int, default=4)
    ap.add_argument("--augment-per-case", type=int, default=15)
    ap.add_argument("--teacher-weight", type=float, default=8.0)
    ap.add_argument("--replay-weight", type=float, default=1.0)
    ap.add_argument("--min-replay-agreement", type=float, default=0.995)
    ap.add_argument("--min-teaching-fit", type=float, default=0.95)
    ap.add_argument("--min-jam-probe-retention", type=float, default=0.95)
    return ap.parse_args()


def parse_seeds(s):
    vals = [int(x.strip()) for x in str(s).split(",") if x.strip()]
    if not vals:
        raise ValueError("At least one seed is required.")
    return vals


def copy_if_exists(src: Path, dst: Path):
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def archive_seed(seed):
    rdir = ARCHIVE_RES / f"seed_{seed}"
    ddir = ARCHIVE_DATA / f"seed_{seed}"
    mdir = ARCHIVE_MOD / f"seed_{seed}"

    for d in (rdir, ddir, mdir):
        d.mkdir(parents=True, exist_ok=True)

    copy_if_exists(V267_FILES["episodes"], ddir / "episodes.csv")
    copy_if_exists(V267_FILES["new_memory"], ddir / "new_validated_teacher_memory.csv")
    copy_if_exists(V267_FILES["training_history"], ddir / "training_history.csv")
    copy_if_exists(V267_FILES["kb"], ddir / "validated_recovery_kb.csv")

    copy_if_exists(V267_FILES["round_summary"], rdir / "round_summary.csv")
    copy_if_exists(V267_FILES["promotion_history"], rdir / "promotion_history.csv")
    copy_if_exists(V267_FILES["curve"], rdir / "learning_curve.png")

    copy_if_exists(V267_FILES["model"], mdir / "adaptive_xgb.joblib")

    for p in MOD.glob("research_v26_7_student_round_*.joblib"):
        copy_if_exists(p, mdir / p.name)


def run_seed(seed, args):
    cmd = [
        sys.executable,
        str(V267),
        "--rounds", str(args.rounds),
        "--episodes-per-round", str(args.episodes_per_round),
        "--seed", str(seed),
        "--model", args.model,
        "--target-fraction", str(args.target_fraction),
        "--prior-validated-memory", args.prior_validated_memory,
        "--update-min-new-validated", str(args.update_min_new_validated),
        "--augment-per-case", str(args.augment_per_case),
        "--teacher-weight", str(args.teacher_weight),
        "--replay-weight", str(args.replay_weight),
        "--min-replay-agreement", str(args.min_replay_agreement),
        "--min-teaching-fit", str(args.min_teaching_fit),
        "--min-jam-probe-retention", str(args.min_jam_probe_retention),
    ]

    print()
    print("=" * 150)
    print(f"V26.8 SEED {seed}")
    print("=" * 150)
    print(" ".join(cmd))
    print()

    completed = subprocess.run(cmd, cwd=ROOT)
    if completed.returncode != 0:
        raise RuntimeError(
            f"V26.7 failed for seed {seed} with return code {completed.returncode}"
        )

    if not V267_FILES["round_summary"].exists():
        raise FileNotFoundError(
            f"Missing V26.7 round summary after seed {seed}: "
            f"{V267_FILES['round_summary']}"
        )

    archive_seed(seed)


def summarize_seed(seed):
    rdir = ARCHIVE_RES / f"seed_{seed}"
    ddir = ARCHIVE_DATA / f"seed_{seed}"

    rounds = pd.read_csv(rdir / "round_summary.csv")
    episodes = pd.read_csv(ddir / "episodes.csv")

    promoted = rounds[
        rounds["model_promoted_after_round"].fillna(0).eq(1)
    ]

    promotion_round = int(promoted.iloc[0]["round"]) if len(promoted) else np.nan

    def promoted_metric(name):
        return float(promoted.iloc[0][name]) if len(promoted) else np.nan

    first = rounds.iloc[0]
    last = rounds.iloc[-1]

    return {
        "seed": seed,
        "n_episodes": len(episodes),
        "promotion_occurred": int(len(promoted) > 0),
        "first_promotion_round": promotion_round,
        "validated_memory_at_promotion": (
            float(promoted.iloc[0]["validated_memory_total"])
            if len(promoted) else np.nan
        ),
        "round1_local_solve_rate": float(first["local_solve_rate"]),
        "round1_teacher_escalation_rate": float(first["teacher_escalation_rate"]),
        "final_local_solve_rate": float(last["local_solve_rate"]),
        "final_teacher_escalation_rate": float(last["teacher_escalation_rate"]),
        "final_overall_success_rate": float(last["overall_success_rate"]),
        "promotion_replay_agreement": promoted_metric("promotion_replay_agreement"),
        "promotion_teaching_fit": promoted_metric("promotion_teaching_fit"),
        "promotion_jam_probe_retention": promoted_metric("promotion_jam_probe_retention"),
        "promotion_prior_validated_retention": promoted_metric(
            "promotion_prior_validated_retention"
        ),
        "overall_local_solve_rate": float(episodes["local_success"].mean()),
        "overall_teacher_escalation_rate": float(episodes["teacher_called"].mean()),
        "overall_verified_success_rate": float(episodes["final_success"].mean()),
        "validated_teacher_examples_total": int(episodes["teacher_success"].sum()),
    }


def collect_rounds(seed):
    df = pd.read_csv(
        ARCHIVE_RES / f"seed_{seed}" / "round_summary.csv"
    )
    df.insert(0, "seed", seed)
    return df


def save_curve(rounds_all):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    agg = (
        rounds_all.groupby("round")
        .agg(
            local_mean=("local_solve_rate", "mean"),
            teacher_mean=("teacher_escalation_rate", "mean"),
            overall_mean=("overall_success_rate", "mean"),
        )
        .reset_index()
    )

    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_subplot(111)

    ax.plot(agg["round"], agg["local_mean"], marker="o", label="Local solve rate")
    ax.plot(
        agg["round"],
        agg["teacher_mean"],
        marker="o",
        label="Teacher escalation rate",
    )
    ax.plot(
        agg["round"],
        agg["overall_mean"],
        marker="o",
        label="Overall verified success",
    )

    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Continual-learning round")
    ax.set_ylabel("Mean rate across seeds")
    ax.set_title("V26.8 Multi-seed Continual Recovery Learning")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CURVE_OUT, dpi=180)
    plt.close(fig)


def main():
    args = parse_args()
    seeds = parse_seeds(args.seeds)

    if not V267.exists():
        raise FileNotFoundError(
            "V26.8 requires:\n"
            f"  {V267}"
        )

    for d in (ARCHIVE_RES, ARCHIVE_DATA, ARCHIVE_MOD):
        d.mkdir(parents=True, exist_ok=True)

    seed_rows = []
    round_frames = []

    for seed in seeds:
        run_seed(seed, args)
        seed_rows.append(summarize_seed(seed))
        round_frames.append(collect_rounds(seed))

    seed_df = pd.DataFrame(seed_rows)
    rounds_all = pd.concat(round_frames, ignore_index=True, sort=False)

    seed_df.to_csv(SEED_SUMMARY_OUT, index=False)
    rounds_all.to_csv(ROUND_SUMMARY_OUT, index=False)

    agg = pd.DataFrame([{
        "n_seeds": len(seed_df),
        "n_total_episodes": int(seed_df["n_episodes"].sum()),
        "promotion_rate": float(seed_df["promotion_occurred"].mean()),
        "mean_first_promotion_round": float(seed_df["first_promotion_round"].mean()),
        "mean_validated_memory_at_promotion": float(
            seed_df["validated_memory_at_promotion"].mean()
        ),
        "mean_round1_local_solve_rate": float(
            seed_df["round1_local_solve_rate"].mean()
        ),
        "mean_final_local_solve_rate": float(
            seed_df["final_local_solve_rate"].mean()
        ),
        "mean_round1_teacher_escalation_rate": float(
            seed_df["round1_teacher_escalation_rate"].mean()
        ),
        "mean_final_teacher_escalation_rate": float(
            seed_df["final_teacher_escalation_rate"].mean()
        ),
        "mean_final_overall_success_rate": float(
            seed_df["final_overall_success_rate"].mean()
        ),
        "mean_promotion_replay_agreement": float(
            seed_df["promotion_replay_agreement"].mean()
        ),
        "mean_promotion_teaching_fit": float(
            seed_df["promotion_teaching_fit"].mean()
        ),
        "mean_promotion_jam_probe_retention": float(
            seed_df["promotion_jam_probe_retention"].mean()
        ),
        "mean_promotion_prior_validated_retention": float(
            seed_df["promotion_prior_validated_retention"].mean()
        ),
        "mean_overall_teacher_escalation_rate": float(
            seed_df["overall_teacher_escalation_rate"].mean()
        ),
        "mean_overall_verified_success_rate": float(
            seed_df["overall_verified_success_rate"].mean()
        ),
        "validated_teacher_examples_total": int(
            seed_df["validated_teacher_examples_total"].sum()
        ),
    }])

    agg.to_csv(AGG_OUT, index=False)
    save_curve(rounds_all)

    print()
    print("=" * 150)
    print("V26.8 MULTI-SEED CONTINUAL VALIDATION: SEED SUMMARY")
    print("=" * 150)
    print(seed_df.to_string(index=False))

    print()
    print("=" * 150)
    print("V26.8 AGGREGATE SUMMARY")
    print("=" * 150)
    print(agg.to_string(index=False))

    print()
    print("Saved:")
    print(f"  {SEED_SUMMARY_OUT}")
    print(f"  {ROUND_SUMMARY_OUT}")
    print(f"  {AGG_OUT}")
    print(f"  {CURVE_OUT}")
    print(f"  {ARCHIVE_RES}")
    print(f"  {ARCHIVE_DATA}")
    print(f"  {ARCHIVE_MOD}")


if __name__ == "__main__":
    main()
