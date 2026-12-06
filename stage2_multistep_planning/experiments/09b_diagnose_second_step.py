"""
Experiment 09b — Diagnose second-step failures after history-aware ordering

Reads:
    results\experiment09_live_history_episodes.csv

Purpose:
    History-aware search cleared step 1 in 100% of held-out live episodes but
    achieved only 80% final compound success. This diagnostic identifies which
    second actions were selected after the first fault was correctly cleared.

Run:
    py experiments\09b_diagnose_second_step.py
"""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results" / "experiment09_live_history_episodes.csv"

if not CSV.exists():
    raise FileNotFoundError(CSV)

df = pd.read_csv(CSV)

h = df.loc[
    df["selector"].astype(str).eq("history_aware_search")
].copy()

if h.empty:
    raise RuntimeError("No history_aware_search rows found.")

h["ordered_pair"] = (
    h["failure1"].astype(str)
    + " -> "
    + h["failure2"].astype(str)
)

print("=" * 120)
print("EXPERIMENT 09b — HISTORY-AWARE SECOND-STEP DIAGNOSTIC")
print("=" * 120)
print(f"Rows: {len(h)}")
print()

summary = (
    h.groupby(
        [
            "ordered_pair",
            "expected_action2",
            "selected_action2",
        ],
        dropna=False,
    )
    .agg(
        n=("live_compound_success", "size"),
        step1_clear_rate=("step1_clear", "mean"),
        step2_clear_rate=("step2_clear", "mean"),
        final_success_rate=("live_compound_success", "mean"),
    )
    .reset_index()
)

print(summary.to_string(index=False))

print()
print("=" * 120)
print("ONLY FAILED FINAL EPISODES")
print("=" * 120)

failed = h.loc[
    h["live_compound_success"].eq(0)
].copy()

if failed.empty:
    print("No failures.")
else:
    cols = [
        "ordered_pair",
        "trial",
        "matched_seed",
        "expected_action1",
        "selected_action1",
        "expected_action2",
        "selected_action2",
        "step1_clear",
        "step2_clear",
    ]
    print(failed[cols].to_string(index=False))

print()
print("=" * 120)
print("SECOND-ACTION CONFUSION")
print("=" * 120)

conf = pd.crosstab(
    h["expected_action2"],
    h["selected_action2"],
    margins=True,
)

print(conf.to_string())

print()
if len(failed):
    print(
        "Interpretation: if all failures share the same expected second action "
        "but a different selected action, the remaining limitation is no longer "
        "failure-order inference. It is second-stage value generalization after "
        "a real recovery transition."
    )
