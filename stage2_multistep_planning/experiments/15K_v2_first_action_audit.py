
from __future__ import annotations
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

J_PATH = RESULTS / "experiment15J_depth3_ranking_detail.csv"
K_PATH = RESULTS / "experiment15K_v2_live_episodes.csv"

OUT_DETAIL = RESULTS / "experiment15K_v2_first_action_audit_detail.csv"
OUT_SUMMARY = RESULTS / "experiment15K_v2_first_action_audit_summary.csv"


def main():
    if not J_PATH.exists():
        raise FileNotFoundError(f"Missing required 15J ranking file: {J_PATH}")
    if not K_PATH.exists():
        raise FileNotFoundError(f"Missing required 15K-v2 live file: {K_PATH}")

    j = pd.read_csv(J_PATH)
    k = pd.read_csv(K_PATH)

    required_j = {"seed", "chosen_a1"}
    required_k = {"seed", "selected_action1", "step1_clear", "live_triple_success"}

    missing_j = required_j - set(j.columns)
    missing_k = required_k - set(k.columns)

    if missing_j:
        raise RuntimeError(f"15J file missing columns: {sorted(missing_j)}")
    if missing_k:
        raise RuntimeError(f"15K-v2 file missing columns: {sorted(missing_k)}")

    # Keep one row per held-out seed.
    j2 = (
        j[["seed", "chosen_a1"]]
        .drop_duplicates(subset=["seed"])
        .rename(columns={"chosen_a1": "15J_chosen_a1"})
    )

    keep_k = ["seed", "selected_action1", "step1_clear", "live_triple_success"]
    for c in ("failure1", "failure2", "failure3"):
        if c in k.columns:
            keep_k.append(c)

    k2 = (
        k[keep_k]
        .drop_duplicates(subset=["seed"])
        .rename(columns={"selected_action1": "15K_v2_selected_action1"})
    )

    m = j2.merge(k2, on="seed", how="outer", indicator=True)

    m["both_present"] = (m["_merge"] == "both").astype(int)
    m["first_action_match"] = (
        (m["15J_chosen_a1"] == m["15K_v2_selected_action1"])
        & (m["_merge"] == "both")
    ).astype(int)

    both = m[m["_merge"] == "both"].copy()
    mismatch = both[both["first_action_match"] == 0].copy()

    n_j = len(j2)
    n_k = len(k2)
    n_both = len(both)
    n_match = int(both["first_action_match"].sum())
    agreement = float(n_match / n_both) if n_both else float("nan")

    step1_rate = float(both["step1_clear"].mean()) if n_both else float("nan")
    full_rate = float(both["live_triple_success"].mean()) if n_both else float("nan")

    summary = pd.DataFrame(
        [{
            "n_15J_seeds": n_j,
            "n_15K_v2_seeds": n_k,
            "n_matched_seeds": n_both,
            "n_first_action_matches": n_match,
            "n_first_action_mismatches": len(mismatch),
            "first_action_agreement_rate": agreement,
            "15K_v2_step1_clear_rate_on_matched_seeds": step1_rate,
            "15K_v2_full_recovery_rate_on_matched_seeds": full_rate,
            "sanity_gate_pass": int(n_both > 0 and n_match == n_both),
        }]
    )

    m.to_csv(OUT_DETAIL, index=False)
    summary.to_csv(OUT_SUMMARY, index=False)

    print("=" * 120)
    print("15K-v2 FIRST-ACTION SANITY AUDIT")
    print("=" * 120)
    print(summary.to_string(index=False))

    if len(mismatch):
        print("\nMISMATCHES")
        cols = ["seed", "15J_chosen_a1", "15K_v2_selected_action1"]
        extra = [c for c in ("failure1", "failure2", "failure3") if c in mismatch.columns]
        print(mismatch[cols + extra].to_string(index=False))
    else:
        print("\nNo first-action mismatches found among matched held-out seeds.")

    missing = m[m["_merge"] != "both"]
    if len(missing):
        print("\nWARNING: Some seeds were not present in both files:")
        print(missing[["seed", "_merge"]].to_string(index=False))

    print("\nSaved:")
    print(f"  {OUT_DETAIL}")
    print(f"  {OUT_SUMMARY}")

    if n_both and n_match == n_both:
        print("\nSANITY GATE: PASS")
        print("The frozen 15J H=3 scorer and 15K-v2 selected exactly the same first action on all matched held-out seeds.")
    else:
        print("\nSANITY GATE: FAIL")
        print("Do not use 15K-v2 as a clean closed-loop extension of 15J until the mismatches are explained.")


if __name__ == "__main__":
    main()
