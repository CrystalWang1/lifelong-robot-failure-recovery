from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")
MEMORY_PATH = STAGE4 / "data" / "episodic_memory.csv"
POLICY_PATH = STAGE4 / "models" / "experiment06_frozen_episodic_override_policy.json"
SUMMARY_PATH = STAGE4 / "results" / "experiment06_freeze_policy_summary.json"

MIN_TOTAL_N = 20
MIN_DISCORDANT_N = 5
MIN_ABS_PAIRED_DELTA = 0.20
MIN_DISCORDANT_PURITY = 0.90

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    if not MEMORY_PATH.exists():
        raise FileNotFoundError(MEMORY_PATH)

    mem = pd.read_csv(MEMORY_PATH)
    if len(mem) != 300:
        raise RuntimeError(f"Expected 300 historical bootstrap episodes, found {len(mem)}.")

    for c in ["keep_success_if_paired", "replan_success_if_paired", "final_success"]:
        mem[c] = pd.to_numeric(mem[c], errors="raise").astype(int)

    rows = []
    overrides = {}

    for triple, g in mem.groupby("failure_sequence", sort=True):
        n = len(g)
        keep_rate = float(g["keep_success_if_paired"].mean())
        replan_rate = float(g["replan_success_if_paired"].mean())
        paired_delta = replan_rate - keep_rate

        replan_wins = int(((g["replan_success_if_paired"] == 1) &
                           (g["keep_success_if_paired"] == 0)).sum())
        keep_wins = int(((g["keep_success_if_paired"] == 1) &
                         (g["replan_success_if_paired"] == 0)).sum())
        discordant = replan_wins + keep_wins

        if discordant > 0:
            purity = max(replan_wins, keep_wins) / discordant
            dominant = "REPLAN" if replan_wins > keep_wins else "KEEP"
        else:
            purity = 0.0
            dominant = "NONE"

        eligible = (
            n >= MIN_TOTAL_N
            and discordant >= MIN_DISCORDANT_N
            and abs(paired_delta) >= MIN_ABS_PAIRED_DELTA
            and purity >= MIN_DISCORDANT_PURITY
            and dominant in {"KEEP", "REPLAN"}
        )

        if eligible:
            overrides[triple] = {
                "recommendation": dominant,
                "n_total": n,
                "keep_success_rate": keep_rate,
                "replan_success_rate": replan_rate,
                "paired_delta_replan_minus_keep": paired_delta,
                "discordant_n": discordant,
                "replan_wins": replan_wins,
                "keep_wins": keep_wins,
                "discordant_purity": purity,
            }

        rows.append({
            "failure_sequence": triple,
            "n_total": n,
            "keep_success_rate": keep_rate,
            "replan_success_rate": replan_rate,
            "paired_delta_replan_minus_keep": paired_delta,
            "discordant_n": discordant,
            "replan_wins": replan_wins,
            "keep_wins": keep_wins,
            "discordant_purity": purity,
            "dominant_decision": dominant,
            "override_eligible": eligible,
        })

    table = pd.DataFrame(rows)

    # Development-only replay of the proposed frozen policy on the historical bank.
    # Final decision = memory recommendation if eligible exact triple exists,
    # otherwise frozen Stage 3 gate decision.
    dev_choices = []
    dev_success = []
    changed = 0

    for _, r in mem.iterrows():
        triple = r["failure_sequence"]
        gate = str(r["stage3_gate_decision"]).strip().upper()
        if gate not in {"KEEP", "REPLAN"}:
            raise RuntimeError(f"Unexpected Stage 3 gate decision: {gate}")

        choice = overrides.get(triple, {}).get("recommendation", gate)
        if choice != gate:
            changed += 1

        success = (
            int(r["keep_success_if_paired"])
            if choice == "KEEP"
            else int(r["replan_success_if_paired"])
        )
        dev_choices.append(choice)
        dev_success.append(success)

    dev_success_rate = sum(dev_success) / len(dev_success)
    gate_success_rate = float(mem["final_success"].mean())

    policy = {
        "experiment": "06",
        "policy_name": "Frozen conservative exact-episode-regime override",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "FROZEN_BEFORE_PROSPECTIVE_STAGE4_TEST",
        "memory_source": str(MEMORY_PATH),
        "memory_sha256": sha256_file(MEMORY_PATH),
        "base_policy": "Frozen Stage 3 KEEP-vs-REPLAN gate",
        "retrieval_key": "exact ordered failure_sequence",
        "fallback": "Frozen Stage 3 gate",
        "no_knn_fallback": True,
        "reason_no_knn": (
            "Experiment 05 leave-one-ordered-triple-out performance was only about 57%, "
            "so cross-triple kNN is not frozen for prospective use."
        ),
        "eligibility_thresholds": {
            "min_total_n": MIN_TOTAL_N,
            "min_discordant_n": MIN_DISCORDANT_N,
            "min_abs_paired_delta": MIN_ABS_PAIRED_DELTA,
            "min_discordant_purity": MIN_DISCORDANT_PURITY,
        },
        "decision_rule": (
            "At the post-Step-1 Stage 3 decision point, retrieve prior verified episodes "
            "with the exact same ordered failure sequence. If that sequence has a frozen "
            "eligible memory recommendation, use it. Otherwise defer unchanged to the "
            "frozen Stage 3 gate."
        ),
        "overrides": overrides,
        "n_override_sequences": len(overrides),
        "prospective_test_rule": (
            "Do not alter this file, thresholds, or override table after viewing any "
            "fresh Stage 4 prospective test outcomes."
        ),
    }

    POLICY_PATH.parent.mkdir(parents=True, exist_ok=True)
    POLICY_PATH.write_text(json.dumps(policy, indent=2), encoding="utf-8")

    summary = {
        "experiment": "06",
        "historical_triple_table": rows,
        "n_override_sequences": len(overrides),
        "historical_development_only": {
            "frozen_stage3_gate_success": gate_success_rate,
            "memory_override_policy_success": dev_success_rate,
            "episodes_where_memory_changes_gate": changed,
        },
        "policy_path": str(POLICY_PATH),
        "policy_sha256": sha256_file(POLICY_PATH),
        "scientific_interpretation": (
            "Stage 4 will test conservative regime-specific episodic memory, not generic "
            "cross-triple nearest-neighbor extrapolation."
        ),
        "status": "PASS_POLICY_FROZEN",
        "next_experiment": (
            "Prospective fresh-seed Stage 4 test comparing frozen Stage 3 gate versus "
            "the frozen exact-sequence memory override policy."
        ),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 100)
    print("STAGE 4 EXPERIMENT 06: FREEZE CONSERVATIVE EPISODIC MEMORY POLICY")
    print("=" * 100)
    print(f"Historical episodes:        {len(mem)}")
    print(f"Ordered failure sequences:  {table['failure_sequence'].nunique()}")
    print(f"Eligible override sequences:{len(overrides)}")
    print()

    print("Per-sequence evidence:")
    for _, r in table.iterrows():
        flag = "OVERRIDE" if r["override_eligible"] else "DEFER"
        print(
            f"  {flag:8s} n={int(r['n_total']):2d} "
            f"KEEP={r['keep_success_rate']:.3f} "
            f"REPLAN={r['replan_success_rate']:.3f} "
            f"delta={r['paired_delta_replan_minus_keep']:+.3f} "
            f"discordant={int(r['discordant_n']):2d} "
            f"purity={r['discordant_purity']:.3f} "
            f"{r['dominant_decision']:6s}  {r['failure_sequence']}"
        )

    print()
    print("Frozen override table:")
    if not overrides:
        print("  NONE")
    else:
        for triple, rec in overrides.items():
            print(
                f"  {rec['recommendation']:6s}  "
                f"delta={rec['paired_delta_replan_minus_keep']:+.3f} "
                f"discordant={rec['discordant_n']:2d} "
                f"purity={rec['discordant_purity']:.3f}  {triple}"
            )

    print()
    print("Development replay only:")
    print(f"  Frozen Stage 3 gate success:   {gate_success_rate:.6f}")
    print(f"  Memory override policy success:{dev_success_rate:.6f}")
    print(f"  Gate decisions changed:        {changed}")
    print()
    print("Policy:", POLICY_PATH)
    print("Summary:", SUMMARY_PATH)
    print()
    print("STATUS: PASS_POLICY_FROZEN")
    print()
    print("IMPORTANT: do not modify this policy after seeing prospective Stage 4 outcomes.")
    print("Next: fresh-seed prospective comparison against the frozen Stage 3 gate.")

if __name__ == "__main__":
    main()
