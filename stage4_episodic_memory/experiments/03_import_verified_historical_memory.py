from __future__ import annotations

import csv
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

STAGE3 = Path(r"C:\robot_research\robot_recovery_stage3_selective_replanning")
STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")

DECISION_PATH = STAGE3 / "data" / "experiment14G_true_ood_decision_points.csv"
PAIRED_PATH = STAGE3 / "data" / "experiment14G_true_ood_paired_with_gate.csv"
MEMORY_PATH = STAGE4 / "data" / "episodic_memory.csv"

AUDIT_OUT = STAGE4 / "results" / "experiment03_historical_import_audit.json"
IMPORT_OUT = STAGE4 / "results" / "experiment03_historical_import_summary.json"
BACKUP_OUT = STAGE4 / "archive" / "episodic_memory_before_experiment03.csv"

EXPECTED_MEMORY_FIELDS = [
    "episode_id","seed","run_index","timestamp","source_split","environment_regime",
    "failure_1","failure_2","failure_3","failure_sequence",
    "initial_action_1","initial_action_2","initial_action_3","initial_plan","initial_plan_confidence",
    "best3_p","last_action_changed_state","state_change_magnitude","ik_failed","estimated_shift_m_filled",
    "stage3_gate_probability_replan","stage3_gate_decision",
    "executed_meta_decision","final_success","recovery_steps_executed","replans_used",
    "keep_success_if_paired","replan_success_if_paired","oracle_meta_decision",
    "memory_eligible","notes",
]

# Explicit checked mapping between raw decision snapshot and paired table.
RAW_TO_PAIRED_FEATURES = {
    "local.best3.p": "dp_local_best3_p",
    "local.s2.state_change_magnitude": "dp_local_s2_state_change_magnitude",
    "local.s2.last_action_changed_state": "dp_local_s2_last_action_changed_state",
    "local.s2.ik_failed": "dp_local_s2_ik_failed",
    "local.s2.estimated_shift_m_filled": "dp_local_s2_estimated_shift_m_filled",
}

def s(v):
    if pd.isna(v):
        return ""
    return str(v).strip()

def b01(v):
    if pd.isna(v):
        return ""
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    try:
        x = float(v)
        if x in (0.0, 1.0):
            return int(x)
    except Exception:
        pass
    t = str(v).strip().lower()
    if t in ("true","yes","success","keep","replan"):
        return 1 if t in ("true","yes","success") else t.upper()
    if t in ("false","no","failure"):
        return 0
    return v

def oracle_choice(j, k):
    j = int(float(j)); k = int(float(k))
    if j == 1 and k == 0:
        return "KEEP"
    if j == 0 and k == 1:
        return "REPLAN"
    if j == 1 and k == 1:
        return "EQUIVALENT"
    return "BOTH_FAIL"

def count_steps(vals):
    return sum(1 for v in vals if s(v) != "" and s(v).lower() != "nan")

def strict_numeric_equal(a, b, atol=1e-10):
    aa = pd.to_numeric(a, errors="coerce")
    bb = pd.to_numeric(b, errors="coerce")
    both_nan = aa.isna() & bb.isna()
    ok = np.isclose(aa.fillna(0).to_numpy(float),
                    bb.fillna(0).to_numpy(float),
                    atol=atol, rtol=0)
    ok = ok | both_nan.to_numpy()
    return ok

def main():
    for sub in ["results", "archive", "data"]:
        (STAGE4 / sub).mkdir(parents=True, exist_ok=True)

    for p in [DECISION_PATH, PAIRED_PATH, MEMORY_PATH]:
        if not p.exists():
            raise FileNotFoundError(p)

    d = pd.read_csv(DECISION_PATH)
    p = pd.read_csv(PAIRED_PATH)
    mem = pd.read_csv(MEMORY_PATH, dtype=str, keep_default_na=False)

    if list(mem.columns) != EXPECTED_MEMORY_FIELDS:
        raise RuntimeError(
            "episodic_memory.csv schema differs from Experiment 01. "
            "Do not overwrite it."
        )

    if len(mem) != 0:
        raise RuntimeError(
            f"Expected empty Stage 4 memory before historical bootstrap, found {len(mem)} rows. "
            "Stop and inspect before continuing."
        )

    # Build a scientifically meaningful merge key.
    dkey = pd.DataFrame({
        "seed": pd.to_numeric(d["local.seed"], errors="raise").astype("int64"),
        "failure1": d["local.triple[0]"].map(s),
        "failure2": d["local.triple[1]"].map(s),
        "failure3": d["local.triple[2]"].map(s),
    })
    pkey = pd.DataFrame({
        "seed": pd.to_numeric(p["seed"], errors="raise").astype("int64"),
        "failure1": p["failure1"].map(s),
        "failure2": p["failure2"].map(s),
        "failure3": p["failure3"].map(s),
    })

    keycols = ["seed","failure1","failure2","failure3"]
    d2 = pd.concat([dkey, d.reset_index(drop=True).add_prefix("D::")], axis=1)
    p2 = pd.concat([pkey, p.reset_index(drop=True).add_prefix("P::")], axis=1)

    d_dups = int(d2.duplicated(keycols, keep=False).sum())
    p_dups = int(p2.duplicated(keycols, keep=False).sum())
    if d_dups or p_dups:
        raise RuntimeError(
            f"Merge key is not one-to-one. decision duplicate rows={d_dups}, paired duplicate rows={p_dups}"
        )

    m = d2.merge(p2, on=keycols, how="outer", indicator=True, validate="one_to_one")
    match_counts = m["_merge"].value_counts().to_dict()

    if len(m) != 300 or match_counts.get("both", 0) != 300:
        raise RuntimeError(f"Expected 300/300 exact key matches; got {match_counts}")

    # Verify that the five frozen gate features in paired output are exactly the
    # values captured in the raw post-Step-1 snapshot.
    feature_checks = {}
    all_feature_ok = True
    for raw_col, paired_col in RAW_TO_PAIRED_FEATURES.items():
        a = m[f"D::{raw_col}"]
        b = m[f"P::{paired_col}"]
        ok = strict_numeric_equal(a, b)
        mismatches = int((~ok).sum())
        max_abs = None
        if mismatches:
            aa = pd.to_numeric(a, errors="coerce")
            bb = pd.to_numeric(b, errors="coerce")
            diff = (aa - bb).abs()
            max_abs = None if diff.dropna().empty else float(diff.max())
            all_feature_ok = False
        feature_checks[f"{raw_col} -> {paired_col}"] = {
            "mismatches": mismatches,
            "max_abs_difference": max_abs,
        }

    # Check first-action identity: local.a1 should match both Stage 2 methods' step 1.
    a1 = m["D::local.a1"].map(s)
    j1 = m["P::15J_step1"].map(s)
    k1 = m["P::15K_v2_step1"].map(s)
    first_action_mismatch_j = int((a1 != j1).sum())
    first_action_mismatch_k = int((a1 != k1).sum())

    if (not all_feature_ok) or first_action_mismatch_j or first_action_mismatch_k:
        raise RuntimeError(
            "Raw decision snapshots do not exactly reproduce paired Stage 3 decision features / first action. "
            "Import aborted."
        )

    # Backup the empty store before first import.
    MEMORY_PATH.replace(BACKUP_OUT)
    # Recreate after backup using imported rows below.

    imported = []
    for _, r in p.iterrows():
        gate_choice = s(r["frozen_gate_choice"]).upper()
        if gate_choice not in ("KEEP", "REPLAN"):
            raise RuntimeError(f"Unexpected frozen_gate_choice={gate_choice}")

        keep_success = int(float(r["15J_success"]))
        replan_success = int(float(r["15K_v2_success"]))
        gate_success = int(float(r["frozen_gate_success"]))

        if gate_choice == "KEEP":
            selected_steps = [r["15J_step1"], r["15J_step2"], r["15J_step3"]]
            expected_gate_success = keep_success
        else:
            selected_steps = [r["15K_v2_step1"], r["15K_v2_step2"], r["15K_v2_step3"]]
            expected_gate_success = replan_success

        if gate_success != expected_gate_success:
            raise RuntimeError(
                f"Gate-success inconsistency for seed={r['seed']} trial={r['trial']}"
            )

        failure_seq = " -> ".join([s(r["failure1"]), s(r["failure2"]), s(r["failure3"])])
        initial_plan = " -> ".join([s(r["15J_step1"]), s(r["15J_step2"]), s(r["15J_step3"])])

        imported.append({
            "episode_id": f"HIST14G_seed{int(r['seed'])}_trial{int(r['trial'])}",
            "seed": int(r["seed"]),
            "run_index": int(r["trial"]),
            "timestamp": "",
            "source_split": "historical_stage3_14G_bootstrap",
            "environment_regime": "OOD_post_grasp_slip_0.09_0.13m",
            "failure_1": s(r["failure1"]),
            "failure_2": s(r["failure2"]),
            "failure_3": s(r["failure3"]),
            "failure_sequence": failure_seq,
            "initial_action_1": s(r["15J_step1"]),
            "initial_action_2": s(r["15J_step2"]),
            "initial_action_3": s(r["15J_step3"]),
            "initial_plan": initial_plan,
            "initial_plan_confidence": float(r["dp_local_best3_p"]),
            "best3_p": float(r["dp_local_best3_p"]),
            "last_action_changed_state": float(r["dp_local_s2_last_action_changed_state"]),
            "state_change_magnitude": float(r["dp_local_s2_state_change_magnitude"]),
            "ik_failed": float(r["dp_local_s2_ik_failed"]),
            "estimated_shift_m_filled": float(r["dp_local_s2_estimated_shift_m_filled"]),
            "stage3_gate_probability_replan": float(r["frozen_gate_replan_probability"]),
            "stage3_gate_decision": gate_choice,
            "executed_meta_decision": gate_choice,
            "final_success": gate_success,
            "recovery_steps_executed": count_steps(selected_steps),
            "replans_used": 1 if gate_choice == "REPLAN" else 0,
            "keep_success_if_paired": keep_success,
            "replan_success_if_paired": replan_success,
            "oracle_meta_decision": oracle_choice(keep_success, replan_success),
            "memory_eligible": 1,
            "notes": (
                "Historical verified Stage 3 Experiment 14G OOD episode. "
                "Eligible as Stage 4 prior memory only; never reuse these 300 episodes "
                "as a Stage 4 efficacy test set."
            ),
        })

    out_df = pd.DataFrame(imported, columns=EXPECTED_MEMORY_FIELDS)

    if out_df["episode_id"].duplicated().any():
        raise RuntimeError("Duplicate Stage 4 episode_id generated.")

    out_df.to_csv(MEMORY_PATH, index=False, encoding="utf-8-sig")

    audit = {
        "experiment": "03",
        "title": "Explicit historical mapping and verified Stage 3 episode import",
        "decision_rows": len(d),
        "paired_rows": len(p),
        "merge_key": keycols,
        "merge_counts": match_counts,
        "decision_key_duplicates": d_dups,
        "paired_key_duplicates": p_dups,
        "feature_checks": feature_checks,
        "first_action_mismatch_vs_15J": first_action_mismatch_j,
        "first_action_mismatch_vs_15K_v2": first_action_mismatch_k,
        "mapping_status": "PASS",
    }
    AUDIT_OUT.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    oracle_counts = out_df["oracle_meta_decision"].value_counts().to_dict()
    gate_counts = out_df["stage3_gate_decision"].value_counts().to_dict()
    failseq_counts = out_df["failure_sequence"].value_counts().to_dict()

    summary = {
        "experiment": "03",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "historical_source": "Stage 3 Experiment 14G true OOD",
        "imported_rows": len(out_df),
        "memory_path": str(MEMORY_PATH),
        "backup_before_import": str(BACKUP_OUT),
        "source_split": "historical_stage3_14G_bootstrap",
        "environment_regime": "OOD_post_grasp_slip_0.09_0.13m",
        "gate_choice_counts": gate_counts,
        "oracle_meta_decision_counts": oracle_counts,
        "failure_sequence_counts": failseq_counts,
        "gate_success_rate": float(out_df["final_success"].astype(float).mean()),
        "keep_success_rate": float(out_df["keep_success_if_paired"].astype(float).mean()),
        "replan_success_rate": float(out_df["replan_success_if_paired"].astype(float).mean()),
        "scientific_safeguards": [
            "These 300 historical episodes are Stage 4 prior memory, not a Stage 4 test set.",
            "No Stage 1-3 model was retrained.",
            "The Stage 3 gate remains frozen.",
            "Future Stage 4 efficacy must be measured on fresh seeds/episodes not present in this memory.",
            "Historical paired counterfactual outcomes are allowed in simulation memory analysis but must be distinguished from hardware memory, where counterfactuals are usually unavailable.",
        ],
        "status": "PASS",
        "next_experiment": (
            "Experiment 04: define retrieval features and compare exact-match / nearest-neighbor "
            "memory evidence on a separate development protocol, without touching the future Stage 4 test set."
        ),
    }
    IMPORT_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 100)
    print("STAGE 4 EXPERIMENT 03: VERIFIED HISTORICAL EPISODE IMPORT")
    print("=" * 100)
    print(f"Raw decision rows:        {len(d)}")
    print(f"Paired outcome rows:      {len(p)}")
    print(f"Exact key matches:        {match_counts.get('both', 0)}/300")
    print(f"Decision key duplicates:  {d_dups}")
    print(f"Paired key duplicates:    {p_dups}")
    print()
    print("Five-feature raw-snapshot consistency:")
    for k, v in feature_checks.items():
        print(f"  {k}: mismatches={v['mismatches']}")
    print(f"First-action mismatch vs 15J:     {first_action_mismatch_j}")
    print(f"First-action mismatch vs 15K-v2:  {first_action_mismatch_k}")
    print()
    print(f"Imported memory rows:     {len(out_df)}")
    print(f"Gate success rate:        {out_df['final_success'].astype(float).mean():.6f}")
    print(f"KEEP success rate:        {out_df['keep_success_if_paired'].astype(float).mean():.6f}")
    print(f"REPLAN success rate:      {out_df['replan_success_if_paired'].astype(float).mean():.6f}")
    print(f"Oracle labels:            {oracle_counts}")
    print()
    print(f"Memory written:           {MEMORY_PATH}")
    print(f"Pre-import backup:        {BACKUP_OUT}")
    print(f"Audit:                    {AUDIT_OUT}")
    print(f"Summary:                  {IMPORT_OUT}")
    print()
    print("STATUS: PASS")
    print()
    print("IMPORTANT: these 300 historical episodes are now prior memory only.")
    print("They must NOT be used as the Stage 4 efficacy test set.")
    print("Next: Experiment 04 - retrieval design on a separate development protocol.")

if __name__ == "__main__":
    main()
