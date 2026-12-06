from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

STAGE3 = Path(r"C:\robot_research\robot_recovery_stage3_selective_replanning")
STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")

DECISION_PATH = STAGE3 / "data" / "experiment14G_true_ood_decision_points.csv"
PAIRED_PATH = STAGE3 / "data" / "experiment14G_true_ood_paired_with_gate.csv"
MEMORY_PATH = STAGE4 / "data" / "episodic_memory.csv"

AUDIT_OUT = STAGE4 / "results" / "experiment03B_historical_import_audit.json"
SUMMARY_OUT = STAGE4 / "results" / "experiment03B_historical_import_summary.json"
BACKUP_OUT = STAGE4 / "archive" / "episodic_memory_before_experiment03B.csv"

FIELDS = [
    "episode_id","seed","run_index","timestamp","source_split","environment_regime",
    "failure_1","failure_2","failure_3","failure_sequence",
    "initial_action_1","initial_action_2","initial_action_3","initial_plan","initial_plan_confidence",
    "best3_p","last_action_changed_state","state_change_magnitude","ik_failed","estimated_shift_m_filled",
    "stage3_gate_probability_replan","stage3_gate_decision",
    "executed_meta_decision","final_success","recovery_steps_executed","replans_used",
    "keep_success_if_paired","replan_success_if_paired","oracle_meta_decision",
    "memory_eligible","notes",
]

RAW_FEATURE_MAP = {
    "local.best3.p": "dp_local_best3_p",
    "local.s2.state_change_magnitude": "dp_local_s2_state_change_magnitude",
    "local.s2.last_action_changed_state": "dp_local_s2_last_action_changed_state",
    "local.s2.ik_failed": "dp_local_s2_ik_failed",
    "local.s2.estimated_shift_m_filled": "dp_local_s2_estimated_shift_m_filled",
}

def txt(v):
    return "" if pd.isna(v) else str(v).strip()

def numeric_match(a, b, atol=1e-12):
    aa = pd.to_numeric(a, errors="coerce")
    bb = pd.to_numeric(b, errors="coerce")
    both_nan = aa.isna() & bb.isna()
    return np.isclose(
        aa.fillna(0).to_numpy(float),
        bb.fillna(0).to_numpy(float),
        atol=atol,
        rtol=0,
    ) | both_nan.to_numpy()

def normalize_choice(v):
    t = txt(v).upper()

    # Stage 3 stored the meta-decision using KEEP_PLAN / REPLAN_PLAN.
    # Accept the canonical short labels too, plus numeric encodings if present.
    if t in {"KEEP", "KEEP_PLAN"}:
        return "KEEP"
    if t in {"REPLAN", "REPLAN_PLAN"}:
        return "REPLAN"
    if t in {"0", "0.0"}:
        return "KEEP"
    if t in {"1", "1.0"}:
        return "REPLAN"

    raise ValueError(f"Unexpected frozen_gate_choice: {v!r}")

def oracle_choice(keep_success, replan_success):
    k = int(float(keep_success))
    r = int(float(replan_success))
    if k == 1 and r == 0:
        return "KEEP"
    if k == 0 and r == 1:
        return "REPLAN"
    if k == 1 and r == 1:
        return "EQUIVALENT"
    return "BOTH_FAIL"

def main():
    for sub in ["data", "results", "archive"]:
        (STAGE4 / sub).mkdir(parents=True, exist_ok=True)

    d = pd.read_csv(DECISION_PATH)
    p = pd.read_csv(PAIRED_PATH)
    mem = pd.read_csv(MEMORY_PATH, dtype=str, keep_default_na=False)

    if list(mem.columns) != FIELDS:
        raise RuntimeError("Stage 4 memory schema differs from Experiment 01.")
    if len(mem) != 0:
        raise RuntimeError(
            f"Expected empty Stage 4 memory before bootstrap; found {len(mem)} rows. "
            "Import aborted."
        )

    # Explicit one-to-one key established by Experiment 03A.
    d_key = pd.DataFrame({
        "seed": pd.to_numeric(d["local.seed"], errors="raise").astype("int64"),
        "failure1": d["local.triple[0]"].map(txt),
        "failure2": d["local.triple[1]"].map(txt),
        "failure3": d["local.triple[2]"].map(txt),
    })
    p_key = pd.DataFrame({
        "seed": pd.to_numeric(p["seed"], errors="raise").astype("int64"),
        "failure1": p["failure1"].map(txt),
        "failure2": p["failure2"].map(txt),
        "failure3": p["failure3"].map(txt),
    })

    needed_d = [
        "local.best3.sequence[0]",
        "local.best3.sequence[1]",
        "local.best3.sequence[2]",
        "local.best3.p",
        "local.a1",
        "local.s2.state_change_magnitude",
        "local.s2.last_action_changed_state",
        "local.s2.ik_failed",
        "local.s2.estimated_shift_m_filled",
    ]
    needed_p = [
        "trial",
        "15J_success",
        "15K_v2_success",
        "dp_local_best3_p",
        "dp_local_s2_state_change_magnitude",
        "dp_local_s2_last_action_changed_state",
        "dp_local_s2_ik_failed",
        "dp_local_s2_estimated_shift_m_filled",
        "frozen_gate_replan_probability",
        "frozen_gate_choice",
        "frozen_gate_success",
        "oracle_success",
    ]

    dsmall = pd.concat(
        [d_key, d[needed_d].reset_index(drop=True).add_prefix("D::")],
        axis=1,
    )
    psmall = pd.concat(
        [p_key, p[needed_p].reset_index(drop=True).add_prefix("P::")],
        axis=1,
    )

    key = ["seed", "failure1", "failure2", "failure3"]
    if dsmall.duplicated(key).any() or psmall.duplicated(key).any():
        raise RuntimeError("Historical join key is not one-to-one.")

    m = dsmall.merge(psmall, on=key, how="outer", indicator=True, validate="one_to_one")
    counts = m["_merge"].value_counts().to_dict()
    if counts.get("both", 0) != 300 or len(m) != 300:
        raise RuntimeError(f"Expected 300 exact matches, got {counts}")

    # Verify all five gate features exactly.
    feature_audit = {}
    for raw, paired in RAW_FEATURE_MAP.items():
        ok = numeric_match(m[f"D::{raw}"], m[f"P::{paired}"])
        mismatches = int((~ok).sum())
        feature_audit[f"{raw} -> {paired}"] = mismatches
        if mismatches:
            raise RuntimeError(
                f"Feature mapping failed: {raw} -> {paired}, mismatches={mismatches}"
            )

    # Critical correction from Experiment 03A:
    # 15J_step1 / 15K_v2_step1 are outcome indicators, NOT action names.
    # The initial action sequence comes from local.best3.sequence[0:3].
    # local.a1 is the actually executed first action and should equal sequence[0].
    seq0 = m["D::local.best3.sequence[0]"].map(txt)
    a1 = m["D::local.a1"].map(txt)
    action_mismatches = int((seq0 != a1).sum())
    if action_mismatches:
        raise RuntimeError(
            f"local.a1 does not match local.best3.sequence[0] in {action_mismatches} rows."
        )

    # Back up the empty store without removing it.
    mem.to_csv(BACKUP_OUT, index=False, encoding="utf-8-sig")

    rows = []
    for _, r in m.iterrows():
        keep_success = int(float(r["P::15J_success"]))
        replan_success = int(float(r["P::15K_v2_success"]))
        gate_choice = normalize_choice(r["P::frozen_gate_choice"])
        gate_success = int(float(r["P::frozen_gate_success"]))

        expected_gate_success = keep_success if gate_choice == "KEEP" else replan_success
        if gate_success != expected_gate_success:
            raise RuntimeError(
                f"Gate success mismatch at seed={r['seed']} "
                f"{r['failure1']}->{r['failure2']}->{r['failure3']}"
            )

        oracle_success = int(float(r["P::oracle_success"]))
        expected_oracle_success = max(keep_success, replan_success)
        if oracle_success != expected_oracle_success:
            raise RuntimeError(
                f"Oracle success mismatch at seed={r['seed']}."
            )

        a0 = txt(r["D::local.best3.sequence[0]"])
        a1_ = txt(r["D::local.best3.sequence[1]"])
        a2 = txt(r["D::local.best3.sequence[2]"])
        fseq = " -> ".join([r["failure1"], r["failure2"], r["failure3"]])
        plan = " -> ".join([a0, a1_, a2])

        rows.append({
            "episode_id": (
                f"HIST14G_seed{int(r['seed'])}_trial{int(float(r['P::trial']))}_"
                f"{str(r['failure1']).replace(' ', '_')}_"
                f"{str(r['failure2']).replace(' ', '_')}_"
                f"{str(r['failure3']).replace(' ', '_')}"
            ),
            "seed": int(r["seed"]),
            "run_index": int(float(r["P::trial"])),
            "timestamp": "",
            "source_split": "historical_stage3_14G_bootstrap",
            "environment_regime": "OOD_post_grasp_slip_0.09_0.13m",

            "failure_1": r["failure1"],
            "failure_2": r["failure2"],
            "failure_3": r["failure3"],
            "failure_sequence": fseq,

            "initial_action_1": a0,
            "initial_action_2": a1_,
            "initial_action_3": a2,
            "initial_plan": plan,
            "initial_plan_confidence": float(r["D::local.best3.p"]),

            "best3_p": float(r["P::dp_local_best3_p"]),
            "last_action_changed_state": float(r["P::dp_local_s2_last_action_changed_state"]),
            "state_change_magnitude": float(r["P::dp_local_s2_state_change_magnitude"]),
            "ik_failed": float(r["P::dp_local_s2_ik_failed"]),
            "estimated_shift_m_filled": float(r["P::dp_local_s2_estimated_shift_m_filled"]),

            "stage3_gate_probability_replan": float(r["P::frozen_gate_replan_probability"]),
            "stage3_gate_decision": gate_choice,

            # Historical Stage 3 used paired KEEP/REPLAN executions. The gate's final
            # success is therefore reconstructed from verified paired outcomes.
            "executed_meta_decision": gate_choice,
            "final_success": gate_success,
            "recovery_steps_executed": 3,
            "replans_used": 1 if gate_choice == "REPLAN" else 0,

            "keep_success_if_paired": keep_success,
            "replan_success_if_paired": replan_success,
            "oracle_meta_decision": oracle_choice(keep_success, replan_success),

            "memory_eligible": 1,
            "notes": (
                "Historical verified Stage 3 Exp14G paired episode. "
                "Gate outcome reconstructed from verified paired KEEP/REPLAN executions. "
                "Use only as prior Stage 4 memory; never as Stage 4 efficacy test data."
            ),
        })

    out = pd.DataFrame(rows, columns=FIELDS)

    if len(out) != 300:
        raise RuntimeError(f"Expected 300 imported rows, got {len(out)}.")
    if out["episode_id"].duplicated().any():
        raise RuntimeError("Duplicate episode_id generated.")

    out.to_csv(MEMORY_PATH, index=False, encoding="utf-8-sig")

    summary = {
        "experiment": "03B",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source": "Stage 3 Experiment 14G true OOD",
        "imported_rows": len(out),
        "mapping_key": key,
        "feature_mapping_mismatches": feature_audit,
        "initial_action_source": "local.best3.sequence[0:3]",
        "executed_first_action_source": "local.a1",
        "first_action_mismatches": action_mismatches,
        "gate_success_rate": float(out["final_success"].mean()),
        "keep_success_rate": float(out["keep_success_if_paired"].mean()),
        "replan_success_rate": float(out["replan_success_if_paired"].mean()),
        "gate_choice_counts": out["stage3_gate_decision"].value_counts().to_dict(),
        "oracle_meta_decision_counts": out["oracle_meta_decision"].value_counts().to_dict(),
        "status": "PASS",
        "safeguard": (
            "These 300 rows are historical bootstrap memory only. "
            "Future Stage 4 efficacy must use fresh episodes."
        ),
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    audit = {
        "merge_counts": counts,
        "feature_audit": feature_audit,
        "first_action_mismatches": action_mismatches,
        "correction_from_03A": (
            "15J_step1 and 15K_v2_step1 are numeric step-outcome indicators, not action labels. "
            "Action labels are taken from local.best3.sequence[0:3]."
        ),
    }
    AUDIT_OUT.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print("=" * 100)
    print("STAGE 4 EXPERIMENT 03B: VERIFIED HISTORICAL MEMORY IMPORT")
    print("=" * 100)
    print("Exact historical joins:      300/300")
    print("Five gate-feature mismatches: 0")
    print(f"Initial-action mismatches:    {action_mismatches}")
    print()
    print(f"Imported memory rows:         {len(out)}")
    print(f"KEEP success rate:            {out['keep_success_if_paired'].mean():.6f}")
    print(f"REPLAN success rate:          {out['replan_success_if_paired'].mean():.6f}")
    print(f"Frozen-gate success rate:     {out['final_success'].mean():.6f}")
    print(f"Gate choices:                 {out['stage3_gate_decision'].value_counts().to_dict()}")
    print(f"Oracle meta-decisions:        {out['oracle_meta_decision'].value_counts().to_dict()}")
    print()
    print("Memory:", MEMORY_PATH)
    print("Audit: ", AUDIT_OUT)
    print("Summary:", SUMMARY_OUT)
    print()
    print("STATUS: PASS")
    print()
    print("These 300 episodes are now historical Stage 4 prior memory only.")
    print("They must not be used as the Stage 4 efficacy test set.")
    print("Next: Experiment 04 - design and validate episodic retrieval.")

if __name__ == "__main__":
    main()
