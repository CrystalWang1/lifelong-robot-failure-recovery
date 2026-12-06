from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path

STAGE6 = Path(r"C:\robot_research\robot_recovery_stage6_open_world_transfer")
REQ = {
    "A": STAGE6/"config"/"STAGE6A_COMPLETE_FREEZE.json",
    "B": STAGE6/"config"/"STAGE6B_COMPLETE_FREEZE.json",
    "C": STAGE6/"config"/"STAGE6C_COMPLETE_FREEZE.json",
}
OUT = STAGE6/"config"/"experiment6D01_final_prospective_protocol.json"
OUT_SUM = STAGE6/"results"/"experiment6D01_final_prospective_protocol_summary.json"

FINAL_SEEDS = [9030027,9130027,9230027,9330027,9430027,9530027,9630027,9730027,9830027,9930027]
TARGET = "TRANSIENT_ACTUATOR_JAM -> POST_GRASP_OBJECT_LOSS -> TRANSIENT_IK_FAILURE"

def main():
    for k,p in REQ.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing Stage6{k} freeze: {p}")
    a=json.loads(REQ["A"].read_text())
    b=json.loads(REQ["B"].read_text())
    c=json.loads(REQ["C"].read_text())
    if a.get("status")!="STAGE6A_COMPLETE_QUALIFIED_NEGATIVE_TRANSFER":
        raise RuntimeError("Stage6A freeze mismatch")
    if b.get("status")!="STAGE6B_COMPLETE_PASS_NOVEL_COMPOSITION_ADAPTATION":
        raise RuntimeError("Stage6B freeze mismatch")
    if c.get("status")!="STAGE6C_COMPLETE_NULL_TRANSFER_REPRESENTATION_BOUNDARY":
        raise RuntimeError("Stage6C freeze mismatch")

    protocol = {
        "experiment":"Stage6 6D-01 final prospective protocol freeze",
        "created_utc":datetime.now(timezone.utc).isoformat(),
        "status":"STAGE6D01_FINAL_PROTOCOL_FROZEN",
        "final_stage6_seeds":FINAL_SEEDS,
        "final_seeds_used_at_protocol_freeze":False,
        "scientific_question":"Can the fully frozen recovery architecture sustain reliable recovery under a prospective open-world stream combining context shift, changed failure compositions, continual verified learning, bounded memory, and selective post-failure teacher assistance?",
        "initialization":"COLD_START_NO_PRIOR_DEPLOYMENT_MEMORY",
        "frozen_stage5":{
            "best3_p_offset":-0.20,
            "local_radius":0.50,
            "min_prior_verified_failures":3,
            "baseline_local_successes_required":0,
            "alternate_local_failures_less_than":3,
            "updates":"FACTUAL_EXECUTED_VERIFIED_ONLY",
            "memory_budget":100,
            "memory_consolidation":"STRATIFIED_ACTION_OUTCOME",
            "teacher_trigger":"AFTER_VERIFIED_FIRST_ACTION_FAILURE_ONLY",
            "teacher_proposal":"OPPOSITE_KEEP_REPLAN_DECISION",
            "teacher_execution":"EXECUTE_THEN_VERIFY",
            "teacher_memory":"RETAIN_VERIFIED_FACTUAL_OUTCOMES"
        },
        "prospective_generator":{
            "episodes":600,
            "seed_sets":10,
            "episodes_per_seed":60,
            "post_grasp_slip_m":[0.17,0.21]
        },
        "deployment_stream":{
            "total":300,
            "phase1_general":{
                "n":100,
                "rule":"First 100 deterministic seed/trial-ordered fresh episodes whose first failure is not TRANSIENT_ACTUATOR_JAM."
            },
            "phase2_jam_shift":{
                "n":150,
                "rule":"Deterministic seed/trial-ordered fresh episodes whose first failure is TRANSIENT_ACTUATOR_JAM, excluding the hard target composition, capped at 150."
            },
            "phase3_hard_composition":{
                "n":50,
                "composition":TARGET
            },
            "selection_uses_outcomes":False
        },
        "comparators":[
            "FROZEN_STAGE4_FIRST_ACTION_BASELINE",
            "STAGE5D_FIRST_ACTION",
            "STAGE5D_FINAL_AFTER_TEACHER",
            "ORACLE_KEEP_REPLAN"
        ],
        "success_criteria":{
            "overall_final_recovery_min":0.90,
            "gap_to_oracle_pp_max":2.0,
            "first_action_gain_vs_stage4_pp_min":5.0,
            "teacher_call_rate_max":0.20,
            "memory_rows_max":100,
            "hard_composition_final_recovery_min":0.95,
            "each_phase_final_recovery_min":0.85
        },
        "prohibited_after_final_run":[
            "retuning Stage5 parameters",
            "changing stream definition",
            "changing teacher rule",
            "dropping episodes based on outcomes",
            "reusing final seeds for tuning",
            "changing success criteria"
        ],
        "next":"6D02_FINAL_PROSPECTIVE_OPEN_WORLD_RUN"
    }
    summary = {
        "status":protocol["status"],
        "final_seeds":FINAL_SEEDS,
        "final_seeds_used":False,
        "deployment_episodes":300,
        "phases":{"general":100,"jam_shift":150,"hard_composition":50},
        "target":TARGET,
        "next":"6D02"
    }
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT_SUM.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    OUT_SUM.write_text(json.dumps(summary,indent=2),encoding="utf-8")

    print("="*126)
    print("STAGE 6D-01 — FINAL PROSPECTIVE PROTOCOL FREEZE")
    print("="*126)
    print("Stage6A/B/C frozen:              YES")
    print("Final Stage6 seeds used:         NO")
    print("Reserved seeds:")
    print(" ", FINAL_SEEDS)
    print()
    print("Deployment initialization:       COLD START")
    print("Phase 1: 100 general non-JAM-first episodes")
    print("Phase 2: 150 JAM-first shift episodes excluding hard target")
    print("Phase 3:  50 hard target-composition episodes")
    print()
    print("Hard target:")
    print(" ", TARGET)
    print()
    print("Success criteria:")
    print("  final recovery >= 90%; oracle gap <= 2 pp")
    print("  first-action gain vs Stage4 >= 5 pp")
    print("  teacher calls <= 20%; memory <= 100")
    print("  hard target final >= 95%; every phase final >= 85%")
    print()
    print("NO CHANGES AFTER THE FINAL RUN BEGINS.")
    print("Saved:", OUT)
    print("Saved:", OUT_SUM)
    print()
    print("STATUS: STAGE6D01_FINAL_PROTOCOL_FROZEN")
    print("Next: 6D-02 — execute final prospective open-world run exactly once.")

if __name__=="__main__":
    main()
