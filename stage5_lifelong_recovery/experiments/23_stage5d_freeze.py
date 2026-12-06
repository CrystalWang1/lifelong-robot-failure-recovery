from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

STAGE5 = Path(r"C:\robot_research\robot_recovery_stage5_lifelong_recovery")

FREEZE_5B = STAGE5 / "config" / "experiment5B02_final_memory_rule_freeze.json"
DEV_5D02 = STAGE5 / "results" / "experiment5D02_teacher_execution_development_summary.json"
DEV_5D03 = STAGE5 / "results" / "experiment5D03_teacher_memory_ablation.json"

OUT_FREEZE = STAGE5 / "config" / "experiment5D04_final_teacher_rule_freeze.json"
OUT_PROTOCOL = STAGE5 / "config" / "experiment5D04_final_prospective_protocol.json"
OUT_SUMMARY = STAGE5 / "results" / "experiment5D04_freeze_summary.json"

FINAL_5D_SEEDS = [
    7030027, 7130027, 7230027, 7330027, 7430027,
    7530027, 7630027, 7730027, 7830027, 7930027,
]

EPISODES_PER_SEED = 60
TOTAL_EPISODES = 600
CHECKPOINTS = [0, 10, 25, 50, 100, 200, 300, 450, 600]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    for p in [FREEZE_5B, DEV_5D02, DEV_5D03]:
        if not p.exists():
            raise FileNotFoundError(p)

    f5b = json.loads(FREEZE_5B.read_text(encoding="utf-8"))
    d2 = json.loads(DEV_5D02.read_text(encoding="utf-8"))
    d3 = json.loads(DEV_5D03.read_text(encoding="utf-8"))

    br = f5b["bounded_memory_rule"]
    if br["strategy"] != "STRATIFIED_ACTION_OUTCOME":
        raise RuntimeError("Unexpected Stage5B memory strategy.")
    if int(br["memory_budget"]) != 100:
        raise RuntimeError("Unexpected Stage5B memory budget.")

    if d2.get("status") != "PASS_5D02_DEVELOPMENT_REPLAY":
        raise RuntimeError("5D-02 development replay status mismatch.")
    if d3.get("status") != "PASS_5D03_TEACHER_MEMORY_ABLATION":
        raise RuntimeError("5D-03 ablation status mismatch.")

    now = datetime.now(timezone.utc).isoformat()

    freeze = {
        "experiment": "Stage5 5D-04 final teacher-assistance rule freeze",
        "created_utc": now,
        "status": "FINAL_5D_RULE_FROZEN_BEFORE_PROSPECTIVE_TEST",
        "source_files": {
            "stage5B_rule_freeze": str(FREEZE_5B),
            "stage5B_rule_freeze_sha256": sha256_file(FREEZE_5B),
            "stage5D02_development": str(DEV_5D02),
            "stage5D02_sha256": sha256_file(DEV_5D02),
            "stage5D03_ablation": str(DEV_5D03),
            "stage5D03_sha256": sha256_file(DEV_5D03),
        },
        "frozen_stage5B_base": {
            "memory_strategy": "STRATIFIED_ACTION_OUTCOME",
            "memory_budget": 100,
            "best3_p_offset": -0.20,
            "local_radius": 0.50,
            "minimum_prior_verified_failures": 3,
        },
        "frozen_teacher_protocol": {
            "trigger": "after every verified first-action failure",
            "teacher_proposal": "opposite recovery decision from failed first action",
            "teacher_proposal_executed": True,
            "teacher_outcome_verified": True,
            "retain_first_action_outcome": True,
            "retain_teacher_action_outcome": True,
            "counterfactual_outcome_used_before_teacher_call": False,
            "memory_consolidation_after_each_verified_append": True,
        },
        "development_evidence": {
            "stage5D02_final_success_rate": 0.916667,
            "stage5D02_teacher_call_rate": 0.101667,
            "stage5D02_teacher_calls": 61,
            "stage5D03_teacher_calls_saved_by_retention": 6,
            "stage5D03_teacher_call_rate_reduction_pp": 1.0,
            "stage5D03_first_action_success_gain_pp": 1.0,
            "claim_limit": (
                "Teacher-memory retention modestly reduces assistance demand "
                "relative to not retaining teacher outcomes; do not claim "
                "monotonic decline in teacher dependence over deployment."
            ),
        },
        "no_more_tuning_rule": (
            "Do not change the teacher trigger, teacher proposal, memory-retention "
            "logic, Stage5B decision rule, memory budget, consolidation strategy, "
            "observation shift, local radius, or failure threshold after viewing "
            "any prospective Stage5D outcome."
        ),
    }

    protocol = {
        "experiment": "Stage5 5D final prospective teacher-assistance validation",
        "created_utc": now,
        "status": "PROSPECTIVE_5D_PROTOCOL_PREREGISTERED",
        "fresh_seed_bases": FINAL_5D_SEEDS,
        "episodes_per_seed": EPISODES_PER_SEED,
        "planned_total_episodes": TOTAL_EPISODES,
        "learning_curve_checkpoints": CHECKPOINTS,
        "physical_regime": {
            "post_grasp_object_loss_slip_range_m": [0.17, 0.21],
        },
        "observation_shift": {
            "feature": "best3_p",
            "offset": -0.20,
        },
        "primary_policy": (
            "Frozen Stage5D: bounded Stage5B first action; verify; if it fails, "
            "request teacher; teacher proposes opposite recovery decision; execute "
            "and verify; retain both verified factual outcomes under 100-record "
            "stratified bounded memory."
        ),
        "prospective_ablation": (
            "Run a parallel NO_TEACHER_MEMORY policy on the same paired stream. "
            "It receives the same teacher rescue after verified failure but does "
            "not retain teacher-action outcomes. Each policy updates only from "
            "its own executed factual outcomes."
        ),
        "primary_endpoints": [
            "Stage5D final episode success rate",
            "teacher call rate",
            "autonomous first-action success rate",
            "final and maximum memory size",
            "teacher-call reduction from retaining teacher outcomes",
        ],
        "secondary_endpoints": [
            "performance gap to oracle",
            "gain over frozen Stage4",
            "teacher successful rescue count",
            "early/middle/late teacher call rates",
        ],
        "success_criteria": {
            "stage5D_final_success_within_oracle_pp": 1.0,
            "max_teacher_call_rate": 0.15,
            "must_outperform_stage4_final_success": True,
            "memory_must_never_exceed": 100,
            "teacher_memory_retention_effect": (
                "directional: retained-teacher-memory policy should require "
                "no more teacher calls than no-teacher-memory ablation"
            ),
        },
        "integrity_rules": [
            "Fresh Stage5D seeds are not used before this freeze.",
            "Teacher is queried only after verified first-action failure.",
            "Teacher proposal is executed before its outcome is known.",
            "Unexecuted counterfactual outcomes are not used for online updates.",
            "Both first-action and teacher-action outcomes are stored only after verification.",
            "No post-outcome retuning is permitted.",
        ],
        "frozen_rule_reference": str(OUT_FREEZE),
    }

    OUT_FREEZE.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)

    OUT_FREEZE.write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    OUT_PROTOCOL.write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    summary = {
        "status": "PASS_5D_FINAL_RULE_AND_PROTOCOL_FREEZE",
        "teacher_trigger": "after every verified first-action failure",
        "teacher_proposal": "opposite recovery decision",
        "retain_teacher_outcome": True,
        "memory_budget": 100,
        "fresh_seed_bases": FINAL_5D_SEEDS,
        "planned_total_episodes": TOTAL_EPISODES,
        "next_step": "Run one-shot fresh prospective Stage5D validation.",
    }

    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 124)
    print("STAGE 5D-04: FINAL TEACHER RULE + PROSPECTIVE PROTOCOL FREEZE")
    print("=" * 124)
    print("DEVELOPMENT EVIDENCE ACCEPTED")
    print("  Stage5D final development success:      91.667%")
    print("  Stage5D teacher call rate:              10.167%")
    print("  Calls saved by retaining teacher memory: 6")
    print("  Teacher call-rate reduction:            1.00 pp")
    print("  First-action success gain:              1.00 pp")
    print()
    print("FINAL 5D RULE FROZEN")
    print("  trigger:              after verified first-action failure")
    print("  teacher proposal:     opposite recovery decision")
    print("  execute + verify:     YES")
    print("  retain teacher data:  YES")
    print("  bounded memory:       100 records")
    print()
    print("FRESH 5D PROSPECTIVE STREAM")
    print("  seeds:", FINAL_5D_SEEDS)
    print("  episodes per seed:", EPISODES_PER_SEED)
    print("  total episodes:", TOTAL_EPISODES)
    print("  checkpoints:", CHECKPOINTS)
    print()
    print("Saved:", OUT_FREEZE)
    print("Saved:", OUT_PROTOCOL)
    print("Saved:", OUT_SUMMARY)
    print()
    print("STATUS: PASS_5D_FINAL_RULE_AND_PROTOCOL_FREEZE")
    print("Do not change the 5D rule after viewing prospective outcomes.")


if __name__ == "__main__":
    main()
