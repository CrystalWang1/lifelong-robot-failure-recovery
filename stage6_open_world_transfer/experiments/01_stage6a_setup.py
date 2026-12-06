from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

STAGE5 = Path(r"C:\robot_research\robot_recovery_stage5_lifelong_recovery")
STAGE6 = Path(r"C:\robot_research\robot_recovery_stage6_open_world_transfer")

STAGE5_FREEZE = STAGE5 / "config" / "STAGE5_COMPLETE_FREEZE.json"
STAGE5_SUMMARY = STAGE5 / "results" / "STAGE5_COMPLETE_SUMMARY.json"

OUT_PROVENANCE = STAGE6 / "config" / "experiment6A01_stage5_provenance.json"
OUT_PROTOCOL = STAGE6 / "config" / "experiment6A01_open_world_transfer_protocol.json"
OUT_SUMMARY = STAGE6 / "results" / "experiment6A01_setup_summary.json"

DEVELOPMENT_SEEDS = [8030027, 8130027, 8230027]

FINAL_PROSPECTIVE_SEEDS = [
    9030027, 9130027, 9230027, 9330027, 9430027,
    9530027, 9630027, 9730027, 9830027, 9930027,
]

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    for p in [STAGE5_FREEZE, STAGE5_SUMMARY]:
        if not p.exists():
            raise FileNotFoundError(f"Required frozen Stage 5 artifact not found:\n{p}")

    freeze5 = json.loads(STAGE5_FREEZE.read_text(encoding="utf-8"))
    summary5 = json.loads(STAGE5_SUMMARY.read_text(encoding="utf-8"))

    if freeze5.get("status") != "STAGE5_COMPLETE_FROZEN":
        raise RuntimeError("Stage 5 freeze status mismatch.")
    if summary5.get("status") != "STAGE5_COMPLETE_FROZEN":
        raise RuntimeError("Stage 5 summary status mismatch.")

    now = datetime.now(timezone.utc).isoformat()

    provenance = {
        "experiment": "Stage 6A-01 Stage 5 provenance import",
        "created_utc": now,
        "status": "STAGE5_IMPORTED_AS_FROZEN_BASELINE",
        "stage5_source": {
            "freeze_path": str(STAGE5_FREEZE),
            "freeze_sha256": sha256_file(STAGE5_FREEZE),
            "summary_path": str(STAGE5_SUMMARY),
            "summary_sha256": sha256_file(STAGE5_SUMMARY),
        },
        "frozen_stage5_components": {
            "stage5A": {
                "best3_p_offset": -0.20,
                "local_radius": 0.50,
                "minimum_prior_verified_failures": 3,
                "online_update": "executed action + verified factual outcome only",
            },
            "stage5B": {
                "memory_strategy": "STRATIFIED_ACTION_OUTCOME",
                "memory_budget": 100,
            },
            "stage5C": {
                "efficient_preaction_abstention_rule_selected": False,
            },
            "stage5D": {
                "teacher_trigger": "after every verified first-action failure",
                "teacher_proposal": "opposite recovery decision from failed first action",
                "execute_teacher_proposal": True,
                "verify_teacher_outcome": True,
                "retain_teacher_outcome": True,
            },
        },
        "stage5_final_reference_results": {
            "final_success_rate": 0.91667,
            "oracle_success_rate": 0.91667,
            "teacher_call_rate": 0.10167,
            "memory_budget": 100,
        },
        "stage6_rule": (
            "Stage 6 may change only deployment context/distribution and "
            "transfer initialization. Frozen Stage 5 decision, memory, and "
            "teacher parameters may not be retuned."
        ),
    }

    protocol = {
        "experiment": "Stage 6A-01 Open-World Recovery Transfer Protocol",
        "created_utc": now,
        "status": "STAGE6_OPEN_WORLD_PROTOCOL_PREREGISTERED",
        "research_question": (
            "Can a frozen lifelong recovery architecture transfer previously "
            "verified recovery knowledge to changed deployment contexts, reducing "
            "relearning and external assistance while avoiding harmful negative transfer?"
        ),
        "stage6_scope": {
            "known_recovery_actions_only": True,
            "new_failure_skill_learning_in_6A": False,
            "underlying_stage1_to_stage5_models_frozen": True,
            "context_distribution_may_change": True,
            "deployment_memory_initialization_may_be_compared": True,
        },
        "development_seeds": DEVELOPMENT_SEEDS,
        "reserved_final_prospective_seeds": FINAL_PROSPECTIVE_SEEDS,
        "seed_integrity": {
            "development_seeds_may_be_used_for_calibration": True,
            "final_seeds_must_remain_unused_until_transfer_rule_frozen": True,
        },
        "planned_stage6_arc": {
            "6A": "Context-shift generalization using known failure families.",
            "6B": "Novel compositions/orderings of known failures.",
            "6C": (
                "Recovery-knowledge transfer: compare cold-start versus "
                "prior-memory initialization and quantify adaptation speed."
            ),
            "6D": (
                "Fresh prospective open-world validation after all Stage 6 "
                "transfer rules are frozen."
            ),
        },
        "initial_6A_comparisons": [
            "Frozen Stage 4 baseline",
            "Frozen Stage 5 with empty deployment memory",
            "Frozen Stage 5 initialized with prior verified deployment memory",
            "Frozen Stage 5 with selective teacher assistance",
            "Oracle evaluation-only upper bound",
        ],
        "primary_stage6_outcomes": [
            "recovery success",
            "adaptation speed after context shift",
            "teacher call rate",
            "memory utilization",
            "retention of prior-context performance",
            "negative transfer",
        ],
        "allowed_stage6_changes": [
            "failure-family frequency distribution",
            "failure-sequence composition distribution",
            "observable context distribution",
            "physical disturbance severity within explicitly declared new regimes",
            "initialization of deployment memory for transfer comparisons",
        ],
        "prohibited_changes": [
            "retuning Stage 5 best3_p offset",
            "retuning Stage 5 local radius",
            "retuning Stage 5 verified-failure threshold",
            "retuning Stage 5 memory budget",
            "changing Stage 5 bounded-memory eviction strategy",
            "changing Stage 5 teacher trigger",
            "using future failures as decision inputs",
            "using unexecuted counterfactual outcomes for online learning",
            "using final Stage 6 prospective seeds during development",
        ],
        "first_next_experiment": {
            "name": "6A-02 Context-Shift Headroom Audit",
            "purpose": (
                "Identify a meaningful but solvable distribution shift among known "
                "failure families using development seeds only. The shift must create "
                "measurable degradation without introducing a new recovery skill."
            ),
        },
    }

    summary = {
        "status": "PASS_STAGE6A01_SETUP",
        "stage5_imported_frozen": True,
        "development_seeds": DEVELOPMENT_SEEDS,
        "reserved_final_seeds": FINAL_PROSPECTIVE_SEEDS,
        "next_experiment": "6A-02 Context-Shift Headroom Audit",
    }

    OUT_PROVENANCE.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)

    OUT_PROVENANCE.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    OUT_PROTOCOL.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 124)
    print("STAGE 6A-01: STAGE 5 PROVENANCE IMPORT + OPEN-WORLD TRANSFER PROTOCOL")
    print("=" * 124)
    print("Stage 5 frozen baseline verified: YES")
    print("Stage 5 retuning permitted:       NO")
    print()
    print("DEVELOPMENT SEEDS")
    print(" ", DEVELOPMENT_SEEDS)
    print()
    print("RESERVED FINAL PROSPECTIVE SEEDS")
    print(" ", FINAL_PROSPECTIVE_SEEDS)
    print()
    print("Stage 6A: context-shift generalization")
    print("Stage 6B: novel compositions of known failures")
    print("Stage 6C: recovery-knowledge transfer")
    print("Stage 6D: final prospective open-world validation")
    print()
    print("Saved:", OUT_PROVENANCE)
    print("Saved:", OUT_PROTOCOL)
    print("Saved:", OUT_SUMMARY)
    print()
    print("STATUS: PASS_STAGE6A01_SETUP")
    print("Next: run 6A-02 using DEVELOPMENT seeds only. Do not touch final Stage 6 seeds.")

if __name__ == "__main__":
    main()
