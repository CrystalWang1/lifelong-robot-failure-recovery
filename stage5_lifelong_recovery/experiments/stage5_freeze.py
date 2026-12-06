from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

STAGE5 = Path(r"C:\robot_research\robot_recovery_stage5_lifelong_recovery")

REQUIRED = {
    "5A_final_summary": STAGE5 / "results" / "experiment5A12_final_summary.json",
    "5B_final_summary": STAGE5 / "results" / "experiment5B03_final_summary.json",
    "5C_family_summary": STAGE5 / "config" / "experiment5C04_selected_abstention_rule.json",
    "5D_final_summary": STAGE5 / "results" / "experiment5D05_final_summary.json",
    "5A_rule_freeze": STAGE5 / "config" / "experiment5A11_final_rule_freeze.json",
    "5B_rule_freeze": STAGE5 / "config" / "experiment5B02_final_memory_rule_freeze.json",
    "5D_rule_freeze": STAGE5 / "config" / "experiment5D04_final_teacher_rule_freeze.json",
}

OUT_FREEZE = STAGE5 / "config" / "STAGE5_COMPLETE_FREEZE.json"
OUT_SUMMARY = STAGE5 / "results" / "STAGE5_COMPLETE_SUMMARY.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    missing = [str(p) for p in REQUIRED.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Cannot freeze Stage 5; required files are missing:\n" +
            "\n".join(missing)
        )

    f5a = json.loads(REQUIRED["5A_final_summary"].read_text(encoding="utf-8"))
    f5b = json.loads(REQUIRED["5B_final_summary"].read_text(encoding="utf-8"))
    f5c = json.loads(REQUIRED["5C_family_summary"].read_text(encoding="utf-8"))
    f5d = json.loads(REQUIRED["5D_final_summary"].read_text(encoding="utf-8"))

    if f5a.get("status") != "PASS_FINAL_PROSPECTIVE_TEST":
        raise RuntimeError("Stage 5A final status mismatch.")
    if f5b.get("status") != "FINAL_5B_PROSPECTIVE_CRITERIA_NOT_ALL_MET":
        raise RuntimeError("Stage 5B final status mismatch.")
    if f5c.get("status") != "NO_5C_ABSTENTION_RULE_QUALIFIED":
        raise RuntimeError("Stage 5C final development conclusion mismatch.")
    if f5d.get("status") != "PASS_FINAL_5D_PROSPECTIVE_TEST":
        raise RuntimeError("Stage 5D final status mismatch.")

    now = datetime.now(timezone.utc).isoformat()

    artifacts = {}
    for name, path in REQUIRED.items():
        artifacts[name] = {
            "path": str(path),
            "sha256": sha256_file(path),
        }

    freeze = {
        "project": "Stage 5 Lifelong Robot Recovery",
        "created_utc": now,
        "status": "STAGE5_COMPLETE_FROZEN",
        "completion_decision": (
            "Stage 5A-5D is complete. No further tuning, threshold search, "
            "memory-budget search, teacher-trigger modification, seed reuse, "
            "or post-hoc rule alteration is permitted for the frozen Stage 5 evidence."
        ),
        "research_question": (
            "Can a robot continually improve recovery during deployment by "
            "remembering verified experience, operating under bounded memory, "
            "recognizing limitations of prior experience, and selectively "
            "requesting external help when autonomous recovery fails?"
        ),
        "frozen_stage_results": {
            "5A_continual_factual_memory": {
                "status": "PASS",
                "prospective_episodes": 600,
                "stage4_success": 0.83333,
                "stage5A_success": 0.90667,
                "oracle": 0.91667,
                "gain_vs_stage4_pp": 7.33,
                "gap_to_oracle_pp": 1.00,
                "helpful_overrides": 44,
                "harmful_overrides": 0,
                "interpretation": (
                    "Continual factual deployment memory improves frozen recovery "
                    "decisions without retraining underlying models."
                ),
            },
            "5B_bounded_memory": {
                "status": "QUALIFIED_NEGATIVE",
                "prospective_episodes": 600,
                "unbounded_stage5A_success": 0.90667,
                "bounded100_success": 0.88833,
                "stage4_success": 0.83333,
                "oracle": 0.91667,
                "loss_vs_unbounded_pp": 1.83,
                "gain_vs_stage4_pp": 5.50,
                "helpful_vs_stage4": 38,
                "harmful_vs_stage4": 5,
                "memory_budget": 100,
                "total_evictions": 500,
                "interpretation": (
                    "Bounded memory retains substantial benefit but does not fully "
                    "preserve unbounded performance under the preregistered criterion."
                ),
            },
            "5C_novelty_insufficiency": {
                "status": "NEGATIVE_FOR_EFFICIENT_PREACTION_ABSTENTION",
                "best_signal_auc": 0.859,
                "best_signal": "baseline local verified failure fraction",
                "disagreement_only_recall": 1.00,
                "disagreement_only_abstention_rate": 0.36333,
                "selected_rule": None,
                "interpretation": (
                    "Pre-action novelty/insufficiency signals can identify risky "
                    "states but require excessive abstention to achieve high recall; "
                    "no rule met the frozen efficiency criteria."
                ),
            },
            "5D_selective_teacher_assistance": {
                "status": "PASS",
                "prospective_episodes": 600,
                "stage4_success": 0.83333,
                "first_action_success": 0.89833,
                "final_success": 0.91667,
                "oracle": 0.91667,
                "gain_vs_stage4_pp": 8.33,
                "gap_to_oracle_pp": 0.00,
                "teacher_calls": 61,
                "teacher_call_rate": 0.10167,
                "teacher_successful_rescues": 11,
                "memory_budget": 100,
                "teacher_memory_ablation_calls": 64,
                "teacher_memory_calls_saved": 3,
                "teacher_memory_call_rate_reduction_pp": 0.50,
                "interpretation": (
                    "Verified post-failure teacher escalation closes the residual "
                    "performance gap with low assistance demand. Retaining teacher "
                    "outcomes provides a modest directional reduction in future calls."
                ),
            },
        },
        "integrated_claim": (
            "A robot can continually improve recovery using verified factual "
            "experience, retain most of that benefit under bounded memory, and "
            "close the remaining recovery gap through low-frequency post-failure "
            "teacher assistance, without retraining the underlying recovery models."
        ),
        "claim_limits": [
            "Do not claim that bounded memory is performance-equivalent to unbounded memory.",
            "Do not claim that generic pre-action novelty detection met the efficiency target.",
            "Do not claim that teacher dependence decreases monotonically over deployment.",
            "Do not claim hardware validation from these simulation experiments.",
            "Do not retune Stage 5 using any Stage 5 final prospective outcomes.",
        ],
        "frozen_artifacts": artifacts,
    }

    summary = {
        "status": "STAGE5_COMPLETE_FROZEN",
        "stage5A": "PASS",
        "stage5B": "QUALIFIED_NEGATIVE",
        "stage5C": "NEGATIVE_FOR_EFFICIENT_PREACTION_ABSTENTION",
        "stage5D": "PASS",
        "final_stage5_success": 0.91667,
        "oracle_success": 0.91667,
        "teacher_call_rate": 0.10167,
        "memory_budget": 100,
        "next_recommended_work": (
            "Documentation, paper writing, and hardware validation only; "
            "no further Stage 5 tuning."
        ),
    }

    OUT_FREEZE.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)

    OUT_FREEZE.write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 124)
    print("STAGE 5 COMPLETE FREEZE")
    print("=" * 124)
    print("5A: PASS")
    print("5B: QUALIFIED NEGATIVE")
    print("5C: NEGATIVE FOR EFFICIENT PRE-ACTION ABSTENTION")
    print("5D: PASS")
    print()
    print("FINAL FROZEN STAGE 5:")
    print("  final recovery success: 91.667%")
    print("  oracle ceiling:         91.667%")
    print("  teacher call rate:      10.167%")
    print("  bounded memory:         100 records")
    print()
    print("NO FURTHER STAGE 5 TUNING IS PERMITTED.")
    print()
    print("Saved:", OUT_FREEZE)
    print("Saved:", OUT_SUMMARY)
    print()
    print("STATUS: STAGE5_COMPLETE_FROZEN")


if __name__ == "__main__":
    main()
