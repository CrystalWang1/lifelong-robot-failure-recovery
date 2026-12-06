from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

STAGE5 = Path(r"C:\robot_research\robot_recovery_stage5_lifelong_recovery")

SELECTED_SHIFT = STAGE5 / "config" / "experiment5A06_selected_confidence_shift.json"
SELECTED_RULE = STAGE5 / "config" / "experiment5A10_selected_failure_override_rule.json"
DEV_RESULTS = STAGE5 / "results" / "experiment5A10_failure_override_calibration.csv"

OUT_FREEZE = STAGE5 / "config" / "experiment5A11_final_rule_freeze.json"
OUT_PROTOCOL = STAGE5 / "config" / "experiment5A11_final_prospective_protocol.json"
OUT_SUMMARY = STAGE5 / "results" / "experiment5A11_freeze_summary.json"

FINAL_SEED_BASES = [
    4030027, 4130027, 4230027, 4330027, 4430027,
    4530027, 4630027, 4730027, 4830027, 4930027,
]

PLANNED_EPISODES = 600
EPISODES_PER_SEED = 60

CHECKPOINTS = [0, 10, 25, 50, 100, 200, 300, 450, 600]

FROZEN_RULE = {
    "selected_observation_shift": {
        "feature": "best3_p",
        "offset": -0.20,
        "transform": "clip(original_best3_p - 0.20, 0, 1)",
    },
    "base_physical_regime": {
        "post_grasp_object_loss_slip_min_m": 0.17,
        "post_grasp_object_loss_slip_max_m": 0.21,
    },
    "decision_features": [
        "best3_p",
        "last_action_changed_state",
        "state_change_magnitude",
        "ik_failed",
        "estimated_shift_m_filled",
    ],
    "stage4_baseline": "frozen Experiment09 observable-only kNN5 memory policy",
    "continual_override": {
        "local_distance_space": "frozen Stage4 standardized 5-feature space",
        "local_radius": 0.50,
        "minimum_prior_verified_failures": 3,
        "require_zero_prior_local_successes_for_baseline_action": True,
        "require_alternate_failures_below_threshold": True,
        "fallback": "frozen Stage4 decision",
    },
    "update_rule": (
        "At episode t, decide using only deployment memories available before t. "
        "Execute the selected KEEP/REPLAN action. After outcome verification, append "
        "only the executed action and its observed binary success/failure. Never append "
        "the unexecuted counterfactual outcome."
    ),
    "prohibited_information": [
        "future failures",
        "full ordered failure sequence as a decision input",
        "counterfactual outcome of unexecuted action",
        "future deployment episodes",
        "final-test outcomes for retuning",
    ],
}

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    for p in [SELECTED_SHIFT, SELECTED_RULE, DEV_RESULTS]:
        if not p.exists():
            raise FileNotFoundError(p)

    shift = json.loads(SELECTED_SHIFT.read_text(encoding="utf-8"))
    rule = json.loads(SELECTED_RULE.read_text(encoding="utf-8"))

    if abs(float(shift.get("selected_offset")) - (-0.20)) > 1e-12:
        raise RuntimeError(
            f"Expected frozen selected confidence shift -0.20, got {shift.get('selected_offset')}"
        )

    if int(rule.get("selected_min_verified_failures")) != 3:
        raise RuntimeError(
            "Expected selected failure threshold = 3 from Experiment 5A-10."
        )

    if abs(float(rule.get("local_radius_standardized")) - 0.50) > 1e-12:
        raise RuntimeError(
            "Expected selected local radius = 0.50 from Experiment 5A-10."
        )

    now = datetime.now(timezone.utc).isoformat()

    freeze = {
        "experiment": "Stage5 5A-11 final continual-learning rule freeze",
        "created_utc": now,
        "status": "FINAL_RULE_FROZEN_BEFORE_PROSPECTIVE_TEST",
        "development_evidence": {
            "selected_shift_file": str(SELECTED_SHIFT),
            "selected_shift_sha256": sha256_file(SELECTED_SHIFT),
            "selected_rule_file": str(SELECTED_RULE),
            "selected_rule_sha256": sha256_file(SELECTED_RULE),
            "development_results_file": str(DEV_RESULTS),
            "development_results_sha256": sha256_file(DEV_RESULTS),
            "development_seed_bases": [5030027, 5130027, 5230027],
            "development_final_selected_rule": {
                "best3_p_offset": -0.20,
                "local_radius": 0.50,
                "minimum_prior_verified_failures": 3,
            },
            "development_result": {
                "frozen_stage4_success": 0.8333333333333334,
                "continual_rule_success": 0.8944444444444445,
                "oracle_success": 0.9166666666666666,
                "gain_vs_stage4_pp": 6.111111111111111,
                "helpful_overrides": 11,
                "harmful_overrides": 0,
            },
        },
        "frozen_rule": FROZEN_RULE,
        "no_more_tuning_rule": (
            "No threshold, radius, observation-shift, feature, fallback, memory-update, "
            "or selection-rule changes after any final prospective outcome is viewed."
        ),
    }

    protocol = {
        "experiment": "Stage5 5A final prospective continual-learning validation",
        "created_utc": now,
        "status": "PROSPECTIVE_PROTOCOL_PREREGISTERED",
        "final_seed_bases": FINAL_SEED_BASES,
        "planned_seed_sets": len(FINAL_SEED_BASES),
        "episodes_per_seed_set": EPISODES_PER_SEED,
        "planned_total_episodes": PLANNED_EPISODES,
        "learning_curve_checkpoints": CHECKPOINTS,
        "physical_regime": {
            "post_grasp_object_loss_slip_range_m": [0.17, 0.21],
        },
        "observation_shift": {
            "feature": "best3_p",
            "offset": -0.20,
        },
        "primary_comparison": (
            "Frozen Stage4 baseline versus Stage5 factual-only continual override "
            "under the same final prospective stream."
        ),
        "secondary_comparisons": [
            "Stage3 frozen gate",
            "Always KEEP",
            "Always REPLAN",
            "simulation-only oracle ceiling",
        ],
        "primary_endpoints": [
            "overall final recovery success rate",
            "paired helpful versus harmful decision changes",
            "learning curve over deployment episodes",
        ],
        "secondary_endpoints": [
            "number of overrides",
            "teacher/counterfactual-free deployment memory growth",
            "gap to oracle",
            "per-seed robustness",
        ],
        "causal_learning_check": (
            "At every episode, Stage5 may use only previously accumulated factual deployment "
            "memories. The episode's own outcome is appended only after execution and verification."
        ),
        "final_seed_protection": {
            "used_during_development": False,
            "rule_frozen_before_use": True,
        },
        "frozen_rule_reference": str(OUT_FREEZE),
    }

    OUT_FREEZE.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)

    OUT_FREEZE.write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    OUT_PROTOCOL.write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    summary = {
        "status": "PASS_FINAL_RULE_AND_PROTOCOL_FREEZE",
        "final_rule_file": str(OUT_FREEZE),
        "final_protocol_file": str(OUT_PROTOCOL),
        "final_seed_bases": FINAL_SEED_BASES,
        "planned_total_episodes": PLANNED_EPISODES,
        "rule": {
            "best3_p_offset": -0.20,
            "local_radius": 0.50,
            "minimum_prior_verified_failures": 3,
        },
        "next_step": (
            "Build and run the prospective final Stage5A stream using only the frozen rule "
            "and reserved final seeds. Do not tune after outcomes are observed."
        ),
    }

    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 120)
    print("STAGE 5A-11: FINAL RULE + PROSPECTIVE PROTOCOL FREEZE")
    print("=" * 120)
    print("Development result accepted:")
    print("  Frozen Stage4:       83.333%")
    print("  Continual rule:      89.444%")
    print("  Oracle:              91.667%")
    print("  Gain vs Stage4:      +6.11 pp")
    print("  Helpful overrides:   11")
    print("  Harmful overrides:   0")
    print()
    print("FINAL RULE FROZEN")
    print("  best3_p offset:              -0.20")
    print("  local standardized radius:   0.50")
    print("  verified failures required:  3")
    print("  decision update:             factual-only, after verification")
    print()
    print("FINAL PROSPECTIVE STREAM PREREGISTERED")
    print("  final seed bases:", FINAL_SEED_BASES)
    print("  episodes per seed:", EPISODES_PER_SEED)
    print("  total episodes:", PLANNED_EPISODES)
    print("  checkpoints:", CHECKPOINTS)
    print()
    print("Saved:", OUT_FREEZE)
    print("Saved:", OUT_PROTOCOL)
    print("Saved:", OUT_SUMMARY)
    print()
    print("STATUS: PASS_FINAL_RULE_AND_PROTOCOL_FREEZE")
    print("Do not modify the frozen rule after viewing final prospective outcomes.")

if __name__ == "__main__":
    main()
