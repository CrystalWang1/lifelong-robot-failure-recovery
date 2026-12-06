from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

STAGE5 = Path(r"C:\robot_research\robot_recovery_stage5_lifelong_recovery")

SELECTED_5B = STAGE5 / "config" / "experiment5B01_selected_memory_rule.json"
FREEZE_5A = STAGE5 / "config" / "experiment5A11_final_rule_freeze.json"

OUT_FREEZE = STAGE5 / "config" / "experiment5B02_final_memory_rule_freeze.json"
OUT_PROTOCOL = STAGE5 / "config" / "experiment5B02_final_prospective_protocol.json"
OUT_SUMMARY = STAGE5 / "results" / "experiment5B02_freeze_summary.json"

# Fresh prospective seeds, distinct from:
# - Stage5A development: 5030027, 5130027, 5230027
# - Stage5A final: 4030027 ... 4930027
FINAL_5B_SEEDS = [
    6030027, 6130027, 6230027, 6330027, 6430027,
    6530027, 6630027, 6730027, 6830027, 6930027,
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
    for p in [SELECTED_5B, FREEZE_5A]:
        if not p.exists():
            raise FileNotFoundError(p)

    m5b = json.loads(SELECTED_5B.read_text(encoding="utf-8"))
    m5a = json.loads(FREEZE_5A.read_text(encoding="utf-8"))

    sel = m5b.get("selected_rule")
    if not sel:
        raise RuntimeError("5B-01 did not select a bounded memory rule.")

    if sel["strategy"] != "STRATIFIED_ACTION_OUTCOME":
        raise RuntimeError(
            f"Unexpected selected strategy: {sel['strategy']}"
        )

    if int(sel["memory_budget"]) != 100:
        raise RuntimeError(
            f"Unexpected selected budget: {sel['memory_budget']}"
        )

    fr = m5a["frozen_rule"]

    if abs(
        float(fr["selected_observation_shift"]["offset"]) - (-0.20)
    ) > 1e-12:
        raise RuntimeError("Stage5A best3_p shift mismatch.")

    if abs(
        float(fr["continual_override"]["local_radius"]) - 0.50
    ) > 1e-12:
        raise RuntimeError("Stage5A local radius mismatch.")

    if int(
        fr["continual_override"]["minimum_prior_verified_failures"]
    ) != 3:
        raise RuntimeError(
            "Stage5A minimum failure threshold mismatch."
        )

    now = datetime.now(timezone.utc).isoformat()

    freeze = {
        "experiment": (
            "Stage5 5B-02 final bounded-memory rule freeze"
        ),
        "created_utc": now,
        "status": (
            "FINAL_5B_RULE_FROZEN_BEFORE_PROSPECTIVE_TEST"
        ),
        "source_files": {
            "stage5A_rule_freeze": str(FREEZE_5A),
            "stage5A_rule_freeze_sha256": sha256_file(FREEZE_5A),
            "stage5B01_selection": str(SELECTED_5B),
            "stage5B01_selection_sha256": sha256_file(SELECTED_5B),
        },
        "stage5A_rule_unchanged": {
            "best3_p_offset": -0.20,
            "local_radius": 0.50,
            "minimum_prior_verified_failures": 3,
            "factual_update_after_verification_only": True,
        },
        "bounded_memory_rule": {
            "strategy": "STRATIFIED_ACTION_OUTCOME",
            "memory_budget": 100,
            "strata": [
                "KEEP-success",
                "KEEP-failure",
                "REPLAN-success",
                "REPLAN-failure",
            ],
            "eviction_rule": (
                "After appending a verified factual deployment "
                "record, if memory exceeds 100 records, identify "
                "the currently most represented action-outcome "
                "stratum. Evict the oldest record from that stratum. "
                "If multiple strata tie for largest count, evict "
                "the globally oldest eligible record among the tied "
                "strata. Repeat until memory size is 100."
            ),
        },
        "development_result": {
            "unbounded_stage5A_success": 0.8944444444444445,
            "bounded_100_stratified_success": 0.8944444444444445,
            "loss_vs_unbounded_pp": 0.0,
            "gain_vs_stage4_pp": 6.111111111111111,
            "helpful_vs_stage4": 11,
            "harmful_vs_stage4": 0,
            "development_memory_reduction": (
                "180 records to 100 records"
            ),
        },
        "no_more_tuning_rule": (
            "No change to memory budget, consolidation strategy, "
            "eviction rule, Stage5A observation shift, local radius, "
            "failure threshold, feature set, or update logic after "
            "viewing any 5B prospective outcome."
        ),
    }

    protocol = {
        "experiment": (
            "Stage5 5B final prospective bounded-memory validation"
        ),
        "created_utc": now,
        "status": (
            "PROSPECTIVE_5B_PROTOCOL_PREREGISTERED"
        ),
        "fresh_seed_bases": FINAL_5B_SEEDS,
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
        "primary_comparison": (
            "Frozen Stage5B bounded 100-record stratified memory "
            "versus the exact frozen Stage5A unbounded factual-memory "
            "rule on the same fresh stream."
        ),
        "secondary_comparisons": [
            "Frozen Stage4 shifted baseline",
            "Frozen Stage3 shifted baseline",
            "simulation-only oracle ceiling",
        ],
        "primary_endpoints": [
            "overall bounded-memory success rate",
            "performance loss versus unbounded Stage5A",
            (
                "bounded-memory helpful versus harmful changes "
                "relative to Stage4"
            ),
            "final and maximum deployment memory size",
        ],
        "success_criterion": {
            "max_loss_vs_unbounded_stage5A_pp": 1.0,
            "must_outperform_stage4": True,
            "must_have_zero_harmful_changes_vs_stage4": True,
            "memory_must_never_exceed": 100,
        },
        "integrity_rules": [
            (
                "Episode t decisions may use only deployment "
                "memories retained before t."
            ),
            (
                "The episode's executed action and verified outcome "
                "are appended only after execution."
            ),
            (
                "The unexecuted counterfactual outcome is never used "
                "for online updating."
            ),
            "Consolidation occurs only after verified append.",
            (
                "Full ordered future failure sequence is not a "
                "decision input."
            ),
            (
                "No retuning after prospective outcomes are viewed."
            ),
        ],
        "frozen_rule_reference": str(OUT_FREEZE),
    }

    OUT_FREEZE.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)

    OUT_FREEZE.write_text(
        json.dumps(freeze, indent=2),
        encoding="utf-8",
    )

    OUT_PROTOCOL.write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    summary = {
        "status": "PASS_5B_FINAL_RULE_AND_PROTOCOL_FREEZE",
        "selected_strategy": "STRATIFIED_ACTION_OUTCOME",
        "memory_budget": 100,
        "fresh_seed_bases": FINAL_5B_SEEDS,
        "planned_total_episodes": TOTAL_EPISODES,
        "next_step": (
            "Run the one-shot fresh prospective 5B validation "
            "comparing bounded memory against frozen unbounded Stage5A."
        ),
    }

    OUT_SUMMARY.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("=" * 120)
    print(
        "STAGE 5B-02: FINAL BOUNDED-MEMORY RULE + "
        "PROSPECTIVE PROTOCOL FREEZE"
    )
    print("=" * 120)

    print("5B DEVELOPMENT RESULT ACCEPTED")
    print("  unbounded Stage5A:       89.444%")
    print("  bounded stratified-100:  89.444%")
    print("  loss vs unbounded:       0.00 pp")
    print("  helpful vs Stage4:       11")
    print("  harmful vs Stage4:       0")
    print()

    print("FINAL 5B RULE FROZEN")
    print("  strategy:                 STRATIFIED_ACTION_OUTCOME")
    print("  deployment memory budget: 100")
    print("  Stage5A decision rule:    unchanged")
    print()

    print("FRESH 5B PROSPECTIVE STREAM")
    print("  seeds:", FINAL_5B_SEEDS)
    print("  episodes per seed:", EPISODES_PER_SEED)
    print("  total episodes:", TOTAL_EPISODES)
    print("  checkpoints:", CHECKPOINTS)
    print()

    print("Saved:", OUT_FREEZE)
    print("Saved:", OUT_PROTOCOL)
    print("Saved:", OUT_SUMMARY)
    print()

    print("STATUS: PASS_5B_FINAL_RULE_AND_PROTOCOL_FREEZE")
    print(
        "Do not change the 5B memory rule after viewing "
        "prospective outcomes."
    )


if __name__ == "__main__":
    main()
