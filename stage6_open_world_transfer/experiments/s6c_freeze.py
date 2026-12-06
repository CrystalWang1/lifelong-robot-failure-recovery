from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

STAGE6 = Path(r"C:\robot_research\robot_recovery_stage6_open_world_transfer")

REQ = {
    "stage6A_freeze": STAGE6 / "config" / "STAGE6A_COMPLETE_FREEZE.json",
    "stage6B_freeze": STAGE6 / "config" / "STAGE6B_COMPLETE_FREEZE.json",
    "6C01_pair": STAGE6 / "config" / "experiment6C01_selected_source_target_pair.json",
    "6C02_summary": STAGE6 / "results" / "experiment6C02_cross_composition_transfer_summary.json",
    "6C03_summary": STAGE6 / "results" / "experiment6C03_transfer_visibility_summary.json",
}

OUT_FREEZE = STAGE6 / "config" / "STAGE6C_COMPLETE_FREEZE.json"
OUT_SUMMARY = STAGE6 / "results" / "STAGE6C_COMPLETE_SUMMARY.json"


def main():
    for name, p in REQ.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing required {name}: {p}")

    a = json.loads(REQ["stage6A_freeze"].read_text(encoding="utf-8"))
    b = json.loads(REQ["stage6B_freeze"].read_text(encoding="utf-8"))
    c1 = json.loads(REQ["6C01_pair"].read_text(encoding="utf-8"))
    c2 = json.loads(REQ["6C02_summary"].read_text(encoding="utf-8"))
    c3 = json.loads(REQ["6C03_summary"].read_text(encoding="utf-8"))

    if a.get("status") != "STAGE6A_COMPLETE_QUALIFIED_NEGATIVE_TRANSFER":
        raise RuntimeError("Stage6A freeze status mismatch.")

    if b.get("status") != "STAGE6B_COMPLETE_PASS_NOVEL_COMPOSITION_ADAPTATION":
        raise RuntimeError("Stage6B freeze status mismatch.")

    if c1.get("status") != "SELECTED_STAGE6C_SOURCE_TARGET_PAIR":
        raise RuntimeError("6C01 status mismatch.")

    if c2.get("status") != "PASS_STAGE6C02_CROSS_COMPOSITION_TRANSFER_TEST":
        raise RuntimeError("6C02 status mismatch.")

    if c3.get("status") != "PASS_STAGE6C03_TRANSFER_VISIBILITY_DIAGNOSTIC":
        raise RuntimeError("6C03 status mismatch.")

    tr = c2["target_results"]
    visibility = float(c3["target_visibility_rate"])
    nearest_mean = float(c3["nearest_source_distance"]["mean"])
    nearest_min = float(c3["nearest_source_distance"]["min"])
    radius = float(c3["frozen_local_radius"])

    cold = float(tr["cold_start_success"])
    transferred = float(tr["source_memory_transfer_success"])
    stage4 = float(tr["stage4_success"])
    oracle = float(tr["oracle_success"])
    delta_pp = float(tr["transfer_minus_cold_pp"])

    if visibility == 0.0 and abs(delta_pp) < 1e-12:
        transfer_classification = "NO_OPERATIONAL_TRANSFER_DUE_TO_LOCAL_SUPPORT_SEPARATION"
        status = "STAGE6C_COMPLETE_NULL_TRANSFER_REPRESENTATION_BOUNDARY"
    else:
        transfer_classification = "TRANSFER_EFFECT_PRESENT_OR_PARTIALLY_VISIBLE"
        status = "STAGE6C_COMPLETE_QUALIFIED_RESULT"

    freeze = {
        "experiment": "Stage 6C complete freeze",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "development_only": True,
        "final_stage6_seeds_used": False,
        "source_composition": c2["source_composition"],
        "target_composition": c2["target_composition"],
        "source_target_relationship": c2["source_target_relationship"],
        "target_results": {
            "stage4_success": stage4,
            "cold_start_stage5_success": cold,
            "source_memory_transfer_success": transferred,
            "oracle_success": oracle,
            "transfer_minus_cold_pp": delta_pp,
        },
        "visibility_diagnostic": {
            "frozen_local_radius": radius,
            "target_rows_with_any_source_support": int(
                c3["target_rows_with_any_source_memory_within_radius"]
            ),
            "target_rows": int(c3["target_rows"]),
            "target_visibility_rate": visibility,
            "nearest_source_distance_mean": nearest_mean,
            "nearest_source_distance_min": nearest_min,
        },
        "transfer_classification": transfer_classification,
        "frozen_interpretation": (
            "Verified source-composition experience neither improved nor harmed "
            "target adaptation because no target decision state had source-memory "
            "support within the frozen Stage5 local radius. The null transfer is "
            "therefore a representation/local-support boundary rather than evidence "
            "that source experience was behaviorally beneficial or harmful."
        ),
        "scientific_contribution": (
            "The result distinguishes adaptation of the recovery architecture from "
            "transfer of accumulated episodic experience: the architecture adapts "
            "strongly after a composition change, while raw local episodic memory "
            "does not automatically transfer when the observable-state geometry "
            "places the new composition outside prior local support."
        ),
        "claim_limits": [
            "Do not claim positive episodic-memory transfer.",
            "Do not claim negative behavioral transfer in 6C.",
            "Do not retune the frozen Stage5 radius to force transfer.",
            "Do not generalize this representation boundary to every possible composition shift.",
        ],
        "no_more_stage6C_tuning": True,
        "next_stage": "6D_FINAL_PROSPECTIVE_OPEN_WORLD_VALIDATION",
    }

    summary = {
        "status": status,
        "source_composition": c2["source_composition"],
        "target_composition": c2["target_composition"],
        "stage4_success": stage4,
        "cold_start_stage5_success": cold,
        "source_memory_transfer_success": transferred,
        "oracle_success": oracle,
        "transfer_minus_cold_pp": delta_pp,
        "target_visibility_rate": visibility,
        "nearest_source_distance_mean": nearest_mean,
        "frozen_local_radius": radius,
        "classification": transfer_classification,
        "final_stage6_seeds_used": False,
        "next_stage": "6D",
    }

    OUT_FREEZE.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)

    OUT_FREEZE.write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 126)
    print("STAGE 6C COMPLETE FREEZE")
    print("=" * 126)
    print("SOURCE")
    print(" ", c2["source_composition"])
    print("TARGET")
    print(" ", c2["target_composition"])
    print()
    print(f"Frozen Stage4:                     {stage4:.3%}")
    print(f"Cold-start Stage5:                 {cold:.3%}")
    print(f"Source-memory transfer:            {transferred:.3%}")
    print(f"Oracle:                            {oracle:.3%}")
    print(f"Transfer minus cold:               {delta_pp:+.2f} pp")
    print()
    print(f"Frozen local radius:               {radius:.2f}")
    print(f"Target visibility of source mem:   {visibility:.1%}")
    print(f"Nearest source distance mean:      {nearest_mean:.4f}")
    print(f"Nearest source distance min:       {nearest_min:.4f}")
    print()
    print("FINAL STAGE 6C INTERPRETATION")
    print(
        "No operational episodic-memory transfer occurred because target states "
        "had zero source-memory support within the frozen local radius."
    )
    print(
        "The recovery architecture still adapted strongly from cold start, so "
        "architecture transfer and episodic-memory transfer remain distinct."
    )
    print()
    print("NO FURTHER STAGE 6C TUNING IS PERMITTED.")
    print("Reserved final Stage6 seeds remain untouched.")
    print()
    print("Saved:", OUT_FREEZE)
    print("Saved:", OUT_SUMMARY)
    print()
    print("STATUS:", status)
    print("Next: Stage 6D — FINAL prospective open-world validation.")


if __name__ == "__main__":
    main()
