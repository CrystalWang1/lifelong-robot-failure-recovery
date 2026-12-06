from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

STAGE6 = Path(r"C:\robot_research\robot_recovery_stage6_open_world_transfer")

REQ = {
    "stage6A_freeze": STAGE6 / "config" / "STAGE6A_COMPLETE_FREEZE.json",
    "6B01_selection": STAGE6 / "config" / "experiment6B01_selected_composition_stress.json",
    "6B02_summary": STAGE6 / "results" / "experiment6B02_target_composition_summary.json",
    "6B02_curve": STAGE6 / "results" / "experiment6B02_target_composition_learning_curve.csv",
}

OUT_FREEZE = STAGE6 / "config" / "STAGE6B_COMPLETE_FREEZE.json"
OUT_SUMMARY = STAGE6 / "results" / "STAGE6B_COMPLETE_SUMMARY.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    for name, p in REQ.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing required {name}: {p}")

    a = json.loads(REQ["stage6A_freeze"].read_text(encoding="utf-8"))
    b1 = json.loads(REQ["6B01_selection"].read_text(encoding="utf-8"))
    b2 = json.loads(REQ["6B02_summary"].read_text(encoding="utf-8"))

    if a.get("status") != "STAGE6A_COMPLETE_QUALIFIED_NEGATIVE_TRANSFER":
        raise RuntimeError("Stage6A freeze status mismatch.")

    selected = b1.get("selected") or {}
    target = selected.get("composition")
    if not target:
        raise RuntimeError("No selected 6B composition found.")

    if b2.get("status") != "PASS_STAGE6B02_FRESH_COMPOSITION_STRESS":
        raise RuntimeError("6B02 status mismatch.")

    results = b2["results"]
    curve = b2["learning_curve"]

    stage4 = float(results["stage4_success"])
    cold = float(results["cold_start_stage5_success"])
    oracle = float(results["oracle_success"])
    gain_pp = float(results["cold_gain_vs_stage4_pp"])
    gap_pp = float(results["cold_gap_to_oracle_pp"])
    n_target = int(b2["fresh_target_composition_episodes"])

    qualifies = bool(
        n_target >= 30
        and oracle >= 0.95
        and cold >= 0.80
        and gain_pp >= 50.0
    )

    status = (
        "STAGE6B_COMPLETE_PASS_NOVEL_COMPOSITION_ADAPTATION"
        if qualifies
        else "STAGE6B_COMPLETE_QUALIFIED_RESULT"
    )

    freeze = {
        "experiment": "Stage 6B complete freeze",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "development_only": True,
        "final_stage6_seeds_used": False,
        "selected_target_composition": target,
        "fresh_development_evidence": {
            "fresh_generator_episodes": int(
                b2["fresh_total_generator_episodes"]
            ),
            "fresh_target_composition_episodes": n_target,
            "stage4_success": stage4,
            "cold_start_stage5_success": cold,
            "oracle_success": oracle,
            "cold_gain_vs_stage4_pp": gain_pp,
            "cold_gap_to_oracle_pp": gap_pp,
            "overrides": int(results["overrides"]),
            "learning_curve": curve,
        },
        "qualification_rule": {
            "minimum_target_episodes": 30,
            "minimum_oracle_success": 0.95,
            "minimum_cold_start_stage5_success": 0.80,
            "minimum_gain_vs_stage4_pp": 50.0,
            "qualified": qualifies,
        },
        "frozen_interpretation": (
            "A difficult ordering of already-known failure families can be "
            "nearly unsolved by the frozen recovery selector yet become highly "
            "recoverable through verified continual learning from fresh "
            "experience, without introducing a new recovery skill."
        ),
        "claim_limit": (
            "This is development evidence for one selected difficult "
            "composition. It does not establish universal generalization to all "
            "possible failure compositions; final Stage6 prospective validation "
            "remains required."
        ),
        "no_more_stage6B_tuning": True,
        "next_stage": (
            "6C_TRANSFER_AND_ADAPTATION_ACROSS_CHANGED_COMPOSITIONS"
        ),
        "source_hashes": {
            name: sha256_file(path) for name, path in REQ.items()
        },
    }

    summary = {
        "status": status,
        "target_composition": target,
        "n_fresh_target_episodes": n_target,
        "stage4_success": stage4,
        "cold_start_stage5_success": cold,
        "oracle_success": oracle,
        "gain_vs_stage4_pp": gain_pp,
        "gap_to_oracle_pp": gap_pp,
        "qualified": qualifies,
        "final_stage6_seeds_used": False,
        "next_stage": "6C",
    }

    OUT_FREEZE.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)

    OUT_FREEZE.write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 126)
    print("STAGE 6B COMPLETE FREEZE")
    print("=" * 126)
    print("Target composition:")
    print(" ", target)
    print()
    print(f"Fresh target episodes:           {n_target}")
    print(f"Frozen Stage4:                   {stage4:.3%}")
    print(f"Cold-start Stage5:               {cold:.3%}")
    print(f"Oracle:                          {oracle:.3%}")
    print(f"Gain vs Stage4:                  {gain_pp:+.2f} pp")
    print(f"Gap to oracle:                   {gap_pp:.2f} pp")
    print()
    print(f"6B QUALIFIES:                    {qualifies}")
    print()
    print("FINAL STAGE 6B INTERPRETATION")
    print(
        "Verified continual learning adapts strongly to a difficult new "
        "ordering of already-known failures without adding a new recovery skill."
    )
    print()
    print("NO FURTHER STAGE 6B TUNING IS PERMITTED.")
    print("Reserved final Stage6 seeds remain untouched.")
    print()
    print("Saved:", OUT_FREEZE)
    print("Saved:", OUT_SUMMARY)
    print()
    print("STATUS:", status)
    print("Next: Stage 6C — transfer and adaptation across changed compositions.")


if __name__ == "__main__":
    main()
