from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

STAGE6 = Path(r"C:\robot_research\robot_recovery_stage6_open_world_transfer")

REQ = {
    "A": STAGE6 / "config" / "STAGE6A_COMPLETE_FREEZE.json",
    "B": STAGE6 / "config" / "STAGE6B_COMPLETE_FREEZE.json",
    "C": STAGE6 / "config" / "STAGE6C_COMPLETE_FREEZE.json",
    "D_protocol": STAGE6 / "config" / "experiment6D01_final_prospective_protocol.json",
    "D_final": STAGE6 / "results" / "experiment6D02_final_open_world_summary.json",
}

OUT_CFG = STAGE6 / "config" / "STAGE6_COMPLETE_FREEZE.json"
OUT_SUM = STAGE6 / "results" / "STAGE6_COMPLETE_SUMMARY.json"


def main():
    for name, p in REQ.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing required {name}: {p}")

    a = json.loads(REQ["A"].read_text(encoding="utf-8"))
    b = json.loads(REQ["B"].read_text(encoding="utf-8"))
    c = json.loads(REQ["C"].read_text(encoding="utf-8"))
    dp = json.loads(REQ["D_protocol"].read_text(encoding="utf-8"))
    d = json.loads(REQ["D_final"].read_text(encoding="utf-8"))

    if a.get("status") != "STAGE6A_COMPLETE_QUALIFIED_NEGATIVE_TRANSFER":
        raise RuntimeError("Stage6A freeze mismatch.")
    if b.get("status") != "STAGE6B_COMPLETE_PASS_NOVEL_COMPOSITION_ADAPTATION":
        raise RuntimeError("Stage6B freeze mismatch.")
    if c.get("status") != "STAGE6C_COMPLETE_NULL_TRANSFER_REPRESENTATION_BOUNDARY":
        raise RuntimeError("Stage6C freeze mismatch.")
    if dp.get("status") != "STAGE6D01_FINAL_PROTOCOL_FROZEN":
        raise RuntimeError("Stage6D protocol mismatch.")
    if d.get("status") != "PASS_STAGE6D02_FINAL_PROSPECTIVE_OPEN_WORLD":
        raise RuntimeError("Stage6D final status mismatch.")
    if not bool(d.get("all_success_criteria_met")):
        raise RuntimeError("Stage6D did not meet all frozen success criteria.")

    overall = d["overall"]
    phases = d["phase_summary"]

    hard = next(x for x in phases if x["phase"] == "PHASE3_HARD_COMPOSITION")
    general = next(x for x in phases if x["phase"] == "PHASE1_GENERAL")
    jam = next(x for x in phases if x["phase"] == "PHASE2_JAM_SHIFT")

    cfg = {
        "experiment": "Stage 6 complete freeze",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "STAGE6_COMPLETE_FROZEN",
        "stage6A": {
            "status": a["status"],
            "conclusion": (
                "Cold-start continual adaptation remained robust under context shift, "
                "while direct transfer of prior bounded episodic memory was slightly harmful."
            ),
        },
        "stage6B": {
            "status": b["status"],
            "conclusion": (
                "Verified continual learning adapted strongly to a difficult novel ordering "
                "of already-known failure families without adding a new recovery skill."
            ),
        },
        "stage6C": {
            "status": c["status"],
            "conclusion": (
                "No operational episodic-memory transfer occurred across the selected "
                "composition change because target states had zero local support from source memory."
            ),
        },
        "stage6D": {
            "status": d["status"],
            "all_success_criteria_met": True,
            "n_deployment_episodes": int(d["n"]),
            "overall": overall,
            "phase_summary": phases,
            "interpretation": (
                "The fully frozen recovery architecture reached the prospective oracle ceiling "
                "with bounded memory and low-frequency post-failure teacher assistance."
            ),
        },
        "integrated_stage6_claim": (
            "A frozen robot-recovery architecture can remain effective under open-world "
            "distribution and failure-composition shifts by combining verified continual learning, "
            "bounded episodic memory, and selective post-failure assistance. The architecture "
            "generalizes more reliably than raw accumulated episodic memory: prior memory can be "
            "stale, locally unsupported, or neutral, while cold-start verified adaptation remains strong."
        ),
        "important_boundaries": [
            "Do not claim prior episodic memory always transfers positively.",
            "Do not claim generic pre-action novelty detection was solved.",
            "Do not claim every failure is recoverable; Phase 1 oracle was below 100%.",
            "Do not retune Stage6 using the reserved final seeds.",
            "Do not add another Stage6 simulation experiment.",
        ],
        "final_key_results": {
            "frozen_stage4_success": float(overall["stage4_success"]),
            "stage5d_first_success": float(overall["stage5d_first_success"]),
            "stage5d_final_success": float(overall["stage5d_final_success"]),
            "oracle_success": float(overall["oracle_success"]),
            "first_gain_vs_stage4_pp": float(overall["first_gain_vs_stage4_pp"]),
            "final_gain_vs_stage4_pp": float(overall["final_gain_vs_stage4_pp"]),
            "gap_to_oracle_pp": float(overall["gap_to_oracle_pp"]),
            "teacher_call_rate": float(overall["teacher_call_rate"]),
            "teacher_calls": int(overall["teacher_calls"]),
            "successful_teacher_rescues": int(overall["successful_teacher_rescues"]),
            "max_memory_rows": int(overall["max_memory_rows"]),
            "phase1_final": float(general["final_success"]),
            "phase1_oracle": float(general["oracle_success"]),
            "phase2_final": float(jam["final_success"]),
            "phase3_stage4": float(hard["stage4_success"]),
            "phase3_first": float(hard["first_success"]),
            "phase3_final": float(hard["final_success"]),
            "phase3_oracle": float(hard["oracle_success"]),
        },
        "next_stage": (
            "STAGE7_LONG_HORIZON_INTEGRATED_LIFELONG_AUTONOMY_VALIDATION"
        ),
        "no_further_stage6_tuning": True,
    }

    summary = {
        "status": "STAGE6_COMPLETE_FROZEN",
        "stage6A": a["status"],
        "stage6B": b["status"],
        "stage6C": c["status"],
        "stage6D": d["status"],
        "stage6D_all_success_criteria_met": True,
        "overall_final_success": float(overall["stage5d_final_success"]),
        "oracle_success": float(overall["oracle_success"]),
        "teacher_call_rate": float(overall["teacher_call_rate"]),
        "memory_budget": int(overall["max_memory_rows"]),
        "next_stage": "STAGE7",
    }

    OUT_CFG.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUM.parent.mkdir(parents=True, exist_ok=True)
    OUT_CFG.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    OUT_SUM.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 126)
    print("STAGE 6 COMPLETE FREEZE")
    print("=" * 126)
    print("6A: QUALIFIED NEGATIVE EPISODIC-MEMORY TRANSFER")
    print("6B: PASS NOVEL-COMPOSITION ADAPTATION")
    print("6C: NULL OPERATIONAL TRANSFER / REPRESENTATION BOUNDARY")
    print("6D: PASS FINAL PROSPECTIVE OPEN-WORLD VALIDATION")
    print()
    print("FINAL PROSPECTIVE RESULTS")
    print(f"Frozen Stage4:                  {overall['stage4_success']:.3%}")
    print(f"Stage5D first action:           {overall['stage5d_first_success']:.3%}")
    print(f"Stage5D final recovery:         {overall['stage5d_final_success']:.3%}")
    print(f"Oracle:                         {overall['oracle_success']:.3%}")
    print(f"Gap to oracle:                  {overall['gap_to_oracle_pp']:.2f} pp")
    print(f"Teacher call rate:              {overall['teacher_call_rate']:.3%}")
    print(f"Maximum memory rows:            {overall['max_memory_rows']}")
    print()
    print("HARD COMPOSITION")
    print(f"Stage4:                         {hard['stage4_success']:.3%}")
    print(f"Stage5D first action:           {hard['first_success']:.3%}")
    print(f"Stage5D final:                  {hard['final_success']:.3%}")
    print(f"Oracle:                         {hard['oracle_success']:.3%}")
    print()
    print("ALL STAGE 6D PREDECLARED CRITERIA MET: YES")
    print("NO FURTHER STAGE 6 TUNING.")
    print()
    print("Saved:", OUT_CFG)
    print("Saved:", OUT_SUM)
    print()
    print("STATUS: STAGE6_COMPLETE_FROZEN")
    print("Next: Stage 7 — long-horizon integrated lifelong autonomy validation.")


if __name__ == "__main__":
    main()
