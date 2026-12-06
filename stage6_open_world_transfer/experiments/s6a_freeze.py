from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

STAGE6 = Path(r"C:\robot_research\robot_recovery_stage6_open_world_transfer")

REQ = {
    "6A01_protocol": STAGE6 / "config" / "experiment6A01_open_world_transfer_protocol.json",
    "6A02_context": STAGE6 / "config" / "experiment6A02_selected_context_shift.json",
    "6A03_transfer": STAGE6 / "results" / "experiment6A03_transfer_replay_summary.json",
    "6A04_diag": STAGE6 / "results" / "experiment6A04_negative_transfer_summary.json",
    "6A05_diag": STAGE6 / "results" / "experiment6A05_safe_transfer_summary.json",
    "6A06_exec": STAGE6 / "results" / "experiment6A06_executable_safe_transfer_summary.json",
}

OUT_FREEZE = STAGE6 / "config" / "STAGE6A_COMPLETE_FREEZE.json"
OUT_SUMMARY = STAGE6 / "results" / "STAGE6A_COMPLETE_SUMMARY.json"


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

    protocol = json.loads(REQ["6A01_protocol"].read_text(encoding="utf-8"))
    context = json.loads(REQ["6A02_context"].read_text(encoding="utf-8"))
    transfer = json.loads(REQ["6A03_transfer"].read_text(encoding="utf-8"))
    diag = json.loads(REQ["6A04_diag"].read_text(encoding="utf-8"))
    safe_diag = json.loads(REQ["6A05_diag"].read_text(encoding="utf-8"))
    executable = json.loads(REQ["6A06_exec"].read_text(encoding="utf-8"))

    if protocol.get("status") != "STAGE6_OPEN_WORLD_PROTOCOL_PREREGISTERED":
        raise RuntimeError("6A01 protocol status mismatch.")

    selected_context = (context.get("selected_context") or {}).get("context")
    if selected_context != "JAM_FIRST_X3":
        raise RuntimeError(f"Unexpected selected context: {selected_context}")

    if transfer.get("status") != "PASS_STAGE6A03_DEVELOPMENT_TRANSFER_REPLAY":
        raise RuntimeError("6A03 status mismatch.")

    if diag.get("status") != "PASS_STAGE6A04_NEGATIVE_TRANSFER_DIAGNOSTIC":
        raise RuntimeError("6A04 status mismatch.")

    if safe_diag.get("status") != "PASS_STAGE6A05_SAFE_TRANSFER_DIAGNOSTIC":
        raise RuntimeError("6A05 status mismatch.")

    if executable.get("status") != "SAFE_TRANSFER_RULE_DID_NOT_QUALIFY":
        raise RuntimeError("6A06 did not end in the expected non-qualification status.")

    r = transfer["results"]

    freeze = {
        "experiment": "Stage 6A complete freeze",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "STAGE6A_COMPLETE_QUALIFIED_NEGATIVE_TRANSFER",
        "selected_context_shift": "JAM_FIRST_X3",
        "development_evidence": {
            "frozen_stage4_success": r["stage4_replay_success"],
            "cold_start_stage5_success": r["cold_start_success"],
            "direct_transfer_stage5_success": r["transfer_success"],
            "oracle_success": r["oracle_replay_success"],
            "cold_start_gain_vs_stage4_pp": r["cold_gain_vs_stage4_pp"],
            "direct_transfer_gain_vs_cold_pp": r["transfer_gain_vs_cold_pp"],
            "direct_transfer_gap_to_oracle_pp": r["transfer_gap_to_oracle_pp"],
        },
        "negative_transfer_diagnostic": {
            "choice_difference_rate": diag["overall"]["choice_difference_rate"],
            "cold_only_successes": diag["overall"]["cold_only_successes"],
            "transfer_only_successes": diag["overall"]["transfer_only_successes"],
            "localized_failure_sequence": "TRANSIENT_ACTUATOR_JAM -> TRANSIENT_IK_FAILURE -> POST_GRASP_OBJECT_LOSS",
        },
        "safe_transfer_attempt": {
            "diagnostic_rule_appeared_to_qualify": True,
            "fully_executable_rule_qualified": False,
            "final_executable_status": executable["status"],
            "interpretation": (
                "A diagnostic fallback appeared safe, but the fully executable "
                "source-aware mechanism did not outperform or match cold start "
                "without harmful paired outcomes. No transfer rule is selected."
            ),
        },
        "stage6A_conclusions": [
            (
                "The frozen lifelong recovery architecture can adapt strongly "
                "from a cold start under a changed known-failure distribution."
            ),
            (
                "Direct transfer of prior bounded deployment memory does not "
                "provide positive transfer in this context and causes slight "
                "negative transfer."
            ),
            (
                "A fully executable source-gating rule did not eliminate the "
                "negative transfer, so no Stage6A memory-transfer mechanism is frozen."
            ),
        ],
        "frozen_decision": {
            "selected_transfer_rule": "NONE",
            "preferred_initialization_for_future_comparison": "COLD_START_NO_PRIOR_DEPLOYMENT_MEMORY",
            "no_more_stage6A_transfer_tuning": True,
            "final_stage6_prospective_seeds_used": False,
        },
        "claim_limit": (
            "Stage6A supports robust continual adaptation under context shift, "
            "but does not support a claim that prior episodic memory transfers "
            "beneficially across the tested context change."
        ),
        "next_stage": "6B_NOVEL_COMPOSITIONS_OF_KNOWN_FAILURES",
        "source_hashes": {
            name: sha256_file(path) for name, path in REQ.items()
        },
    }

    summary = {
        "status": "STAGE6A_COMPLETE_QUALIFIED_NEGATIVE_TRANSFER",
        "selected_context": "JAM_FIRST_X3",
        "stage4_success": r["stage4_replay_success"],
        "cold_start_stage5_success": r["cold_start_success"],
        "direct_transfer_stage5_success": r["transfer_success"],
        "oracle_success": r["oracle_replay_success"],
        "selected_transfer_rule": "NONE",
        "preferred_future_initialization": "COLD_START_NO_PRIOR_DEPLOYMENT_MEMORY",
        "final_stage6_seeds_used": False,
        "next_stage": "6B",
    }

    OUT_FREEZE.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)

    OUT_FREEZE.write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 126)
    print("STAGE 6A COMPLETE FREEZE")
    print("=" * 126)
    print("Selected context shift:          JAM_FIRST_X3")
    print(f"Frozen Stage4:                   {r['stage4_replay_success']:.3%}")
    print(f"Cold-start Stage5:               {r['cold_start_success']:.3%}")
    print(f"Direct prior-memory transfer:    {r['transfer_success']:.3%}")
    print(f"Oracle:                          {r['oracle_replay_success']:.3%}")
    print()
    print("Direct transfer positive?        NO")
    print("Executable safe-transfer rule?   NO")
    print("Selected transfer rule:          NONE")
    print("Preferred initialization:        COLD_START_NO_PRIOR_DEPLOYMENT_MEMORY")
    print()
    print("FINAL STAGE 6A INTERPRETATION")
    print(
        "Cold-start continual adaptation is robust under the selected context "
        "shift, but prior bounded episodic memory does not transfer beneficially "
        "and can cause slight negative transfer."
    )
    print()
    print("NO FURTHER STAGE 6A TRANSFER TUNING IS PERMITTED.")
    print("Reserved final Stage6 seeds remain untouched.")
    print()
    print("Saved:", OUT_FREEZE)
    print("Saved:", OUT_SUMMARY)
    print()
    print("STATUS: STAGE6A_COMPLETE_QUALIFIED_NEGATIVE_TRANSFER")
    print("Next: Stage 6B — novel compositions of known failures.")


if __name__ == "__main__":
    main()
