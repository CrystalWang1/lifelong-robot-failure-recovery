from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

STAGE1 = Path(r"C:\robot_research\pybullet_failure_recover_mir250_ur5")
STAGE2 = Path(r"C:\robot_research\robot_recovery_stage2_kb_value_search")
STAGE3 = Path(r"C:\robot_research\robot_recovery_stage3_selective_replanning")
STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")

REQUIRED = {
    "stage1_final_model": STAGE1 / "models" / "open_world_v26_18_four_skill_adaptive_xgb.joblib",
    "stage1_final_backend": STAGE1 / "experiments" / "research_v26_18_fourth_skill_post_grasp_object_loss_FIXED.py",
    "stage2_15j": STAGE2 / "experiments" / "15J_direct_sequence_outcome_model.py",
    "stage2_15k_v2": STAGE2 / "experiments" / "15K_v2_context_preserving_direct_outcome_replanning.py",
    "stage2_15l": STAGE2 / "experiments" / "15L_final_multiseed_robustness_validation.py",
    "stage3_gate": STAGE3 / "models" / "experiment10A_frozen_compact_gate.joblib",
    "stage3_gate_manifest": STAGE3 / "models" / "experiment10A_frozen_compact_gate_manifest.json",
}

OPTIONAL = {
    "stage3_id_summary": STAGE3 / "results" / "experiment10B_prospective_summary.json",
    "stage3_ood_summary": STAGE3 / "results" / "experiment14G_true_ood_summary.json",
    "stage3_ood_paired": STAGE3 / "data" / "experiment14G_true_ood_paired_with_gate.csv",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def file_record(path: Path) -> dict:
    return {
        "path": str(path),
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() else None,
        "sha256": sha256(path) if path.exists() and path.is_file() else None,
    }


def main() -> None:
    for sub in ["experiments", "data", "models", "results", "docs", "src", "archive"]:
        (STAGE4 / sub).mkdir(parents=True, exist_ok=True)

    required_records = {k: file_record(v) for k, v in REQUIRED.items()}
    optional_records = {k: file_record(v) for k, v in OPTIONAL.items()}

    missing = [k for k, r in required_records.items() if not r["exists"]]

    manifest = {
        "stage": 4,
        "working_title": "Episodic Memory-Guided Adaptive Robot Recovery",
        "research_question": (
            "Can verified episodic recovery experience improve future KEEP-vs-REPLAN "
            "decisions under distribution shift without retraining the frozen Stage 1-3 models?"
        ),
        "created_at_local": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version,
        "platform": platform.platform(),
        "repositories": {
            "stage1": str(STAGE1),
            "stage2": str(STAGE2),
            "stage3": str(STAGE3),
            "stage4": str(STAGE4),
        },
        "frozen_required_artifacts": required_records,
        "optional_provenance_artifacts": optional_records,
        "rules": [
            "Do not modify Stage 1, Stage 2, or Stage 3 repositories.",
            "Do not retrain the Stage 3 frozen gate using Stage 3 prospective or OOD test outcomes.",
            "Stage 4 may add episodic memory as a separate decision layer.",
            "All Stage 4 experiments must write only inside the Stage 4 repository.",
            "Any future Stage 4 test set must be frozen before it is used for model or retrieval tuning.",
        ],
        "status": "PASS" if not missing else "FAIL",
        "missing_required": missing,
    }

    out = STAGE4 / "results" / "experiment00_freeze_manifest.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("=" * 88)
    print("STAGE 4 EXPERIMENT 00: FREEZE / PROVENANCE AUDIT")
    print("=" * 88)
    print(f"Stage 4 folder: {STAGE4}")
    print()

    for name, rec in required_records.items():
        mark = "OK" if rec["exists"] else "MISSING"
        print(f"{mark:7s} {name:26s} {rec['path']}")

    print()
    print(f"STATUS: {manifest['status']}")
    print(f"Saved manifest: {out}")

    if missing:
        print("\nMissing required artifacts:")
        for m in missing:
            print(" -", m)
        print("\nDo not start Experiment 01 until these paths are corrected.")
        raise SystemExit(1)

    print("\nFreeze audit passed.")
    print("Next experiment: build the Stage 4 episodic-memory record schema and a no-memory baseline.")


if __name__ == "__main__":
    main()
