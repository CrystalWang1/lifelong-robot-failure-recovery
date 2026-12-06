from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

STAGE1 = Path(r"C:\robot_research\pybullet_failure_recover_mir250_ur5")
STAGE2 = Path(r"C:\robot_research\robot_recovery_stage2_kb_value_search")
STAGE3 = Path(r"C:\robot_research\robot_recovery_stage3_selective_replanning")
STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")
STAGE5 = Path(r"C:\robot_research\robot_recovery_stage5_lifelong_recovery")

REQUIRED = {
    "stage1_final_model":
        STAGE1 / "models" / "open_world_v26_18_four_skill_adaptive_xgb.joblib",
    "stage1_final_backend":
        STAGE1 / "experiments" / "research_v26_18_fourth_skill_post_grasp_object_loss_FIXED.py",

    "stage2_15j":
        STAGE2 / "experiments" / "15J_direct_sequence_outcome_model.py",
    "stage2_15k_v2":
        STAGE2 / "experiments" / "15K_v2_context_preserving_direct_outcome_replanning.py",
    "stage2_15l":
        STAGE2 / "experiments" / "15L_final_multiseed_robustness_validation.py",

    "stage3_gate":
        STAGE3 / "models" / "experiment10A_frozen_compact_gate.joblib",
    "stage3_gate_manifest":
        STAGE3 / "models" / "experiment10A_frozen_compact_gate_manifest.json",

    "stage4_memory":
        STAGE4 / "data" / "episodic_memory.csv",
    "stage4_observable_policy":
        STAGE4 / "models" / "experiment09_frozen_observable_knn5.joblib",
    "stage4_observable_policy_manifest":
        STAGE4 / "models" / "experiment09_frozen_observable_knn5_manifest.json",
    "stage4_final_prospective_summary":
        STAGE4 / "results" / "experiment10_observable_policy_summary.json",
}

OPTIONAL = {
    "stage4_final_paired":
        STAGE4 / "data" / "experiment10_observable_policy_paired.csv",
    "stage4_final_episode_results":
        STAGE4 / "results" / "experiment10_observable_policy_comparison.csv",
    "stage4_process_doc":
        Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory\docs")
        / "Stage4_Research_Process_Code_Data_Record_Oct2026.docx",
}

SUBDIRS = [
    "experiments",
    "src",
    "data",
    "models",
    "results",
    "docs",
    "archive",
    "config",
]

STAGE5_PLAN = {
    "program_name": "Verified Lifelong Robot Recovery",
    "umbrella_question": (
        "Can a robot continually improve recovery during deployment by remembering "
        "verified experience, recognizing when prior experience is insufficient, "
        "selectively requesting external help, and consolidating what it learns?"
    ),
    "substudies": {
        "5A": "Continual episodic memory growth",
        "5B": "Memory consolidation / bounded retention",
        "5C": "Novelty and insufficiency detection",
        "5D": "Selective teacher assistance with verified incorporation",
    },
    "frozen_foundation": (
        "Stage 1 recovery skills + Stage 2 multi-step planning + Stage 3 selective "
        "replanning + Stage 4 observable-only episodic retrieval."
    ),
}

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=" * 100)
    print("STAGE 5 EXPERIMENT 00: FREEZE / PROVENANCE AUDIT")
    print("=" * 100)
    print(f"Stage 5 folder: {STAGE5}")
    print()

    for sub in SUBDIRS:
        (STAGE5 / sub).mkdir(parents=True, exist_ok=True)

    required_records = {}
    missing = []

    for name, path in REQUIRED.items():
        if path.exists():
            required_records[name] = {
                "path": str(path),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
            print(f"OK      {name:36s} {path}")
        else:
            missing.append((name, path))
            print(f"MISSING {name:36s} {path}")

    optional_records = {}
    print()
    print("Optional references:")
    for name, path in OPTIONAL.items():
        if path.exists():
            optional_records[name] = {
                "path": str(path),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
            print(f"OK      {name:36s} {path}")
        else:
            print(f"SKIP    {name:36s} {path}")

    manifest = {
        "experiment": "00",
        "stage": "Stage 5 - Verified Lifelong Robot Recovery",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "stage5_root": str(STAGE5),
        "research_plan": STAGE5_PLAN,
        "required_dependencies": required_records,
        "optional_references": optional_records,
        "missing_required": [
            {"name": name, "path": str(path)} for name, path in missing
        ],
        "status": "FAIL" if missing else "PASS",
        "scientific_freeze_rules": [
            "Do not retrain or retune frozen Stage 1-4 models during Stage 5 baseline construction.",
            "Stage 5 begins from the frozen observable-only Stage 4 policy.",
            "New Stage 5 episodes may be added to Stage 5 memory only after their outcomes are verified.",
            "Future evaluation episodes cannot influence memory, novelty thresholds, consolidation rules, or teacher policy before their decisions are made.",
            "Substudies 5A-5D must retain explicit provenance so improvements can be attributed to memory growth, consolidation, novelty detection, or teacher assistance separately.",
        ],
    }

    out = STAGE5 / "results" / "experiment00_freeze_manifest.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    plan_out = STAGE5 / "docs" / "stage5_research_plan.json"
    plan_out.write_text(json.dumps(STAGE5_PLAN, indent=2), encoding="utf-8")

    print()
    if missing:
        print("STATUS: FAIL")
        print("One or more required frozen dependencies are missing.")
        print("Do not begin Stage 5 experiments until paths are corrected.")
        raise SystemExit(1)

    print("STATUS: PASS")
    print(f"Saved manifest: {out}")
    print(f"Saved research plan: {plan_out}")
    print()
    print("Stage 5 foundation is frozen.")
    print("Next experiment: 5A-01 -- define sequential deployment protocol and")
    print("continual verified-memory update rules without changing the frozen Stage 4 policy.")

if __name__ == "__main__":
    main()
