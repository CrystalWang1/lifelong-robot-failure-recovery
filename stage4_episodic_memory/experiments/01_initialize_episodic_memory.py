from __future__ import annotations

import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib

STAGE3 = Path(r"C:\robot_research\robot_recovery_stage3_selective_replanning")
STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")

GATE_PATH = STAGE3 / "models" / "experiment10A_frozen_compact_gate.joblib"
GATE_MANIFEST_PATH = STAGE3 / "models" / "experiment10A_frozen_compact_gate_manifest.json"

MEMORY_PATH = STAGE4 / "data" / "episodic_memory.csv"
SCHEMA_PATH = STAGE4 / "docs" / "episodic_memory_schema.json"
SUMMARY_PATH = STAGE4 / "results" / "experiment01_memory_schema_nomemory_baseline.json"

# One row = one COMPLETE verified recovery episode.
MEMORY_FIELDS = [
    # Identity / provenance
    "episode_id",
    "seed",
    "run_index",
    "timestamp",
    "source_split",                  # e.g., stage4_dev, stage4_validation, stage4_test
    "environment_regime",            # ID / OOD / future named regime

    # Failure context
    "failure_1",
    "failure_2",
    "failure_3",
    "failure_sequence",

    # Original Stage 2 plan
    "initial_action_1",
    "initial_action_2",
    "initial_action_3",
    "initial_plan",
    "initial_plan_confidence",

    # Verified post-Step-1 Stage 3 decision state
    "best3_p",
    "last_action_changed_state",
    "state_change_magnitude",
    "ik_failed",
    "estimated_shift_m_filled",

    # Frozen Stage 3 decision
    "stage3_gate_probability_replan",
    "stage3_gate_decision",          # KEEP / REPLAN

    # What was actually executed
    "executed_meta_decision",        # KEEP / REPLAN
    "final_success",                 # 0 / 1
    "recovery_steps_executed",
    "replans_used",

    # Optional paired/counterfactual information.
    # In simulation this may be available from paired execution.
    # In hardware it may be NA unless deliberately rerun.
    "keep_success_if_paired",
    "replan_success_if_paired",
    "oracle_meta_decision",          # KEEP / REPLAN / EQUIVALENT / UNKNOWN

    # Retrieval bookkeeping added by Stage 4
    "memory_eligible",               # 1 only after final outcome has been verified
    "notes",
]

SCHEMA_DESCRIPTION = {
    "unit_of_memory": "one complete verified recovery episode",
    "research_role": (
        "Persistent episodic evidence that can be retrieved later to inform KEEP-vs-REPLAN "
        "without retraining the frozen Stage 1-3 models."
    ),
    "critical_rule": (
        "An episode becomes retrieval-eligible only after its final recovery outcome is verified. "
        "Future test episodes must never be inserted into memory before their own decision is made."
    ),
    "fields": {
        "episode_id": "Unique Stage 4 episode identifier.",
        "seed": "Simulation seed.",
        "source_split": "Development/validation/test split; prevents leakage.",
        "environment_regime": "Distribution/regime label used only for analysis unless explicitly permitted.",
        "failure_sequence": "Ordered failure sequence, not an unordered set.",
        "initial_plan": "Frozen Stage 2 initial multi-step recovery plan.",
        "initial_plan_confidence": "Frozen Stage 2 confidence before Step 1.",
        "best3_p": "Frozen Stage 3 plan-confidence feature.",
        "last_action_changed_state": "Frozen Stage 3 post-Step-1 feature.",
        "state_change_magnitude": "Frozen Stage 3 post-Step-1 feature.",
        "ik_failed": "Frozen Stage 3 post-Step-1 feature.",
        "estimated_shift_m_filled": "Frozen Stage 3 post-Step-1 feature.",
        "stage3_gate_probability_replan": "Probability produced by the frozen Stage 3 gate.",
        "stage3_gate_decision": "KEEP or REPLAN from the frozen Stage 3 gate.",
        "executed_meta_decision": "The decision actually executed in this episode.",
        "final_success": "Verified final recovery outcome.",
        "keep_success_if_paired": "Optional paired KEEP outcome in simulation.",
        "replan_success_if_paired": "Optional paired REPLAN outcome in simulation.",
        "oracle_meta_decision": "Best meta-decision when paired outcomes are known.",
        "memory_eligible": "1 only after outcome verification; otherwise 0.",
    },
}

def ensure_dirs():
    for sub in ["data", "models", "results", "docs", "experiments", "src", "archive"]:
        (STAGE4 / sub).mkdir(parents=True, exist_ok=True)

def init_memory_csv():
    if MEMORY_PATH.exists():
        # Do not overwrite an existing memory store.
        with MEMORY_PATH.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            header = next(reader, [])
        if header != MEMORY_FIELDS:
            raise RuntimeError(
                "Existing episodic_memory.csv has a different schema.\n"
                "Do NOT overwrite it. Inspect it manually before continuing."
            )
        return "EXISTS_AND_MATCHES"

    with MEMORY_PATH.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=MEMORY_FIELDS)
        writer.writeheader()
    return "CREATED_EMPTY"

def main():
    ensure_dirs()

    if not GATE_PATH.exists():
        raise FileNotFoundError(f"Frozen Stage 3 gate missing: {GATE_PATH}")
    if not GATE_MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Frozen Stage 3 gate manifest missing: {GATE_MANIFEST_PATH}")

    # Load only to prove the frozen object is readable in the current environment.
    gate = joblib.load(GATE_PATH)
    gate_manifest = json.loads(GATE_MANIFEST_PATH.read_text(encoding="utf-8"))

    memory_status = init_memory_csv()
    SCHEMA_PATH.write_text(json.dumps(SCHEMA_DESCRIPTION, indent=2), encoding="utf-8")

    # No-memory policy is DEFINED, not refit:
    # it is exactly the frozen Stage 3 gate.
    no_memory_policy = {
        "name": "Frozen Stage 3 gate",
        "uses_episodic_memory": False,
        "retrained": False,
        "threshold_retuned": False,
        "frozen_gate_path": str(GATE_PATH),
        "definition": (
            "At the post-Step-1 decision point, use the frozen Stage 3 gate exactly as previously "
            "specified. Do not retrieve episodic memory and do not alter the Stage 3 probability "
            "or threshold."
        ),
        "stage3_reference_metrics_not_for_tuning": {
            "prospective_ID_success": 0.9833,
            "true_OOD_success": 0.8800,
        },
    }

    summary = {
        "experiment": "01",
        "title": "Initialize episodic-memory schema and define no-memory baseline",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version,
        "stage3_gate_loaded": True,
        "stage3_gate_class": gate.__class__.__name__,
        "stage3_manifest_loaded": True,
        "memory_csv": str(MEMORY_PATH),
        "memory_status": memory_status,
        "memory_rows": 0 if memory_status == "CREATED_EMPTY" else "existing_store_not_counted_here",
        "schema_json": str(SCHEMA_PATH),
        "n_fields": len(MEMORY_FIELDS),
        "no_memory_baseline": no_memory_policy,
        "scientific_safeguards": [
            "Stage 1-3 remain frozen.",
            "Stage 3 prospective ID and OOD outcomes are reference results only and are not used to tune Stage 4.",
            "The episodic memory starts empty for the new Stage 4 research stream.",
            "An episode can enter memory only after its outcome is verified.",
            "A test episode cannot retrieve itself or any future episode.",
            "Experiment 01 makes no Stage 4 efficacy claim."
        ],
        "status": "PASS",
        "next_experiment": (
            "Experiment 02: generate a fresh sequential Stage 4 development stream and append "
            "verified episodes to memory only after each episode is completed."
        ),
    }

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 92)
    print("STAGE 4 EXPERIMENT 01: EPISODIC MEMORY SCHEMA + NO-MEMORY BASELINE")
    print("=" * 92)
    print(f"Frozen Stage 3 gate loaded: {gate.__class__.__name__}")
    print(f"Memory store: {MEMORY_PATH}")
    print(f"Memory status: {memory_status}")
    print(f"Schema fields: {len(MEMORY_FIELDS)}")
    print(f"Schema document: {SCHEMA_PATH}")
    print(f"Summary: {SUMMARY_PATH}")
    print()
    print("NO-MEMORY BASELINE:")
    print("  Frozen Stage 3 gate, unchanged")
    print("  No retrieval")
    print("  No retraining")
    print("  No threshold tuning")
    print()
    print("STATUS: PASS")
    print()
    print("Next: Experiment 02 - generate fresh sequential Stage 4 development episodes.")
    print("Important: each episode enters memory ONLY AFTER its verified final outcome.")

if __name__ == "__main__":
    main()
