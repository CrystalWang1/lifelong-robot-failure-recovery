from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")
STAGE5 = Path(r"C:\robot_research\robot_recovery_stage5_lifelong_recovery")

STAGE4_MEMORY = STAGE4 / "data" / "episodic_memory.csv"
STAGE4_MODEL = STAGE4 / "models" / "experiment09_frozen_observable_knn5.joblib"
STAGE4_MANIFEST = STAGE4 / "models" / "experiment09_frozen_observable_knn5_manifest.json"

BOOTSTRAP_COPY = STAGE5 / "data" / "stage5_bootstrap_memory.csv"
CONTINUAL_MEMORY = STAGE5 / "data" / "stage5_continual_memory.csv"
SCHEMA_PATH = STAGE5 / "docs" / "stage5_continual_memory_schema.json"
PROTOCOL_PATH = STAGE5 / "config" / "experiment5A01_sequential_deployment_protocol.json"
SUMMARY_PATH = STAGE5 / "results" / "experiment5A01_protocol_summary.json"

FEATURES = [
    "best3_p",
    "last_action_changed_state",
    "state_change_magnitude",
    "ik_failed",
    "estimated_shift_m_filled",
]

# Fresh Stage 5 seeds are preregistered here but not run in this experiment.
FRESH_STAGE5_SEED_BASES = [
    4030027, 4130027, 4230027, 4330027, 4430027,
    4530027, 4630027, 4730027, 4830027, 4930027,
]

CHECKPOINTS = [0, 10, 25, 50, 100, 200, 300, 450, 600]

STAGE5_FIELDS = [
    "memory_id",
    "source_stage",
    "source_experiment",
    "episode_order",
    "seed_base",
    "seed",
    "trial",
    "environment_regime",

    "best3_p",
    "last_action_changed_state",
    "state_change_magnitude",
    "ik_failed",
    "estimated_shift_m_filled",

    "decision_label",
    "label_source",
    "executed_decision",
    "verified_outcome",

    "keep_success_if_paired",
    "replan_success_if_paired",

    "memory_weight",
    "memory_eligible",
    "added_after_verification",
    "notes",
]

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    for sub in ["data", "docs", "config", "results", "archive"]:
        (STAGE5 / sub).mkdir(parents=True, exist_ok=True)

    for p in [STAGE4_MEMORY, STAGE4_MODEL, STAGE4_MANIFEST]:
        if not p.exists():
            raise FileNotFoundError(p)

    s4 = pd.read_csv(STAGE4_MEMORY)
    if len(s4) != 300:
        raise RuntimeError(f"Expected 300 Stage 4 bootstrap memories, found {len(s4)}.")

    if not set(FEATURES).issubset(s4.columns):
        raise RuntimeError("Stage 4 memory is missing one or more frozen observable features.")

    # Preserve a byte-identical bootstrap copy for provenance.
    shutil.copy2(STAGE4_MEMORY, BOOTSTRAP_COPY)

    # Create the Stage 5 continual-memory store from the Stage 4 decision-critical memories.
    critical = s4[s4["oracle_meta_decision"].isin(["KEEP", "REPLAN"])].copy()
    if len(critical) != 112:
        raise RuntimeError(f"Expected 112 decision-critical Stage 4 memories, found {len(critical)}.")

    rows = []
    for i, r in critical.reset_index(drop=True).iterrows():
        rows.append({
            "memory_id": f"S4_BOOT_{i:04d}",
            "source_stage": "Stage4",
            "source_experiment": "historical_stage3_14G_bootstrap",
            "episode_order": "",
            "seed_base": "",
            "seed": r.get("seed", ""),
            "trial": r.get("run_index", ""),
            "environment_regime": r.get("environment_regime", ""),

            "best3_p": r["best3_p"],
            "last_action_changed_state": r["last_action_changed_state"],
            "state_change_magnitude": r["state_change_magnitude"],
            "ik_failed": r["ik_failed"],
            "estimated_shift_m_filled": r["estimated_shift_m_filled"],

            "decision_label": r["oracle_meta_decision"],
            "label_source": "historical_paired_oracle",
            "executed_decision": r.get("executed_meta_decision", ""),
            "verified_outcome": r.get("final_success", ""),

            "keep_success_if_paired": r.get("keep_success_if_paired", ""),
            "replan_success_if_paired": r.get("replan_success_if_paired", ""),

            "memory_weight": 1.0,
            "memory_eligible": 1,
            "added_after_verification": 1,
            "notes": (
                "Frozen Stage 4 bootstrap memory. Immutable provenance; "
                "not a Stage 5 deployment episode."
            ),
        })

    mem5 = pd.DataFrame(rows, columns=STAGE5_FIELDS)
    mem5.to_csv(CONTINUAL_MEMORY, index=False, encoding="utf-8-sig")

    schema = {
        "unit": "one retrieval-eligible recovery-decision memory",
        "features": FEATURES,
        "fields": {
            "decision_label": (
                "KEEP or REPLAN evidence used by retrieval. Historical bootstrap labels come "
                "from verified paired outcomes. New Stage 5 labels depend on the update rule."
            ),
            "label_source": (
                "Provenance of the decision label, e.g. historical_paired_oracle, "
                "prospective_paired_oracle, factual_success, or factual_failure_inversion."
            ),
            "verified_outcome": "Observed success/failure of the actually executed decision.",
            "memory_weight": "Retrieval evidence weight; default 1.0 unless a later experiment freezes another rule.",
            "memory_eligible": "1 only after the episode outcome is verified.",
            "added_after_verification": "Must equal 1 for every prospective Stage 5 memory.",
        },
    }
    SCHEMA_PATH.write_text(json.dumps(schema, indent=2), encoding="utf-8")

    protocol = {
        "experiment": "5A-01",
        "title": "Sequential deployment protocol for continual verified episodic memory",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "research_question": (
            "Does recovery improve over deployment time as verified episodic experience accumulates, "
            "without retraining the frozen Stage 1-4 recovery models?"
        ),
        "frozen_foundation": {
            "stage4_policy_path": str(STAGE4_MODEL),
            "stage4_policy_sha256": sha256_file(STAGE4_MODEL),
            "stage4_manifest_path": str(STAGE4_MANIFEST),
            "stage4_manifest_sha256": sha256_file(STAGE4_MANIFEST),
            "stage4_memory_sha256": sha256_file(STAGE4_MEMORY),
        },
        "bootstrap": {
            "stage4_total_rows": int(len(s4)),
            "stage4_decision_critical_rows_used_for_retrieval": int(len(critical)),
            "bootstrap_copy": str(BOOTSTRAP_COPY),
            "continual_memory_initial_rows": int(len(mem5)),
        },
        "observable_features": FEATURES,
        "frozen_initial_retrieval": {
            "method": "inverse-distance weighted kNN",
            "k": 5,
            "base_policy": "frozen Stage 3 gate",
            "tie_behavior": "fallback to frozen Stage 3 gate",
        },
        "sequential_rule": [
            "Process deployment episodes strictly in chronological order.",
            "For episode t, retrieve only from memories available before episode t.",
            "Choose KEEP/REPLAN using the currently frozen Stage 5 policy for that experiment.",
            "Execute the selected recovery decision.",
            "Verify the final outcome.",
            "Only after verification may episode t be appended to memory.",
            "Episode t can never influence its own decision.",
            "Future episodes can never influence earlier decisions.",
        ],
        "two_update_modes_to_compare": {
            "paired_oracle_upper_bound": (
                "Simulation-only upper bound: when both KEEP and REPLAN paired outcomes are available, "
                "append the verified better decision as the memory label."
            ),
            "factual_only_deployment_realistic": (
                "Hardware-compatible mode: use only the executed decision and its verified outcome. "
                "Successful executed decisions provide positive evidence for that decision; failed "
                "executed decisions may provide negative/inversion evidence only under a separately "
                "frozen rule developed before final testing."
            ),
        },
        "primary_stage5_mode": "factual_only_deployment_realistic",
        "paired_oracle_role": "diagnostic upper bound only",
        "fresh_stage5_seed_bases_preregistered": FRESH_STAGE5_SEED_BASES,
        "planned_total_episodes": 600,
        "learning_curve_checkpoints": CHECKPOINTS,
        "primary_outcomes": [
            "cumulative recovery success",
            "rolling recovery success",
            "gain over frozen Stage 4 fixed-memory policy",
            "memory size",
            "decision-change rate",
            "helpful vs harmful changes",
        ],
        "safeguards": [
            "No Stage 1-4 retraining or threshold tuning.",
            "Stage 4 Experiment 10 prospective outcomes are not added to Stage 5 memory.",
            "Fresh Stage 5 episodes are not used to tune final evaluation after outcomes are seen.",
            "Full future failure sequence is not available to retrieval.",
            "All prospective memory additions occur only after verified outcome.",
        ],
        "status": "FROZEN_PROTOCOL",
    }
    PROTOCOL_PATH.write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    summary = {
        "experiment": "5A-01",
        "bootstrap_rows": len(mem5),
        "bootstrap_memory_path": str(CONTINUAL_MEMORY),
        "fresh_seed_bases": FRESH_STAGE5_SEED_BASES,
        "planned_total_episodes": 600,
        "checkpoints": CHECKPOINTS,
        "status": "PASS_PROTOCOL_FROZEN",
        "next_experiment": (
            "5A-02: develop and validate the factual-only memory-update rule using a development "
            "stream while keeping the final Stage 5 prospective stream untouched."
        ),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 104)
    print("STAGE 5A EXPERIMENT 01: SEQUENTIAL DEPLOYMENT PROTOCOL")
    print("=" * 104)
    print(f"Stage 4 total memory rows:             {len(s4)}")
    print(f"Decision-critical bootstrap rows:      {len(critical)}")
    print(f"Stage 5 continual-memory initial rows: {len(mem5)}")
    print()
    print("Observable retrieval features:")
    for f in FEATURES:
        print("  ", f)
    print()
    print("Fresh Stage 5 seed bases preregistered:")
    print(" ", FRESH_STAGE5_SEED_BASES)
    print(f"Planned deployment episodes: {600}")
    print("Learning-curve checkpoints:", CHECKPOINTS)
    print()
    print("PRIMARY UPDATE MODE:")
    print("  factual-only / deployment-realistic")
    print("UPPER-BOUND DIAGNOSTIC:")
    print("  paired-oracle / simulation-only")
    print()
    print("Sequential safety rule:")
    print("  decide -> execute -> verify -> THEN append to memory")
    print()
    print("Continual memory:", CONTINUAL_MEMORY)
    print("Protocol:", PROTOCOL_PATH)
    print("Schema:", SCHEMA_PATH)
    print("Summary:", SUMMARY_PATH)
    print()
    print("STATUS: PASS_PROTOCOL_FROZEN")
    print()
    print("Next: 5A-02 -- develop the factual-only memory-update rule without")
    print("touching the final Stage 5 prospective evaluation stream.")

if __name__ == "__main__":
    main()
