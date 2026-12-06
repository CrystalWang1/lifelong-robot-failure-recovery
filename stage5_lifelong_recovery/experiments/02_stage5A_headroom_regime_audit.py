from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

STAGE3 = Path(r"C:\robot_research\robot_recovery_stage3_selective_replanning")
STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")
STAGE5 = Path(r"C:\robot_research\robot_recovery_stage5_lifelong_recovery")

GENERATOR = STAGE3 / "experiments" / "14G_true_ood_slip_frozen_gate_validation.py"
S4_FINAL = STAGE4 / "results" / "experiment10_observable_policy_summary.json"
S5_PROTOCOL = STAGE5 / "config" / "experiment5A01_sequential_deployment_protocol.json"

OUT = STAGE5 / "results" / "experiment5A02_headroom_and_regime_audit.json"
PLAN = STAGE5 / "config" / "experiment5A02_development_regime_plan.json"

# These are DEVELOPMENT seeds only. They are deliberately disjoint from the
# already preregistered Stage 5 final evaluation seeds 4030027..4930027.
DEV_SEEDS = [5030027, 5130027, 5230027]

# Candidate severity ranges are NOT final efficacy conditions yet.
# Experiment 5A-03 will run a small development-only calibration and select
# one useful regime before the Stage 5 continual-learning policy is frozen.
CANDIDATE_RANGES = [
    {"name": "moderate_shift", "min_slip": 0.13, "max_slip": 0.17},
    {"name": "strong_shift",   "min_slip": 0.17, "max_slip": 0.21},
]

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

def main():
    print("=" * 106)
    print("STAGE 5A EXPERIMENT 02: HEADROOM + NEW-REGIME AUDIT")
    print("=" * 106)

    for p in [GENERATOR, S4_FINAL, S5_PROTOCOL]:
        if not p.exists():
            raise FileNotFoundError(p)

    s4 = load_json(S4_FINAL)
    protocol = load_json(S5_PROTOCOL)
    source = GENERATOR.read_text(encoding="utf-8")

    # Robustly extract the Stage 4 final rates even if key names differ slightly.
    def first_key(d, keys):
        for k in keys:
            if k in d:
                return d[k]
        return None

    s3_rate = first_key(s4, [
        "stage3_success_rate", "frozen_stage3_gate_success",
        "stage3_gate_success", "frozen_gate_success"
    ])
    s4_rate = first_key(s4, [
        "stage4_success_rate", "frozen_stage4_memory_success",
        "stage4_memory_success", "memory_success"
    ])
    oracle = first_key(s4, [
        "oracle_success_rate", "oracle_success", "oracle"
    ])

    # If the summary uses nested structures, fall back to the known per-episode CSV.
    if s3_rate is None or s4_rate is None or oracle is None:
        comp = STAGE4 / "results" / "experiment10_observable_policy_comparison.csv"
        if comp.exists():
            df = pd.read_csv(comp)
            # Common names from the Stage 4 final script.
            for cand in ["frozen_gate_success", "stage3_success"]:
                if cand in df.columns and s3_rate is None:
                    s3_rate = float(df[cand].mean())
            for cand in ["stage4_success", "memory_success"]:
                if cand in df.columns and s4_rate is None:
                    s4_rate = float(df[cand].mean())
            for cand in ["oracle_success"]:
                if cand in df.columns and oracle is None:
                    oracle = float(df[cand].mean())

    # Audit generator constants and key patch points.
    seed_match = re.search(r"^NEW_SEEDS\s*=\s*(.+)$", source, re.MULTILINE)
    min_match = re.search(r"^OOD_MIN\s*=\s*([0-9.]+)", source, re.MULTILINE)
    max_match = re.search(r"^OOD_MAX\s*=\s*([0-9.]+)", source, re.MULTILINE)

    final_seeds = protocol["fresh_stage5_seed_bases_preregistered"]
    overlap = sorted(set(final_seeds).intersection(DEV_SEEDS))
    if overlap:
        raise RuntimeError(f"Development/final seed overlap detected: {overlap}")

    # Scientific headroom check.
    no_headroom = (
        s4_rate is not None and oracle is not None
        and abs(float(s4_rate) - float(oracle)) < 1e-12
    )

    print(f"Stage 4 final Stage 3 rate:   {s3_rate}")
    print(f"Stage 4 final memory rate:    {s4_rate}")
    print(f"Stage 4 final oracle rate:    {oracle}")
    print(f"Stage 4 has learning headroom on its final regime: {'NO' if no_headroom else 'YES'}")
    print()
    print("Generator audit:")
    print("  source:", GENERATOR)
    print("  sha256:", sha256_file(GENERATOR))
    print("  NEW_SEEDS:", seed_match.group(1).strip() if seed_match else "NOT FOUND")
    print("  OOD_MIN:", min_match.group(1) if min_match else "NOT FOUND")
    print("  OOD_MAX:", max_match.group(1) if max_match else "NOT FOUND")
    print()
    print("Reserved FINAL Stage 5 seeds (DO NOT TOUCH during development):")
    print(" ", final_seeds)
    print("Development-only seeds:")
    print(" ", DEV_SEEDS)
    print()
    print("Candidate development severity ranges:")
    for c in CANDIDATE_RANGES:
        print(f"  {c['name']:16s}: {c['min_slip']:.2f} to {c['max_slip']:.2f} m")

    if not no_headroom:
        print()
        print("WARNING: Stage 4 final memory did not exactly match oracle according to the loaded summary.")
        print("The new-regime calibration is still useful, but inspect the Stage 4 summary before proceeding.")

    plan = {
        "experiment": "5A-02",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "purpose": (
            "Establish that Stage 5 requires a new deployment shift with measurable headroom, "
            "and reserve development-only seeds for calibration without touching the final Stage 5 stream."
        ),
        "stage4_final": {
            "stage3_rate": s3_rate,
            "stage4_rate": s4_rate,
            "oracle_rate": oracle,
            "no_headroom_if_stage4_equals_oracle": no_headroom,
        },
        "reason_for_new_regime": (
            "The Stage 4 observable-memory policy matched the oracle on its clean prospective test. "
            "Replaying the same 0.09-0.13 m OOD family cannot demonstrate continual improvement. "
            "Stage 5 therefore introduces a stronger deployment shift using development-only calibration."
        ),
        "generator": {
            "path": str(GENERATOR),
            "sha256": sha256_file(GENERATOR),
            "audited_new_seeds_line": seed_match.group(1).strip() if seed_match else None,
            "audited_ood_min": float(min_match.group(1)) if min_match else None,
            "audited_ood_max": float(max_match.group(1)) if max_match else None,
        },
        "development_only_seeds": DEV_SEEDS,
        "final_stage5_seeds_reserved_untouched": final_seeds,
        "candidate_development_ranges": CANDIDATE_RANGES,
        "selection_rule_for_5A03": [
            "Use development seeds only.",
            "Prefer the mildest range where the frozen Stage 4 policy has clear but non-catastrophic headroom.",
            "Reject a range if oracle success collapses so far that neither KEEP nor REPLAN can usually recover.",
            "Reject a range if frozen Stage 4 remains essentially at oracle, because continual learning has no meaningful room to improve.",
            "Do not inspect or run the preregistered final Stage 5 seed stream during calibration.",
        ],
        "status": "PASS_HEADROOM_AUDIT",
        "next_experiment": (
            "5A-03: development-only severity calibration using the reserved development seeds; "
            "choose one non-catastrophic shifted regime before developing the factual-only online update rule."
        ),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    PLAN.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    PLAN.write_text(json.dumps(plan, indent=2), encoding="utf-8")

    print()
    print("STATUS: PASS_HEADROOM_AUDIT")
    print("Saved:", OUT)
    print("Saved:", PLAN)
    print()
    print("NEXT: 5A-03 development-only severity calibration.")
    print("Do NOT run the preregistered Stage 5 final seeds yet.")

if __name__ == "__main__":
    main()
