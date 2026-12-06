#!/usr/bin/env python
"""
Stage 3 Experiment 14 — Frozen-Gate OOD Slip-Severity Stress Test
================================================================

OOD manipulation (fixed BEFORE outcomes are viewed)
---------------------------------------------------
The in-distribution POST_GRASP_OBJECT_LOSS range is:
    min_slip = 0.04 m
    max_slip = 0.08 m

Experiment 14 changes ONLY that physical severity range to:
    min_slip = 0.09 m
    max_slip = 0.13 m

This is a non-overlapping OOD range with the same 0.04 m width.
All Stage 2 planners and the frozen Stage 3 gate remain unchanged.

The POST_PLAN_TARGET_DISPLACEMENT regime is not altered, providing a useful
within-benchmark unstressed comparison.

Implementation
--------------
This script reuses the already validated Experiment 10B prospective machinery,
but:
1. uses fresh seed bases;
2. writes to Experiment 14-specific outputs;
3. patches ONLY the private cloned 07_live_compound_execution.py so that
   sample_post_grasp_loss receives min_slip=0.09 and max_slip=0.13.

Original Stage 1, Stage 2, and frozen Stage 3 files are not modified.

Run
---
python experiments\\14_ood_slip_severity_frozen_gate.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


THIS_FILE = Path(__file__).resolve()
ROOT = THIS_FILE.parents[1]
EXPERIMENTS = ROOT / "experiments"

BASE_10B = EXPERIMENTS / "10B_prospective_frozen_gate_validation.py"

OOD_MIN_SLIP = 0.09
OOD_MAX_SLIP = 0.13

# Fresh seeds, fixed before viewing OOD outcomes.
OOD_SEED_BASES = [
    1830027,
    1930027,
    2030027,
    2130027,
    2230027,
]


def load_base():
    if not BASE_10B.is_file():
        raise FileNotFoundError(
            f"Required validated Experiment 10B script not found: {BASE_10B}"
        )
    spec = importlib.util.spec_from_file_location("stage3_exp10b_base", BASE_10B)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def patch_ood_slip(clone_07: Path):
    text = clone_07.read_text(encoding="utf-8", errors="ignore")

    needle = "dropped_cell, shift_m = mod.sample_post_grasp_loss("
    pos = text.find(needle)
    if pos < 0:
        raise RuntimeError(
            "Could not find sample_post_grasp_loss call in private cloned 07. "
            "OOD run aborted before outcomes."
        )

    line_start = text.rfind("\n", 0, pos) + 1
    indent = text[line_start:pos]
    if indent.strip():
        raise RuntimeError("Unexpected indentation parsing at slip injection site.")

    insertion = (
        f"{indent}# STAGE3 EXP14 OOD: frozen before outcomes\n"
        f"{indent}args.min_slip = {OOD_MIN_SLIP:.2f}\n"
        f"{indent}args.max_slip = {OOD_MAX_SLIP:.2f}\n"
    )

    patched = text[:line_start] + insertion + text[line_start:]

    # Safety checks.
    if patched.count("STAGE3 EXP14 OOD: frozen before outcomes") != 1:
        raise RuntimeError("OOD patch count is not exactly one.")
    if f"args.min_slip = {OOD_MIN_SLIP:.2f}" not in patched:
        raise RuntimeError("min_slip patch verification failed.")
    if f"args.max_slip = {OOD_MAX_SLIP:.2f}" not in patched:
        raise RuntimeError("max_slip patch verification failed.")

    clone_07.write_text(patched, encoding="utf-8")


def main():
    base = load_base()

    # Redirect all Experiment 10B machinery to Experiment 14-specific paths.
    base.NEW_SEED_BASES = list(OOD_SEED_BASES)
    base.CLONE_ROOT = ROOT / "_stage2_ood_slip_clone"

    base.JSONL_PATH = (
        ROOT / "results" / "experiment14_ood_decision_snapshots.jsonl"
    )
    base.FLAT_PATH = (
        ROOT / "data" / "experiment14_ood_decision_points.csv"
    )
    base.MERGED_PATH = (
        ROOT / "data" / "experiment14_ood_paired_with_gate.csv"
    )
    base.PER_SEED_PATH = (
        ROOT / "results" / "experiment14_ood_per_seed.csv"
    )
    base.STATS_PATH = (
        ROOT / "results" / "experiment14_ood_paired_tests.csv"
    )
    base.SUMMARY_PATH = (
        ROOT / "results" / "experiment14_ood_summary.json"
    )
    base.STDOUT_PATH = (
        ROOT / "results" / "experiment14_15L_stdout.txt"
    )
    base.SEED_MANIFEST_PATH = (
        ROOT / "results" / "experiment14_ood_preregistered_manifest.json"
    )

    # Wrap the validated path patcher. After its normal work, alter only the
    # private cloned 07 failure-injection severity.
    original_patch_runtime_paths = base.patch_runtime_paths

    def patched_runtime_paths(clone_15l, clone_07):
        original_patch_runtime_paths(clone_15l, clone_07)
        patch_ood_slip(clone_07)

    base.patch_runtime_paths = patched_runtime_paths

    print("=" * 124)
    print("STAGE 3 — EXPERIMENT 14: FROZEN-GATE OOD SLIP-SEVERITY STRESS TEST")
    print("=" * 124)
    print("OOD condition fixed BEFORE outcome run:")
    print("  Failure family: POST_GRASP_OBJECT_LOSS")
    print("  ID slip range:  0.04–0.08 m")
    print(f"  OOD slip range: {OOD_MIN_SLIP:.2f}–{OOD_MAX_SLIP:.2f} m")
    print(f"  Fresh seeds:    {OOD_SEED_BASES}")
    print("  Frozen gate:    unchanged")
    print("  Stage 2 policy: unchanged")
    print()

    rc = base.main()

    # Add explicit OOD metadata to the generated manifest and summary.
    ood_meta = {
        "experiment": "Stage 3 Experiment 14 — OOD slip-severity frozen-gate stress test",
        "ood_fixed_before_outcomes": True,
        "failure_family_stressed": "POST_GRASP_OBJECT_LOSS",
        "in_distribution_slip_range_m": [0.04, 0.08],
        "ood_slip_range_m": [OOD_MIN_SLIP, OOD_MAX_SLIP],
        "range_overlap": False,
        "ood_seed_bases": OOD_SEED_BASES,
        "frozen_gate_modified": False,
        "stage2_planner_modified": False,
        "only_private_clone_failure_severity_modified": True,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }

    if base.SEED_MANIFEST_PATH.is_file():
        d = json.loads(base.SEED_MANIFEST_PATH.read_text(encoding="utf-8"))
        d["experiment14_ood"] = ood_meta
        base.SEED_MANIFEST_PATH.write_text(
            json.dumps(d, indent=2), encoding="utf-8"
        )

    if base.SUMMARY_PATH.is_file():
        d = json.loads(base.SUMMARY_PATH.read_text(encoding="utf-8"))
        d["experiment14_ood"] = ood_meta
        base.SUMMARY_PATH.write_text(
            json.dumps(d, indent=2), encoding="utf-8"
        )

    print("\nEXPERIMENT 14 OOD CONDITION")
    print("-" * 124)
    print("POST_GRASP_OBJECT_LOSS slip increased from 0.04–0.08 m")
    print("to a non-overlapping 0.09–0.13 m range.")
    print("No Stage 3 gate tuning or retraining was performed.")

    return rc


if __name__ == "__main__":
    raise SystemExit(main())
