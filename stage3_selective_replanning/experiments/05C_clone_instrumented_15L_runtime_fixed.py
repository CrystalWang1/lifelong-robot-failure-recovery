#!/usr/bin/env python
"""
Stage 3 Experiment 05C — Clone-Instrumented 15L with Stage 1 Runtime Fix
=======================================================================

Fixes two problems revealed by Experiment 05B:

1) The cloned 15L script computed the Stage 1 Python path relative to the
   Stage 3 clone, producing the wrong path:
       C:\robot_research\robot_recovery_stage3_selective_replanning\
           pybullet_failure_recover_mir250_ur5\.venv\Scripts\python.exe

   This version patches ONLY the private Stage 3 clone so ensure_pybullet()
   points to the real frozen Stage 1 Python:
       C:\robot_research\pybullet_failure_recover_mir250_ur5\
           .venv\Scripts\python.exe

2) Experiment 05B could report "benchmark reproduced=True" after a failed run
   because the cloned repository already contained copied Stage 2 result CSVs.
   This version deletes the cloned 15L output files before executing and only
   validates freshly generated outputs.

The original Stage 1 and Stage 2 repositories remain read-only.

Run
---
python experiments\\05C_clone_instrumented_15L_runtime_fixed.py --refresh-clone
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


THIS_FILE = Path(__file__).resolve()
STAGE3_ROOT = THIS_FILE.parents[1]
ROBOT_ROOT = STAGE3_ROOT.parent

DEFAULT_STAGE2_ROOT = ROBOT_ROOT / "robot_recovery_stage2_kb_value_search"
DEFAULT_STAGE1_ROOT = ROBOT_ROOT / "pybullet_failure_recover_mir250_ur5"

RESULTS_DIR = STAGE3_ROOT / "results"
DATA_DIR = STAGE3_ROOT / "data"
CLONE_ROOT = STAGE3_ROOT / "_stage2_instrumented_clone"

TARGET_15K_REL = Path("experiments") / "15K_v2_context_preserving_direct_outcome_replanning.py"
TARGET_15L_REL = Path("experiments") / "15L_final_multiseed_robustness_validation.py"

JSONL_PATH = RESULTS_DIR / "experiment05C_decision_point_snapshots.jsonl"
FLAT_PATH = DATA_DIR / "experiment05C_decision_point_flat.csv"
SUMMARY_PATH = RESULTS_DIR / "experiment05C_summary.json"
STDOUT_PATH = RESULTS_DIR / "experiment05C_15L_stdout.txt"

FRESH_OUTPUT_NAMES = [
    "experiment15L_multiseed_paired_episodes.csv",
    "experiment15L_multiseed_errors.csv",
    "experiment15L_multiseed_per_seed_summary.csv",
    "experiment15L_multiseed_aggregate_summary.csv",
    "experiment15L_multiseed_paired_comparison.csv",
]

REFERENCE = {
    "n": 300,
    "j_rate": 0.830,
    "k_rate": 0.8466666666666667,
    "both_success": 203,
    "j_only": 46,
    "k_only": 51,
    "both_fail": 0,
}


def now():
    return datetime.now(timezone.utc).isoformat()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stage2-root", type=Path, default=DEFAULT_STAGE2_ROOT)
    p.add_argument("--stage1-root", type=Path, default=DEFAULT_STAGE1_ROOT)
    p.add_argument("--refresh-clone", action="store_true")
    p.add_argument("--skip-run", action="store_true")
    return p.parse_args()


def ignore_copy(directory, names):
    ignore = set()
    for n in names:
        low = n.lower()
        if low in {".venv", "venv", ".git", "__pycache__", ".pytest_cache", ".mypy_cache"}:
            ignore.add(n)
        elif low.endswith(".pyc"):
            ignore.add(n)
    return ignore


def clone_stage2(stage2_root: Path, refresh: bool):
    if refresh and CLONE_ROOT.exists():
        shutil.rmtree(CLONE_ROOT)

    if not CLONE_ROOT.exists():
        print(f"Creating private Stage 3 clone:\n  {CLONE_ROOT}")
        shutil.copytree(stage2_root, CLONE_ROOT, ignore=ignore_copy)
    else:
        print(f"Using existing private clone:\n  {CLONE_ROOT}")


def find_first_step_append(source: str):
    tree = ast.parse(source)

    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name != "run_episode":
            continue

        candidates = []
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Expr):
                continue
            call = sub.value
            if not isinstance(call, ast.Call):
                continue
            func = call.func
            if not (
                isinstance(func, ast.Attribute)
                and func.attr == "append"
                and isinstance(func.value, ast.Name)
                and func.value.id == "steps"
            ):
                continue

            is_step1 = False
            if call.args and isinstance(call.args[0], ast.Dict):
                for k, v in zip(call.args[0].keys, call.args[0].values):
                    if (
                        isinstance(k, ast.Constant)
                        and k.value == "step"
                        and isinstance(v, ast.Constant)
                        and v.value == 1
                    ):
                        is_step1 = True
                        break

            candidates.append((0 if is_step1 else 1, sub))

        if candidates:
            candidates.sort(key=lambda x: (x[0], x[1].lineno))
            return candidates[0][1]

    raise RuntimeError("Could not find first steps.append(...) inside run_episode().")


HELPER = 