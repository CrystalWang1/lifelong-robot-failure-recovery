#!/usr/bin/env python
"""
Stage 3 Experiment 05B — Clone + Source-Instrumented 15L Rerun
==============================================================

Why this exists
---------------
Experiment 05 reproduced Stage 2 results but captured zero trace events and
intercepted zero pandas writes. That strongly indicates the Stage 2 15L harness
executes its workers across a separate Python process boundary, so parent-process
sys.settrace / pandas monkeypatching cannot see the 15K-v2 decision state.

This version avoids that problem by:
1. Creating a private Stage 3 clone of the frozen Stage 2 repository.
2. Editing ONLY the cloned 15K-v2 script.
3. Injecting a JSONL logging call immediately after the first step record is
   appended inside run_episode().
4. Running the cloned 15L benchmark normally.
5. Verifying that the cloned benchmark still reproduces the frozen Stage 2
   aggregate results.
6. Flattening the post-action-1 snapshots into a Stage 3 CSV.

The original Stage 2 repository is never modified.

Run
---
python experiments\\05B_clone_instrumented_15L.py

To rebuild the clone from scratch:
python experiments\\05B_clone_instrumented_15L.py --refresh-clone

Outputs
-------
results/experiment05B_decision_point_snapshots.jsonl
data/experiment05B_decision_point_flat.csv
results/experiment05B_summary.json
results/experiment05B_15L_stdout.txt
_stage2_instrumented_clone/    (private Stage 3 working clone)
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
DEFAULT_STAGE2_ROOT = STAGE3_ROOT.parent / "robot_recovery_stage2_kb_value_search"

RESULTS_DIR = STAGE3_ROOT / "results"
DATA_DIR = STAGE3_ROOT / "data"
CLONE_ROOT = STAGE3_ROOT / "_stage2_instrumented_clone"

TARGET_15K_REL = Path("experiments") / "15K_v2_context_preserving_direct_outcome_replanning.py"
TARGET_15L_REL = Path("experiments") / "15L_final_multiseed_robustness_validation.py"

JSONL_PATH = RESULTS_DIR / "experiment05B_decision_point_snapshots.jsonl"
FLAT_PATH = DATA_DIR / "experiment05B_decision_point_flat.csv"
SUMMARY_PATH = RESULTS_DIR / "experiment05B_summary.json"
STDOUT_PATH = RESULTS_DIR / "experiment05B_15L_stdout.txt"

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
        shutil.copytree(
            stage2_root,
            CLONE_ROOT,
            ignore=ignore_copy,
        )
    else:
        print(f"Using existing private clone:\n  {CLONE_ROOT}")


def find_first_step_append(source: str):
    tree = ast.parse(source)
    target = None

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

            # Prefer a dict argument containing {"step": 1, ...}
            is_step1 = False
            if call.args and isinstance(call.args[0], ast.Dict):
                d = call.args[0]
                for k, v in zip(d.keys, d.values):
                    if isinstance(k, ast.Constant) and k.value == "step":
                        if isinstance(v, ast.Constant) and v.value == 1:
                            is_step1 = True
            candidates.append((0 if is_step1 else 1, sub))

        if candidates:
            candidates.sort(key=lambda x: (x[0], x[1].lineno))
            target = candidates[0][1]
            break

    if target is None:
        raise RuntimeError(
            "Could not locate the first steps.append(...) inside 15K-v2 run_episode()."
        )

    return target


HELPER = r