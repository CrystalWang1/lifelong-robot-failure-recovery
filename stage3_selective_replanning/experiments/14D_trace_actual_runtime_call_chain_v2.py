#!/usr/bin/env python
"""
Stage 3 Experiment 14D — Runtime Call-Chain Trace
================================================

Purpose
-------
Experiment 14C completed normally but the instrumented 07 callsite was never
reached. This means we need to identify the ACTUAL runtime function/module
used by the Stage 2 benchmark before attempting another OOD manipulation.

This diagnostic uses Python's sitecustomize tracing mechanism so it runs in
the parent process and all Python subprocesses. It logs calls/returns for:

- load_stage1_module
- inject_compound_faults
- sample_post_grasp_loss
- sample_target_displacement
- run_episode

For each target call it records:
- function name
- source filename
- line number
- selected local variables
- min_slip/max_slip when present
- returned shift when inferable

No original Stage 1/2/3 files are modified.
No research result should be interpreted from this diagnostic.

Run
---
python experiments\\14D_trace_actual_runtime_call_chain.py
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

THIS_FILE = Path(__file__).resolve()
ROOT = THIS_FILE.parents[1]
ROBOT_ROOT = ROOT.parent

STAGE2_ROOT = ROBOT_ROOT / "robot_recovery_stage2_kb_value_search"
STAGE1_ROOT = ROBOT_ROOT / "pybullet_failure_recover_mir250_ur5"

CLONE = ROOT / "_stage2_runtime_trace"
TRACE_DIR = CLONE / "_trace_support"

TARGET_15L = CLONE / "experiments" / "15L_final_multiseed_robustness_validation.py"
TARGET_07 = CLONE / "experiments" / "07_live_compound_execution.py"

RESULTS = ROOT / "results"
TRACE_LOG = RESULTS / "experiment14D_runtime_call_trace.jsonl"
STDOUT = RESULTS / "experiment14D_stdout.txt"

TEST_SEEDS = [2430027]


SITE_CUSTOMIZE = r