#!/usr/bin/env python
"""
Stage 3 Experiment 14C — Direct Callsite Verification of OOD Slip Injection
==========================================================================

This is a diagnostic only. It does NOT evaluate Stage 3 performance.

It creates a private Stage 2 clone and instruments the exact callsite in:
    experiments/07_live_compound_execution.py

Immediately before:
    mod.sample_post_grasp_loss(...)

it forces:
    args.min_slip = 0.09
    args.max_slip = 0.13

Immediately after the call it logs:
    args.min_slip
    args.max_slip
    returned shift_m

This avoids instrumenting the dynamically loaded Stage 1 module.

Run:
    python experiments\\14C_direct_callsite_ood_verification.py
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

CLONE = ROOT / "_stage2_ood_callsite_verify"
RESULTS = ROOT / "results"
LOG = RESULTS / "experiment14C_runtime_slip_log.jsonl"
STDOUT = RESULTS / "experiment14C_stdout.txt"

TARGET_15L = CLONE / "experiments" / "15L_final_multiseed_robustness_validation.py"
TARGET_07 = CLONE / "experiments" / "07_live_compound_execution.py"

OOD_MIN = 0.09
OOD_MAX = 0.13
TEST_SEEDS = [2430027]


def copy_stage2():
    if CLONE.exists():
        shutil.rmtree(CLONE)
    shutil.copytree(
        STAGE2_ROOT,
        CLONE,
        ignore=shutil.ignore_patterns(".venv", "__pycache__", ".git"),
    )


def patch_07_paths_and_logging():
    text = TARGET_07.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()

    # Patch Stage1 root directly.
    done_root = False
    for i, line in enumerate(lines):
        if line.strip().startswith("STAGE1_ROOT ="):
            indent = line[:len(line) - len(line.lstrip())]
            lines[i] = indent + f'STAGE1_ROOT = Path(r"{STAGE1_ROOT}")'
            done_root = True
            break
    if not done_root:
        raise RuntimeError("Could not patch STAGE1_ROOT in cloned 07.")

    text = "\n".join(lines) + "\n"

    needle = "dropped_cell, shift_m = mod.sample_post_grasp_loss("
    pos = text.find(needle)
    if pos < 0:
        raise RuntimeError("Could not locate sample_post_grasp_loss call.")

    line_start = text.rfind("\n", 0, pos) + 1
    indent = text[line_start:pos]
    if indent.strip():
        raise RuntimeError("Unexpected indentation around sample_post_grasp_loss call.")

    # Find end of the multiline call.
    call_start = pos
    scan = call_start
    depth = 0
    started = False
    call_end = None
    while scan < len(text):
        ch = text[scan]
        if ch == "(":
            depth += 1
            started = True
        elif ch == ")":
            depth -= 1
            if started and depth == 0:
                # include rest of this line
                nl = text.find("\n", scan)
                call_end = len(text) if nl < 0 else nl + 1
                break
        scan += 1
    if call_end is None:
        raise RuntimeError("Could not locate end of sample_post_grasp_loss call.")

    before = (
        f"{indent}# EXP14C diagnostic: force OOD slip at exact callsite\n"
        f"{indent}args.min_slip = {OOD_MIN:.2f}\n"
        f"{indent}args.max_slip = {OOD_MAX:.2f}\n"
    )

    after = (
        f"{indent}try:\n"
        f"{indent}    import json as _json14c, os as _os14c\n"
        f"{indent}    _p14c = _os14c.environ.get('STAGE3_SLIP_RUNTIME_LOG')\n"
        f"{indent}    if _p14c:\n"
        f"{indent}        with open(_p14c, 'a', encoding='utf-8') as _f14c:\n"
        f"{indent}            _f14c.write(_json14c.dumps({{\n"
        f"{indent}                'min_slip': float(args.min_slip),\n"
        f"{indent}                'max_slip': float(args.max_slip),\n"
        f"{indent}                'returned_shift': float(shift_m)\n"
        f"{indent}            }}) + '\\n')\n"
        f"{indent}except Exception:\n"
        f"{indent}    pass\n"
    )

    patched = text[:line_start] + before + text[line_start:call_end] + after + text[call_end:]

    if patched.count("EXP14C diagnostic: force OOD slip at exact callsite") != 1:
        raise RuntimeError("Callsite patch count is not exactly one.")

    TARGET_07.write_text(patched, encoding="utf-8")


def patch_15l():
    text = TARGET_15L.read_text(encoding="utf-8", errors="ignore")

    old_lists = [
        [230027, 330027, 530027, 730027, 830027],
        [930027, 1030027, 1230027, 1430027, 1630027],
        [1830027, 1930027, 2030027, 2130027, 2230027],
    ]
    replaced = False
    for old in old_lists:
        pat = r"\[\s*" + r"\s*,\s*".join(map(str, old)) + r"\s*\]"
        text, n = re.subn(
            pat,
            "[" + ", ".join(map(str, TEST_SEEDS)) + "]",
            text,
            flags=re.S,
        )
        if n:
            replaced = True
            break
    if not replaced:
        raise RuntimeError("Could not patch 15L seed list.")

    # Patch ensure_pybullet() to use real Stage1 environment.
    stage1_py = STAGE1_ROOT / ".venv" / "Scripts" / "python.exe"
    lines = text.splitlines()
    in_ensure = False
    py_patched = False
    for i, line in enumerate(lines):
        if line.startswith("def ensure_pybullet"):
            in_ensure = True
            continue
        if in_ensure and line.startswith("def "):
            in_ensure = False
        if in_ensure and line.strip().startswith("py ="):
            indent = line[:len(line) - len(line.lstrip())]
            lines[i] = indent + f'py = Path(r"{stage1_py}")'
            py_patched = True
            break

    if not py_patched:
        raise RuntimeError("Could not patch ensure_pybullet() Python path.")

    TARGET_15L.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    if LOG.exists():
        LOG.unlink()

    copy_stage2()
    patch_07_paths_and_logging()
    patch_15l()

    env = os.environ.copy()
    env["STAGE3_SLIP_RUNTIME_LOG"] = str(LOG)
    env["PYTHONUNBUFFERED"] = "1"

    proc = subprocess.run(
        [sys.executable, str(TARGET_15L)],
        cwd=str(CLONE),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    STDOUT.write_text(proc.stdout or "", encoding="utf-8")

    print("=" * 120)
    print("STAGE 3 — EXPERIMENT 14C: DIRECT CALLSITE OOD VERIFICATION")
    print("=" * 120)
    print(f"Return code: {proc.returncode}")
    print(f"Runtime log: {LOG}")

    if proc.returncode != 0:
        print("\nSUBPROCESS ERROR OUTPUT")
        print("-" * 120)
        print(proc.stdout or "")
        print("\nThis was a diagnostic failure, not a research result.")
        return proc.returncode

    if not LOG.exists():
        print("No runtime slip log was created.")
        print("The instrumented callsite was apparently not reached.")
        return 2

    rows = [
        json.loads(line)
        for line in LOG.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    print(f"Logged calls: {len(rows)}")
    if not rows:
        print("Runtime log is empty.")
        return 3

    mins = sorted(set(round(float(r["min_slip"]), 6) for r in rows))
    maxs = sorted(set(round(float(r["max_slip"]), 6) for r in rows))
    shifts = [float(r["returned_shift"]) for r in rows]

    print(f"Observed min_slip values: {mins}")
    print(f"Observed max_slip values: {maxs}")
    print(f"Returned shift range: {min(shifts):.6f} to {max(shifts):.6f} m")
    print(f"Mean returned shift:  {sum(shifts)/len(shifts):.6f} m")

    passed = (
        mins == [OOD_MIN]
        and maxs == [OOD_MAX]
        and min(shifts) >= OOD_MIN - 1e-9
        and max(shifts) <= OOD_MAX + 1e-9
    )

    print(f"\nOOD RUNTIME VERIFICATION PASSED: {passed}")

    print("\nSTDOUT saved to:")
    print(STDOUT)

    return 0 if passed else 4


if __name__ == "__main__":
    raise SystemExit(main())
