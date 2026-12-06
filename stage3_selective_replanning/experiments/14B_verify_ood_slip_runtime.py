#!/usr/bin/env python
"""
Stage 3 Experiment 14B — Runtime Verification of OOD Slip Injection
==================================================================

Purpose
-------
Experiment 15 showed that Experiment 14 did NOT actually shift the observed
post-grasp-loss magnitude: second/third-position object-loss cases still showed
~0.04–0.08 m. Therefore Experiment 14 must NOT be treated as an OOD test.

This diagnostic does NOT evaluate the frozen gate. It verifies exactly which
min_slip/max_slip values reach sample_post_grasp_loss() at runtime and what
shift the function returns.

It creates a private Stage 2 clone, instruments the Stage 1 function
sample_post_grasp_loss(), and logs:
- args.min_slip
- args.max_slip
- returned shift
- caller information

No original Stage 1/2/3 files are modified.

Run
---
python experiments\\14B_verify_ood_slip_runtime.py
"""

from __future__ import annotations

import importlib.util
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

CLONE = ROOT / "_stage2_ood_runtime_verify"
LOG = ROOT / "results" / "experiment14B_runtime_slip_log.jsonl"
STDOUT = ROOT / "results" / "experiment14B_stdout.txt"

TARGET_15L = Path("experiments") / "15L_final_multiseed_robustness_validation.py"
TARGET_07 = Path("experiments") / "07_live_compound_execution.py"

OOD_MIN = 0.09
OOD_MAX = 0.13

# Small diagnostic seed set; this is NOT a performance experiment.
TEST_SEEDS = [2430027]


def copy_stage2():
    if CLONE.exists():
        shutil.rmtree(CLONE)
    shutil.copytree(
        STAGE2_ROOT,
        CLONE,
        ignore=shutil.ignore_patterns(".venv", "__pycache__", ".git"),
    )


def patch_stage1_root(clone07: Path):
    text = clone07.read_text(encoding="utf-8", errors="ignore")
    pat = r'STAGE1_ROOT\s*=\s*Path\(__file__\)\.resolve\(\)\.parents\[\d+\]\s*/\s*"pybullet_failure_recover_mir250_ur5"'
    repl = f'STAGE1_ROOT = Path(r"{STAGE1_ROOT}")'
    new, n = re.subn(pat, repl, text)
    if n == 0:
        # fallback direct assignment search
        lines = text.splitlines()
        done = False
        for i, line in enumerate(lines):
            if line.strip().startswith("STAGE1_ROOT ="):
                indent = line[:len(line)-len(line.lstrip())]
                lines[i] = indent + f'STAGE1_ROOT = Path(r"{STAGE1_ROOT}")'
                done = True
                break
        if not done:
            raise RuntimeError("Could not patch STAGE1_ROOT in clone 07")
        new = "\n".join(lines) + "\n"
    clone07.write_text(new, encoding="utf-8")


def patch_ood_args_at_callsite(clone07: Path):
    text = clone07.read_text(encoding="utf-8", errors="ignore")
    needle = "dropped_cell, shift_m = mod.sample_post_grasp_loss("
    pos = text.find(needle)
    if pos < 0:
        raise RuntimeError("Could not find sample_post_grasp_loss call")

    line_start = text.rfind("\n", 0, pos) + 1
    indent = text[line_start:pos]
    insert = (
        f"{indent}args.min_slip = {OOD_MIN:.2f}\n"
        f"{indent}args.max_slip = {OOD_MAX:.2f}\n"
    )
    patched = text[:line_start] + insert + text[line_start:]
    clone07.write_text(patched, encoding="utf-8")


def patch_15l_for_one_seed(clone15l: Path):
    text = clone15l.read_text(encoding="utf-8", errors="ignore")

    # Replace original 5-seed list if present.
    pat = r"\[\s*230027\s*,\s*330027\s*,\s*530027\s*,\s*730027\s*,\s*830027\s*\]"
    text, n = re.subn(pat, "[" + ",".join(map(str, TEST_SEEDS)) + "]", text, flags=re.S)
    if n == 0:
        # Replace common prospective/OOD lists as fallback.
        for old in [
            [930027,1030027,1230027,1430027,1630027],
            [1830027,1930027,2030027,2130027,2230027],
        ]:
            pat2 = r"\[\s*" + r"\s*,\s*".join(map(str, old)) + r"\s*\]"
            text, n2 = re.subn(pat2, "[" + ",".join(map(str, TEST_SEEDS)) + "]", text, flags=re.S)
            if n2:
                n = n2
                break
    if n == 0:
        raise RuntimeError("Could not patch 15L seed list for diagnostic")

    # Force real Stage1 python if ensure_pybullet() contains local relative python path.
    stage1_py = STAGE1_ROOT / ".venv" / "Scripts" / "python.exe"
    lines = text.splitlines()
    in_ensure = False
    for i, line in enumerate(lines):
        if line.startswith("def ensure_pybullet"):
            in_ensure = True
        elif in_ensure and line.startswith("def "):
            in_ensure = False
        if in_ensure and line.strip().startswith("py ="):
            indent = line[:len(line)-len(line.lstrip())]
            lines[i] = indent + f'py = Path(r"{stage1_py}")'
            break
    clone15l.write_text("\n".join(lines) + "\n", encoding="utf-8")


def instrument_stage1_function():
    # 07 dynamically loads this known script from Stage1.
    candidates = [
        STAGE1_ROOT / "experiments" / "research_v26_18_fourth_skill_post_grasp_object_loss.py",
        STAGE1_ROOT / "experiments" / "research_v26_18_fourth_skill_post_grasp_object_loss_FIXED.py",
    ]
    src = next((p for p in candidates if p.is_file()), None)
    if src is None:
        raise FileNotFoundError("Could not locate Stage1 v26_18 source")

    # Copy just this module to a diagnostic private file inside clone.
    dst = CLONE / "experiments" / "_exp14B_stage1_instrumented.py"
    text = src.read_text(encoding="utf-8", errors="ignore")

    # Insert logging just before each return in sample_post_grasp_loss.
    import ast
    tree = ast.parse(text)
    fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "sample_post_grasp_loss":
            fn = node
            break
    if fn is None:
        raise RuntimeError("sample_post_grasp_loss definition not found")

    lines = text.splitlines()
    returns = [n for n in ast.walk(fn) if isinstance(n, ast.Return)]
    for ret in sorted(returns, key=lambda n: n.lineno, reverse=True):
        line = lines[ret.lineno - 1]
        indent = line[:len(line)-len(line.lstrip())]
        log_lines = [
            indent + "try:",
            indent + "    import json as _json14b, os as _os14b",
            indent + "    _p14b = _os14b.environ.get('STAGE3_SLIP_RUNTIME_LOG')",
            indent + "    if _p14b:",
            indent + "        _val14b = " + (ast.get_source_segment(text, ret.value) if ret.value else "None"),
            indent + "        _shift14b = _val14b[1] if isinstance(_val14b, tuple) and len(_val14b) > 1 else None",
            indent + "        with open(_p14b, 'a', encoding='utf-8') as _f14b:",
            indent + "            _f14b.write(_json14b.dumps({",
            indent + "                'min_slip': float(getattr(args, 'min_slip', float('nan'))),",
            indent + "                'max_slip': float(getattr(args, 'max_slip', float('nan'))),",
            indent + "                'returned_shift': float(_shift14b) if _shift14b is not None else None",
            indent + "            }) + '\\n')",
            indent + "except Exception:",
            indent + "    pass",
        ]
        lines[ret.lineno - 1:ret.lineno - 1] = log_lines

    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dst


def patch_07_to_instrumented_stage1(clone07: Path, instrumented_stage1: Path):
    text = clone07.read_text(encoding="utf-8", errors="ignore")

    # Replace STAGE1_SCRIPT assignment directly.
    lines = text.splitlines()
    done = False
    for i, line in enumerate(lines):
        if line.strip().startswith("STAGE1_SCRIPT ="):
            indent = line[:len(line)-len(line.lstrip())]
            lines[i] = indent + f'STAGE1_SCRIPT = Path(r"{instrumented_stage1}")'
            done = True
            break
    if not done:
        raise RuntimeError("Could not patch STAGE1_SCRIPT in clone 07")

    clone07.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ROOT.joinpath("results").mkdir(exist_ok=True)
    if LOG.exists():
        LOG.unlink()

    copy_stage2()

    clone07 = CLONE / TARGET_07
    clone15l = CLONE / TARGET_15L

    patch_stage1_root(clone07)
    patch_ood_args_at_callsite(clone07)
    patch_15l_for_one_seed(clone15l)

    inst = instrument_stage1_function()
    patch_07_to_instrumented_stage1(clone07, inst)

    env = os.environ.copy()
    env["STAGE3_SLIP_RUNTIME_LOG"] = str(LOG)
    env["PYTHONUNBUFFERED"] = "1"

    proc = subprocess.run(
        [sys.executable, str(clone15l)],
        cwd=str(CLONE),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    STDOUT.write_text(proc.stdout or "", encoding="utf-8")

    print("=" * 120)
    print("STAGE 3 — EXPERIMENT 14B: RUNTIME OOD SLIP VERIFICATION")
    print("=" * 120)
    print(f"Return code: {proc.returncode}")
    print(f"Runtime log: {LOG}")

    if LOG.exists():
        rows = [json.loads(line) for line in LOG.read_text(encoding="utf-8").splitlines() if line.strip()]
        print(f"Logged calls: {len(rows)}")
        if rows:
            mins = sorted(set(round(float(r["min_slip"]), 6) for r in rows))
            maxs = sorted(set(round(float(r["max_slip"]), 6) for r in rows))
            shifts = [r["returned_shift"] for r in rows if r.get("returned_shift") is not None]
            print(f"Observed min_slip values: {mins}")
            print(f"Observed max_slip values: {maxs}")
            if shifts:
                print(f"Returned shift range: {min(shifts):.6f} to {max(shifts):.6f} m")
                print(f"Mean returned shift:  {sum(shifts)/len(shifts):.6f} m")
    else:
        print("No runtime slip log was created.")

    print("\nSTDOUT saved to:")
    print(STDOUT)
    print("\nIMPORTANT")
    print("This is a runtime diagnostic only. Do not interpret performance from this run.")

    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
