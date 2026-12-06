#!/usr/bin/env python
"""
Stage 3 Experiment 14F — Patch ALL Reachable Post-Grasp-Loss Callsites
======================================================================

Why this exists
---------------
Static audit showed that 15L can reach three direct sample_post_grasp_loss(...)
callsites:
  - 07_live_compound_execution.py: one call
  - 09_history_aware_search.py: two calls

Earlier diagnostics patched only 07, but that callsite was not reached during the
benchmark path. This script creates a private Stage 2 clone and patches ALL three
reachable callsites.

The patch:
  1. sets args.min_slip = 0.09
  2. sets args.max_slip = 0.13
  3. executes the original sample_post_grasp_loss(...)
  4. logs the actual returned shift and source file

This is a diagnostic/manipulation-verification run, not the final OOD result.

Run
---
python experiments\\14F_verify_all_reachable_ood_callsites.py
"""

from __future__ import annotations

import ast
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

CLONE = ROOT / "_stage2_ood_all_callsites_verify"
RESULTS = ROOT / "results"
LOG = RESULTS / "experiment14F_runtime_slip_log.jsonl"
STDOUT = RESULTS / "experiment14F_stdout.txt"

TARGET_FILES = [
    CLONE / "experiments" / "07_live_compound_execution.py",
    CLONE / "experiments" / "09_history_aware_search.py",
]
TARGET_15L = CLONE / "experiments" / "15L_final_multiseed_robustness_validation.py"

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


def patch_stage1_root(path: Path):
    text = path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.strip().startswith("STAGE1_ROOT ="):
            indent = line[:len(line) - len(line.lstrip())]
            lines[i] = indent + f'STAGE1_ROOT = Path(r"{STAGE1_ROOT}")'
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return
    # Some files may not define STAGE1_ROOT directly; that's okay.


def find_assignments(text: str):
    tree = ast.parse(text)
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        call = node.value
        if not isinstance(call, ast.Call):
            continue

        fn_name = ""
        if isinstance(call.func, ast.Attribute):
            fn_name = call.func.attr
        elif isinstance(call.func, ast.Name):
            fn_name = call.func.id

        if fn_name != "sample_post_grasp_loss":
            continue

        shift_var = None
        if node.targets:
            tgt = node.targets[0]
            if isinstance(tgt, (ast.Tuple, ast.List)) and len(tgt.elts) >= 2:
                second = tgt.elts[1]
                if isinstance(second, ast.Name):
                    shift_var = second.id

        if not shift_var:
            raise RuntimeError(
                f"Could not infer shift variable at line {node.lineno}"
            )

        found.append((node.lineno, node.end_lineno, shift_var))
    return sorted(found)


def patch_callsites(path: Path):
    text = path.read_text(encoding="utf-8", errors="ignore")
    assigns = find_assignments(text)
    if not assigns:
        return 0

    lines = text.splitlines()

    for start, end, shift_var in sorted(assigns, reverse=True):
        first = lines[start - 1]
        indent = first[:len(first) - len(first.lstrip())]

        before = [
            indent + "# EXP14F: force OOD slip at reachable callsite",
            indent + f"args.min_slip = {OOD_MIN:.2f}",
            indent + f"args.max_slip = {OOD_MAX:.2f}",
        ]

        after = [
            indent + "try:",
            indent + "    import json as _json14f, os as _os14f",
            indent + "    _p14f = _os14f.environ.get('STAGE3_SLIP_RUNTIME_LOG')",
            indent + "    if _p14f:",
            indent + "        with open(_p14f, 'a', encoding='utf-8') as _f14f:",
            indent + "            _f14f.write(_json14f.dumps({",
            indent + f"                'source_file': r'{path.name}',",
            indent + f"                'source_line': {start},",
            indent + "                'min_slip': float(args.min_slip),",
            indent + "                'max_slip': float(args.max_slip),",
            indent + f"                'returned_shift': float({shift_var})",
            indent + "            }) + '\\n')",
            indent + "except Exception:",
            indent + "    pass",
        ]

        lines[start - 1:start - 1] = before
        # account for inserted "before" lines
        insert_after_index = end + len(before)
        lines[insert_after_index:insert_after_index] = after

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(assigns)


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

    stage1_py = STAGE1_ROOT / ".venv" / "Scripts" / "python.exe"
    lines = text.splitlines()
    in_ensure = False
    done = False
    for i, line in enumerate(lines):
        if line.startswith("def ensure_pybullet"):
            in_ensure = True
            continue
        if in_ensure and line.startswith("def "):
            in_ensure = False
        if in_ensure and line.strip().startswith("py ="):
            indent = line[:len(line) - len(line.lstrip())]
            lines[i] = indent + f'py = Path(r"{stage1_py}")'
            done = True
            break
    if not done:
        raise RuntimeError("Could not patch ensure_pybullet() Python path.")

    TARGET_15L.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    if LOG.exists():
        LOG.unlink()

    copy_stage2()

    total = 0
    for path in TARGET_FILES:
        if not path.is_file():
            raise FileNotFoundError(path)
        patch_stage1_root(path)
        n = patch_callsites(path)
        print(f"Patched {n} sample_post_grasp_loss callsite(s) in {path.name}")
        total += n

    if total != 3:
        raise RuntimeError(
            f"Expected 3 reachable callsites from static audit; patched {total}."
        )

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
        timeout=300,
    )
    STDOUT.write_text(proc.stdout or "", encoding="utf-8")

    print("\n" + "=" * 124)
    print("STAGE 3 — EXPERIMENT 14F: ALL-REACHABLE-CALLSITE OOD VERIFICATION")
    print("=" * 124)
    print(f"Return code: {proc.returncode}")
    print(f"Runtime log: {LOG}")

    if proc.returncode != 0:
        print("\nSUBPROCESS OUTPUT")
        print("-" * 124)
        print(proc.stdout or "")
        return proc.returncode

    if not LOG.exists():
        print("No runtime slip log was created.")
        print("None of the three statically reachable callsites executed.")
        return 2

    rows = [
        json.loads(line)
        for line in LOG.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(f"Logged calls: {len(rows)}")

    by_source = {}
    for r in rows:
        by_source.setdefault(r["source_file"], []).append(r)

    print("\nRUNTIME SOURCES ACTUALLY USED")
    print("-" * 124)
    for src, rs in sorted(by_source.items()):
        shifts = [float(r["returned_shift"]) for r in rs]
        mins = sorted(set(float(r["min_slip"]) for r in rs))
        maxs = sorted(set(float(r["max_slip"]) for r in rs))
        lines = sorted(set(int(r["source_line"]) for r in rs))
        print(
            f"{src}: calls={len(rs)}, source_lines={lines}, "
            f"min_slip={mins}, max_slip={maxs}, "
            f"returned_shift_range={min(shifts):.6f}..{max(shifts):.6f}, "
            f"mean={sum(shifts)/len(shifts):.6f}"
        )

    all_shifts = [float(r["returned_shift"]) for r in rows]
    all_mins = sorted(set(float(r["min_slip"]) for r in rows))
    all_maxs = sorted(set(float(r["max_slip"]) for r in rows))

    passed = (
        all_mins == [OOD_MIN]
        and all_maxs == [OOD_MAX]
        and min(all_shifts) >= OOD_MIN - 1e-9
        and max(all_shifts) <= OOD_MAX + 1e-9
    )

    print("\nOVERALL OOD MANIPULATION CHECK")
    print("-" * 124)
    print(f"Observed min_slip values: {all_mins}")
    print(f"Observed max_slip values: {all_maxs}")
    print(
        f"Returned shift range: {min(all_shifts):.6f} "
        f"to {max(all_shifts):.6f} m"
    )
    print(f"Mean returned shift:  {sum(all_shifts)/len(all_shifts):.6f} m")
    print(f"OOD RUNTIME VERIFICATION PASSED: {passed}")

    print("\nSTDOUT FILE")
    print("-" * 124)
    print(STDOUT)

    print("\nIMPORTANT")
    print("-" * 124)
    print(
        "This run verifies the manipulation path only. Do not use its success "
        "rates as the final OOD evidence."
    )

    return 0 if passed else 4


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.TimeoutExpired:
        print("Diagnostic timed out after 300 seconds.")
        raise SystemExit(124)
