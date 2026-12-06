#!/usr/bin/env python
"""
Stage 3 Diagnostic — Static Benchmark Call-Chain Audit
======================================================

Purpose
-------
The previous runtime tracing diagnostics were too intrusive and could hang.
This script performs NO benchmark execution and NO tracing.

It statically inspects the Stage 2 experiment source to answer:
- What Python scripts does 15L call?
- What scripts do those scripts call?
- Where is sample_post_grasp_loss(...) actually referenced?
- Where are subprocess.run / Popen / runpy / importlib dynamic calls used?
- Which files in the reachable call chain mention 07_live_compound_execution.py?

This should identify the real execution path without running PyBullet.

Run
---
python experiments\\14E_static_benchmark_call_chain_audit.py
"""

from __future__ import annotations

import ast
import re
from collections import deque
from pathlib import Path

THIS_FILE = Path(__file__).resolve()
ROOT = THIS_FILE.parents[1]
ROBOT_ROOT = ROOT.parent
STAGE2_ROOT = ROBOT_ROOT / "robot_recovery_stage2_kb_value_search"

ENTRY = STAGE2_ROOT / "experiments" / "15L_final_multiseed_robustness_validation.py"

TARGET_TERMS = [
    "sample_post_grasp_loss",
    "sample_target_displacement",
    "07_live_compound_execution.py",
    "15K_v2_context_preserving_direct_outcome_replanning.py",
    "15J",
    "run_episode",
]

MAX_DEPTH = 6


def source_segment(text, node):
    return (ast.get_source_segment(text, node) or "").replace("\n", " ")


def referenced_py_strings(text):
    # Collect literal *.py strings and experiment-like path fragments.
    refs = set()
    for m in re.finditer(r'["\']([^"\']+\.py)["\']', text):
        refs.add(m.group(1))
    return refs


def resolve_ref(base_file: Path, ref: str):
    p = Path(ref)
    candidates = []

    if p.is_absolute():
        candidates.append(p)
    else:
        candidates += [
            base_file.parent / p,
            STAGE2_ROOT / p,
            STAGE2_ROOT / "experiments" / p.name,
        ]

    for c in candidates:
        try:
            c = c.resolve()
        except Exception:
            continue
        if c.is_file():
            return c
    return None


def dynamic_calls(text):
    rows = []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return rows

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = source_segment(text, node.func)
        low = f.lower()

        if any(k in low for k in [
            "subprocess.run",
            "subprocess.popen",
            "runpy.run_path",
            "runpy.run_module",
            "spec_from_file_location",
            "exec_module",
            "os.system",
        ]):
            rows.append((node.lineno, f, source_segment(text, node)))
    return rows


def main():
    if not ENTRY.is_file():
        raise FileNotFoundError(ENTRY)

    print("=" * 130)
    print("STAGE 3 DIAGNOSTIC — STATIC BENCHMARK CALL-CHAIN AUDIT")
    print("=" * 130)
    print(f"Entry: {ENTRY}")

    q = deque([(ENTRY.resolve(), 0, None)])
    seen = set()
    edges = []
    files_info = []

    while q:
        path, depth, parent = q.popleft()
        if path in seen or depth > MAX_DEPTH:
            continue
        seen.add(path)

        text = path.read_text(encoding="utf-8", errors="ignore")

        hits = {}
        for term in TARGET_TERMS:
            lines = [
                i + 1
                for i, line in enumerate(text.splitlines())
                if term in line
            ]
            if lines:
                hits[term] = lines

        calls = dynamic_calls(text)
        refs = sorted(referenced_py_strings(text))

        files_info.append({
            "path": path,
            "depth": depth,
            "hits": hits,
            "calls": calls,
            "refs": refs,
        })

        for ref in refs:
            resolved = resolve_ref(path, ref)
            if resolved:
                edges.append((path, resolved, ref))
                if resolved not in seen:
                    q.append((resolved, depth + 1, path))

    print("\nREACHABLE PYTHON FILES")
    print("-" * 130)
    for info in sorted(files_info, key=lambda d: (d["depth"], str(d["path"]))):
        rel = info["path"]
        try:
            rel = rel.relative_to(STAGE2_ROOT)
        except Exception:
            pass
        print(f"[depth {info['depth']}] {rel}")

    print("\nSCRIPT REFERENCE EDGES")
    print("-" * 130)
    if not edges:
        print("No resolvable .py literal references found.")
    else:
        for a, b, raw in edges:
            try:
                aa = a.relative_to(STAGE2_ROOT)
            except Exception:
                aa = a
            try:
                bb = b.relative_to(STAGE2_ROOT)
            except Exception:
                bb = b
            print(f"{aa}  -->  {bb}   [raw={raw}]")

    print("\nDYNAMIC / SUBPROCESS CALLS")
    print("-" * 130)
    any_calls = False
    for info in files_info:
        if not info["calls"]:
            continue
        any_calls = True
        try:
            rel = info["path"].relative_to(STAGE2_ROOT)
        except Exception:
            rel = info["path"]
        print(f"\n{rel}")
        for line, func, seg in info["calls"]:
            print(f"  line {line}: {seg}")
    if not any_calls:
        print("No dynamic calls found in reachable files.")

    print("\nTARGET-TERM HITS IN REACHABLE FILES")
    print("-" * 130)
    any_hits = False
    for info in files_info:
        if not info["hits"]:
            continue
        any_hits = True
        try:
            rel = info["path"].relative_to(STAGE2_ROOT)
        except Exception:
            rel = info["path"]
        print(f"\n{rel}")
        for term, lines in info["hits"].items():
            print(f"  {term}: lines {lines}")
    if not any_hits:
        print("No target terms found.")

    print("\nGLOBAL DIRECT CALL SITES FOR sample_post_grasp_loss")
    print("-" * 130)
    global_hits = []
    for path in STAGE2_ROOT.rglob("*.py"):
        if ".venv" in path.parts or "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for i, line in enumerate(text.splitlines(), start=1):
            if "sample_post_grasp_loss(" in line:
                global_hits.append((path, i, line.strip()))
    if not global_hits:
        print("None in Stage 2.")
    else:
        for path, line, src in global_hits:
            try:
                rel = path.relative_to(STAGE2_ROOT)
            except Exception:
                rel = path
            reachable = path.resolve() in seen
            print(f"{rel}:{line}  reachable_from_15L={reachable}  {src}")

    print("\nIMPORTANT")
    print("-" * 130)
    print(
        "This was static inspection only. No benchmark, PyBullet simulation, "
        "or tracing process was started."
    )


if __name__ == "__main__":
    main()
