#!/usr/bin/env python
"""
Stage 3 Experiment 13 — OOD Stress-Test Parameter Audit
=======================================================

Purpose
-------
Prepare ONE frozen-gate out-of-distribution stress test without touching the
Stage 3 model.

Why now
-------
Experiment 12 showed:
- 11/12 ordered failure triples had no prospective gate error and no oracle failure.
- All residual errors were concentrated in one triple.
- Prospective validation used new seeds, but the same structural failure families.

The next publication-strength test should therefore shift the severity /
magnitude of failure injection while keeping:
- the frozen Stage 3 gate unchanged,
- the Stage 2 planners unchanged,
- the failure semantics unchanged.

This script DOES NOT change or run the benchmark.
It audits the Stage 2 source code and identifies candidate numeric parameters
near failure-injection logic that can be safely considered for a preregistered
OOD shift.

Outputs
-------
results/experiment13_ood_parameter_candidates.csv
results/experiment13_ood_parameter_audit.txt
results/experiment13_summary.json

Run
---
python experiments\\13_ood_stress_parameter_audit.py
"""

from __future__ import annotations

import ast
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


THIS_FILE = Path(__file__).resolve()
STAGE3_ROOT = THIS_FILE.parents[1]
ROBOT_ROOT = STAGE3_ROOT.parent
STAGE2_ROOT = ROBOT_ROOT / "robot_recovery_stage2_kb_value_search"
RESULTS = STAGE3_ROOT / "results"

KEYWORDS = [
    "TRANSIENT_ACTUATOR_JAM",
    "TRANSIENT_IK_FAILURE",
    "POST_GRASP_OBJECT_LOSS",
    "POST_PLAN_TARGET_DISPLACEMENT",
    "actuator",
    "jam",
    "ik",
    "object_loss",
    "target_displacement",
    "displacement",
    "shift",
    "perturb",
    "failure",
]


def python_files(root: Path):
    return sorted(
        p for p in root.rglob("*.py")
        if ".venv" not in p.parts
        and "__pycache__" not in p.parts
        and "_stage2_" not in p.name.lower()
    )


def source_context(lines, lineno, radius=4):
    s = max(0, lineno - 1 - radius)
    e = min(len(lines), lineno + radius)
    return "\n".join(
        f"{i+1:05d}: {lines[i]}" for i in range(s, e)
    )


def extract_numeric_literals(node):
    vals = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, (int, float)):
            vals.append(sub.value)
        elif isinstance(sub, ast.UnaryOp) and isinstance(sub.op, ast.USub):
            if isinstance(sub.operand, ast.Constant) and isinstance(sub.operand.value, (int, float)):
                vals.append(-sub.operand.value)
    return vals


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    rows = []
    report = []

    files = python_files(STAGE2_ROOT)
    report.append(f"Stage2 root: {STAGE2_ROOT}")
    report.append(f"Python files scanned: {len(files)}")
    report.append("")

    for path in files:
        text = path.read_text(encoding="utf-8", errors="ignore")
        low = text.lower()
        if not any(k.lower() in low for k in KEYWORDS):
            continue

        lines = text.splitlines()

        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue

        # Candidate assignments whose variable name or RHS context is failure-related.
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue

            lineno = getattr(node, "lineno", None)
            if lineno is None:
                continue

            seg = ast.get_source_segment(text, node) or ""
            seg_low = seg.lower()
            ctx = source_context(lines, lineno, radius=5)
            ctx_low = ctx.lower()

            keyword_hits = sorted({
                k for k in KEYWORDS
                if k.lower() in seg_low or k.lower() in ctx_low
            })
            if not keyword_hits:
                continue

            nums = extract_numeric_literals(node)
            if not nums:
                # Keep assignment if it looks like a parameter container / range.
                if not any(tok in seg_low for tok in ["range", "uniform", "normal", "choice", "random"]):
                    continue

            # Get target names.
            targets = []
            if isinstance(node, ast.Assign):
                tnodes = node.targets
            else:
                tnodes = [node.target]

            for t in tnodes:
                if isinstance(t, ast.Name):
                    targets.append(t.id)
                elif isinstance(t, ast.Attribute):
                    targets.append(t.attr)
                else:
                    targets.append(ast.get_source_segment(text, t) or "<complex>")

            rows.append({
                "file": str(path.relative_to(STAGE2_ROOT)),
                "line": lineno,
                "targets": ";".join(targets),
                "numeric_literals": ";".join(map(str, nums)),
                "keyword_hits": ";".join(keyword_hits),
                "source": seg.replace("\n", " "),
                "context": ctx,
            })

        # Also capture calls to random/uniform/normal near failure logic.
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            lineno = getattr(node, "lineno", None)
            if lineno is None:
                continue
            seg = ast.get_source_segment(text, node) or ""
            ctx = source_context(lines, lineno, radius=5)
            ctx_low = ctx.lower()
            if not any(k.lower() in ctx_low for k in KEYWORDS):
                continue

            func_text = ast.get_source_segment(text, node.func) or ""
            func_low = func_text.lower()
            if not any(tok in func_low for tok in [
                "uniform", "normal", "rand", "random", "choice", "sample"
            ]):
                continue

            nums = extract_numeric_literals(node)
            rows.append({
                "file": str(path.relative_to(STAGE2_ROOT)),
                "line": lineno,
                "targets": "<random_call>",
                "numeric_literals": ";".join(map(str, nums)),
                "keyword_hits": ";".join(sorted({
                    k for k in KEYWORDS if k.lower() in ctx_low
                })),
                "source": seg.replace("\n", " "),
                "context": ctx,
            })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates(subset=["file", "line", "source"]).sort_values(
            ["file", "line"]
        )

    out_csv = RESULTS / "experiment13_ood_parameter_candidates.csv"
    out_txt = RESULTS / "experiment13_ood_parameter_audit.txt"
    out_json = RESULTS / "experiment13_summary.json"

    df.to_csv(out_csv, index=False)

    report.append("=" * 120)
    report.append("CANDIDATE OOD PARAMETERS")
    report.append("=" * 120)
    if df.empty:
        report.append("No candidates found.")
    else:
        for _, r in df.iterrows():
            report.append("")
            report.append(
                f"{r['file']}:{r['line']} | target={r['targets']} | "
                f"numbers={r['numeric_literals']} | keywords={r['keyword_hits']}"
            )
            report.append(r["context"])

    out_txt.write_text("\n".join(report), encoding="utf-8")

    summary = {
        "experiment": "Stage 3 Experiment 13 — OOD stress-test parameter audit",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage2_root": str(STAGE2_ROOT),
        "python_files_scanned": len(files),
        "candidate_count": int(len(df)),
        "purpose": (
            "Identify candidate failure-severity parameters for one frozen-gate "
            "OOD stress test. No benchmark or model is changed by this audit."
        ),
        "next_rule": (
            "Choose ONE scientifically meaningful parameter shift before running "
            "new outcomes. Do not tune the frozen Stage 3 gate."
        ),
        "outputs": {
            "candidates_csv": str(out_csv),
            "audit_txt": str(out_txt),
        },
    }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 120)
    print("STAGE 3 — EXPERIMENT 13: OOD STRESS-TEST PARAMETER AUDIT")
    print("=" * 120)
    print(f"Stage2 Python files scanned: {len(files)}")
    print(f"Candidate parameter locations: {len(df)}")

    if not df.empty:
        print("\nTOP CANDIDATES")
        print("-" * 120)
        show = ["file", "line", "targets", "numeric_literals", "keyword_hits", "source"]
        print(df[show].head(40).to_string(index=False))

    print("\nOUTPUTS")
    print("-" * 120)
    print(out_csv)
    print(out_txt)
    print(out_json)

    print("\nIMPORTANT")
    print("-" * 120)
    print(
        "This is an audit only. Do not alter the frozen gate. "
        "Use the audit to define one prospective OOD stress condition."
    )


if __name__ == "__main__":
    main()
