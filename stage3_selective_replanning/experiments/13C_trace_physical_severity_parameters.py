#!/usr/bin/env python
"""
Stage 3 Experiment 13C — Trace Physical Severity Parameters
===========================================================

Purpose
-------
Trace the exact implementation and CLI/configuration parameters that control
the physical severity of the two displacement-type failures used by the
Stage 2/3 compound benchmark:

- POST_GRASP_OBJECT_LOSS
- POST_PLAN_TARGET_DISPLACEMENT

Experiment 13B showed that experiments/07_live_compound_execution.py injects
these failures through:
    mod.sample_post_grasp_loss(...)
    mod.sample_target_displacement(...)

This audit locates:
1. the definitions of those functions;
2. every numeric/default parameter they use;
3. argparse options feeding those parameters;
4. the call chain from 07_live_compound_execution.py.

It does NOT modify any code or run any benchmark.

Outputs
-------
results/experiment13C_function_definitions.csv
results/experiment13C_parameter_definitions.csv
results/experiment13C_context_report.txt
results/experiment13C_summary.json

Run
---
python experiments\\13C_trace_physical_severity_parameters.py
"""

from __future__ import annotations

import ast
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


THIS_FILE = Path(__file__).resolve()
STAGE3_ROOT = THIS_FILE.parents[1]
ROBOT_ROOT = STAGE3_ROOT.parent
STAGE2_ROOT = ROBOT_ROOT / "robot_recovery_stage2_kb_value_search"
RESULTS_DIR = STAGE3_ROOT / "results"

TARGET_FUNCTIONS = [
    "sample_post_grasp_loss",
    "sample_target_displacement",
]


def py_files(root: Path):
    return sorted(
        p for p in root.rglob("*.py")
        if ".venv" not in p.parts and "__pycache__" not in p.parts
    )


def context(lines, line_no, radius=14):
    lo = max(1, line_no - radius)
    hi = min(len(lines), line_no + radius)
    return "\n".join(f"{i:05d}: {lines[i-1]}" for i in range(lo, hi + 1))


def numeric_literals(node):
    vals = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, (int, float)):
            vals.append(sub.value)
        elif (
            isinstance(sub, ast.UnaryOp)
            and isinstance(sub.op, ast.USub)
            and isinstance(sub.operand, ast.Constant)
            and isinstance(sub.operand.value, (int, float))
        ):
            vals.append(-sub.operand.value)
    return vals


def source_of(text, node):
    return (ast.get_source_segment(text, node) or "").replace("\n", " ")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    function_rows = []
    parameter_rows = []
    report = []

    # First pass: find exact function definitions and collect attribute names
    # accessed on `args` inside them.
    referenced_args = set()

    for path in py_files(STAGE2_ROOT):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if not any(name in text for name in TARGET_FUNCTIONS):
            continue

        lines = text.splitlines()
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue

        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if node.name not in TARGET_FUNCTIONS:
                continue

            attrs = []
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Attribute)
                    and isinstance(sub.value, ast.Name)
                    and sub.value.id == "args"
                ):
                    attrs.append(sub.attr)
                    referenced_args.add(sub.attr)

            nums = numeric_literals(node)

            function_rows.append({
                "function": node.name,
                "file": str(path.relative_to(STAGE2_ROOT)),
                "line_start": node.lineno,
                "line_end": getattr(node, "end_lineno", node.lineno),
                "args_attributes": ";".join(sorted(set(attrs))),
                "numeric_literals": ";".join(map(str, nums)),
                "source": source_of(text, node),
            })

            report.append("=" * 130)
            report.append(
                f"FUNCTION {node.name} | {path.relative_to(STAGE2_ROOT)}:"
                f"{node.lineno}-{getattr(node, 'end_lineno', node.lineno)}"
            )
            report.append("=" * 130)
            report.append(
                "\n".join(
                    f"{i:05d}: {lines[i-1]}"
                    for i in range(
                        node.lineno,
                        getattr(node, "end_lineno", node.lineno) + 1
                    )
                )
            )
            report.append("")

    # Second pass: find argparse.add_argument calls or assignments defining
    # those referenced args.
    for path in py_files(STAGE2_ROOT):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if not referenced_args or not any(a in text for a in referenced_args):
            continue

        lines = text.splitlines()
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue

        for node in ast.walk(tree):
            # argparse-style definitions.
            if isinstance(node, ast.Call):
                func = node.func
                is_add_argument = (
                    isinstance(func, ast.Attribute)
                    and func.attr == "add_argument"
                )
                if is_add_argument:
                    seg = source_of(text, node)
                    matched = [
                        a for a in referenced_args
                        if f"--{a.replace('_','-')}" in seg
                        or f"--{a}" in seg
                    ]
                    if matched:
                        parameter_rows.append({
                            "parameter": ";".join(sorted(matched)),
                            "file": str(path.relative_to(STAGE2_ROOT)),
                            "line": node.lineno,
                            "kind": "argparse",
                            "numeric_literals": ";".join(map(str, numeric_literals(node))),
                            "source": seg,
                            "context": context(lines, node.lineno, radius=6),
                        })

            # Direct assignments to names matching referenced args.
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                target_names = []
                for t in targets:
                    if isinstance(t, ast.Name):
                        target_names.append(t.id)
                    elif isinstance(t, ast.Attribute):
                        target_names.append(t.attr)

                matched = sorted(set(target_names) & referenced_args)
                if matched:
                    parameter_rows.append({
                        "parameter": ";".join(matched),
                        "file": str(path.relative_to(STAGE2_ROOT)),
                        "line": node.lineno,
                        "kind": "assignment",
                        "numeric_literals": ";".join(map(str, numeric_literals(node))),
                        "source": source_of(text, node),
                        "context": context(lines, node.lineno, radius=6),
                    })

    fdf = pd.DataFrame(function_rows)
    pdf = pd.DataFrame(parameter_rows)

    if not pdf.empty:
        pdf = pdf.drop_duplicates(
            subset=["parameter", "file", "line", "kind", "source"]
        ).sort_values(["parameter", "file", "line"])

    out_f = RESULTS_DIR / "experiment13C_function_definitions.csv"
    out_p = RESULTS_DIR / "experiment13C_parameter_definitions.csv"
    out_r = RESULTS_DIR / "experiment13C_context_report.txt"
    out_j = RESULTS_DIR / "experiment13C_summary.json"

    fdf.to_csv(out_f, index=False)
    pdf.to_csv(out_p, index=False)
    out_r.write_text("\n".join(report), encoding="utf-8")

    summary = {
        "experiment": "Stage 3 Experiment 13C — trace physical severity parameters",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "target_functions": TARGET_FUNCTIONS,
        "function_definitions_found": int(len(fdf)),
        "referenced_args": sorted(referenced_args),
        "parameter_definition_rows": int(len(pdf)),
        "next_step": (
            "Select exactly one severity dimension and freeze its OOD value "
            "before running outcomes. Do not alter the Stage 3 gate."
        ),
    }
    out_j.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 130)
    print("STAGE 3 — EXPERIMENT 13C: TRACE PHYSICAL SEVERITY PARAMETERS")
    print("=" * 130)

    print("\nFUNCTION DEFINITIONS")
    print("-" * 130)
    if fdf.empty:
        print("No target function definitions found.")
    else:
        print(
            fdf[
                [
                    "function", "file", "line_start", "line_end",
                    "args_attributes", "numeric_literals"
                ]
            ].to_string(index=False)
        )

    print("\nREFERENCED ARGUMENTS")
    print("-" * 130)
    if referenced_args:
        for x in sorted(referenced_args):
            print(x)
    else:
        print("None found.")

    print("\nPARAMETER DEFINITIONS")
    print("-" * 130)
    if pdf.empty:
        print("No matching parameter definitions found.")
    else:
        print(
            pdf[
                [
                    "parameter", "file", "line", "kind",
                    "numeric_literals", "source"
                ]
            ].to_string(index=False)
        )

    print("\nOUTPUTS")
    print("-" * 130)
    print(out_f)
    print(out_p)
    print(out_r)
    print(out_j)

    print("\nIMPORTANT")
    print("-" * 130)
    print(
        "Audit only. Do not change the frozen Stage 3 gate or run OOD outcomes "
        "until the stress parameter/value has been fixed."
    )


if __name__ == "__main__":
    main()
