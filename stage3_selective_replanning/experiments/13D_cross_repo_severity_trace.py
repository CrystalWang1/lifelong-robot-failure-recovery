#!/usr/bin/env python
"""
Stage 3 Experiment 13D — Cross-Repository Severity Trace
========================================================

Purpose
-------
Experiment 13C found no definitions of:
    sample_post_grasp_loss
    sample_target_displacement
inside the Stage 2 repository.

That strongly suggests `mod` in:
    experiments/07_live_compound_execution.py
comes from another module/repository, most likely Stage 1.

This audit:
1. inspects the imports and assignments that create `mod` in 07_live_compound_execution.py;
2. searches BOTH Stage 2 and Stage 1 repositories for exact definitions of
   sample_post_grasp_loss and sample_target_displacement;
3. extracts the enclosing source, args.* parameters, numeric literals, and
   argparse defaults;
4. does NOT modify or run any experiment.

Outputs
-------
results/experiment13D_mod_origin.csv
results/experiment13D_function_definitions.csv
results/experiment13D_parameter_definitions.csv
results/experiment13D_context_report.txt
results/experiment13D_summary.json

Run
---
python experiments\\13D_cross_repo_severity_trace.py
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
STAGE1_ROOT = ROBOT_ROOT / "pybullet_failure_recover_mir250_ur5"

TARGET_07 = STAGE2_ROOT / "experiments" / "07_live_compound_execution.py"
RESULTS_DIR = STAGE3_ROOT / "results"

TARGET_FUNCTIONS = [
    "sample_post_grasp_loss",
    "sample_target_displacement",
]


def context(lines, line_no, radius=10):
    lo = max(1, line_no - radius)
    hi = min(len(lines), line_no + radius)
    return "\n".join(f"{i:05d}: {lines[i-1]}" for i in range(lo, hi + 1))


def py_files(root: Path):
    if not root.exists():
        return []
    return sorted(
        p for p in root.rglob("*.py")
        if ".venv" not in p.parts and "__pycache__" not in p.parts
    )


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


def audit_mod_origin():
    if not TARGET_07.is_file():
        raise FileNotFoundError(TARGET_07)

    text = TARGET_07.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    tree = ast.parse(text)
    rows = []

    for node in ast.walk(tree):
        # imports mentioning likely module loader / mod name
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            seg = source_of(text, node)
            low = seg.lower()
            if "mod" in low or "importlib" in low or "stage1" in low:
                rows.append({
                    "kind": "import",
                    "line": node.lineno,
                    "source": seg,
                    "context": context(lines, node.lineno, 6),
                })

        # assignments to mod
        elif isinstance(node, ast.Assign):
            names = []
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names.append(t.id)
                elif isinstance(t, ast.Attribute):
                    names.append(t.attr)
            if "mod" in names:
                rows.append({
                    "kind": "assignment_to_mod",
                    "line": node.lineno,
                    "source": source_of(text, node),
                    "context": context(lines, node.lineno, 10),
                })

        # calls that may dynamically load modules
        elif isinstance(node, ast.Call):
            seg = source_of(text, node)
            low = seg.lower()
            if any(x in low for x in [
                "import_module",
                "spec_from_file_location",
                "module_from_spec",
                "exec_module",
            ]):
                rows.append({
                    "kind": "dynamic_import_call",
                    "line": node.lineno,
                    "source": seg,
                    "context": context(lines, node.lineno, 8),
                })

    return pd.DataFrame(rows)


def find_function_defs():
    rows = []
    report = []

    for repo_name, root in [("Stage2", STAGE2_ROOT), ("Stage1", STAGE1_ROOT)]:
        for path in py_files(root):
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

                row = {
                    "repo": repo_name,
                    "file": str(path.relative_to(root)),
                    "function": node.name,
                    "line_start": node.lineno,
                    "line_end": getattr(node, "end_lineno", node.lineno),
                    "args_attributes": ";".join(sorted(set(attrs))),
                    "numeric_literals": ";".join(map(str, numeric_literals(node))),
                    "source": ast.get_source_segment(text, node) or "",
                }
                rows.append(row)

                report.append("=" * 130)
                report.append(
                    f"{repo_name} | {path.relative_to(root)} | {node.name} | "
                    f"lines {node.lineno}-{getattr(node, 'end_lineno', node.lineno)}"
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

    return pd.DataFrame(rows), report


def find_parameter_defs(function_df):
    referenced = set()
    if not function_df.empty:
        for cell in function_df["args_attributes"].fillna(""):
            referenced.update(x for x in str(cell).split(";") if x)

    rows = []

    for repo_name, root in [("Stage2", STAGE2_ROOT), ("Stage1", STAGE1_ROOT)]:
        for path in py_files(root):
            text = path.read_text(encoding="utf-8", errors="ignore")
            if not referenced or not any(x in text for x in referenced):
                continue

            lines = text.splitlines()
            try:
                tree = ast.parse(text)
            except SyntaxError:
                continue

            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    func = node.func
                    if isinstance(func, ast.Attribute) and func.attr == "add_argument":
                        seg = source_of(text, node)
                        matched = [
                            a for a in referenced
                            if f"--{a.replace('_','-')}" in seg
                            or f"--{a}" in seg
                        ]
                        if matched:
                            rows.append({
                                "repo": repo_name,
                                "parameter": ";".join(sorted(matched)),
                                "file": str(path.relative_to(root)),
                                "line": node.lineno,
                                "kind": "argparse",
                                "numeric_literals": ";".join(map(str, numeric_literals(node))),
                                "source": seg,
                                "context": context(lines, node.lineno, 5),
                            })

    return pd.DataFrame(rows), sorted(referenced)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    mod_df = audit_mod_origin()
    fdf, report = find_function_defs()
    pdf, referenced = find_parameter_defs(fdf)

    out_mod = RESULTS_DIR / "experiment13D_mod_origin.csv"
    out_f = RESULTS_DIR / "experiment13D_function_definitions.csv"
    out_p = RESULTS_DIR / "experiment13D_parameter_definitions.csv"
    out_r = RESULTS_DIR / "experiment13D_context_report.txt"
    out_j = RESULTS_DIR / "experiment13D_summary.json"

    mod_df.to_csv(out_mod, index=False)
    fdf.to_csv(out_f, index=False)
    pdf.to_csv(out_p, index=False)

    report2 = []
    report2.append("MOD ORIGIN AUDIT")
    report2.append("=" * 130)
    if mod_df.empty:
        report2.append("No mod-origin rows found.")
    else:
        for _, r in mod_df.iterrows():
            report2.append("")
            report2.append(f"{r['kind']} @ line {r['line']}")
            report2.append(r["context"])
    report2.append("")
    report2.extend(report)
    out_r.write_text("\n".join(report2), encoding="utf-8")

    summary = {
        "experiment": "Stage 3 Experiment 13D — cross-repository severity trace",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage1_root_exists": STAGE1_ROOT.exists(),
        "stage2_root_exists": STAGE2_ROOT.exists(),
        "mod_origin_rows": int(len(mod_df)),
        "function_definitions_found": int(len(fdf)),
        "referenced_args": referenced,
        "parameter_definition_rows": int(len(pdf)),
        "next_step": (
            "Choose one physical severity parameter/value only after identifying "
            "the exact function implementation and default range."
        ),
    }
    out_j.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 130)
    print("STAGE 3 — EXPERIMENT 13D: CROSS-REPOSITORY SEVERITY TRACE")
    print("=" * 130)

    print("\nMOD ORIGIN")
    print("-" * 130)
    if mod_df.empty:
        print("No mod-origin rows found.")
    else:
        print(mod_df[["kind", "line", "source"]].to_string(index=False))

    print("\nFUNCTION DEFINITIONS")
    print("-" * 130)
    if fdf.empty:
        print("No target function definitions found in Stage 1 or Stage 2.")
    else:
        print(
            fdf[
                [
                    "repo", "file", "function", "line_start", "line_end",
                    "args_attributes", "numeric_literals"
                ]
            ].to_string(index=False)
        )

    print("\nREFERENCED ARGUMENTS")
    print("-" * 130)
    if referenced:
        for x in referenced:
            print(x)
    else:
        print("None.")

    print("\nPARAMETER DEFINITIONS")
    print("-" * 130)
    if pdf.empty:
        print("No matching argparse definitions found.")
    else:
        print(
            pdf[
                [
                    "repo", "parameter", "file", "line",
                    "numeric_literals", "source"
                ]
            ].to_string(index=False)
        )

    print("\nOUTPUTS")
    print("-" * 130)
    print(out_mod)
    print(out_f)
    print(out_p)
    print(out_r)
    print(out_j)

    print("\nIMPORTANT")
    print("-" * 130)
    print("Audit only. Do not modify the frozen Stage 3 gate.")


if __name__ == "__main__":
    main()
