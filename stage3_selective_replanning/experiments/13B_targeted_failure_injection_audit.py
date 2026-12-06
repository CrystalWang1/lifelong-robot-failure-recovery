#!/usr/bin/env python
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

FAILURES = [
    "TRANSIENT_ACTUATOR_JAM",
    "TRANSIENT_IK_FAILURE",
    "POST_GRASP_OBJECT_LOSS",
    "POST_PLAN_TARGET_DISPLACEMENT",
]

MUTATION_HINTS = [
    "position", "pose", "shift", "displacement", "offset", "target",
    "object", "joint", "ik", "jam", "reset", "teleport", "base",
    "move", "delta", "noise", "perturb", "failure",
]


def py_files(root: Path):
    return sorted(
        p for p in root.rglob("*.py")
        if ".venv" not in p.parts and "__pycache__" not in p.parts
    )


def context(lines, line_no, radius=12):
    lo = max(1, line_no - radius)
    hi = min(len(lines), line_no + radius)
    return "\n".join(f"{i:05d}: {lines[i-1]}" for i in range(lo, hi + 1))


def get_parent_map(tree):
    parent = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parent[child] = node
    return parent


def enclosing_function(node, parent):
    cur = node
    while cur in parent:
        cur = parent[cur]
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return cur
    return None


def num_literals(node):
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


def target_names(node, text):
    if isinstance(node, ast.Assign):
        targets = node.targets
    elif isinstance(node, ast.AnnAssign):
        targets = [node.target]
    elif isinstance(node, ast.AugAssign):
        targets = [node.target]
    else:
        return []
    out = []
    for t in targets:
        if isinstance(t, ast.Name):
            out.append(t.id)
        elif isinstance(t, ast.Attribute):
            out.append(t.attr)
        else:
            out.append(ast.get_source_segment(text, t) or "<complex>")
    return out


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    exact_rows = []
    param_rows = []
    report = []

    for path in py_files(STAGE2_ROOT):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if not any(f in text for f in FAILURES):
            continue

        lines = text.splitlines()
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue

        parent = get_parent_map(tree)

        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node.value in FAILURES
            ):
                continue

            fn = enclosing_function(node, parent)
            fn_name = fn.name if fn else "<module>"
            fn_start = fn.lineno if fn else 1
            fn_end = getattr(fn, "end_lineno", len(lines)) if fn else len(lines)

            exact_rows.append({
                "file": str(path.relative_to(STAGE2_ROOT)),
                "line": node.lineno,
                "failure": node.value,
                "enclosing_function": fn_name,
                "function_start": fn_start,
                "function_end": fn_end,
                "context": context(lines, node.lineno, radius=10),
            })

            report.append("=" * 120)
            report.append(
                f"{path.relative_to(STAGE2_ROOT)}:{node.lineno} "
                f"| {node.value} | function={fn_name}"
            )
            report.append("=" * 120)
            report.append(context(lines, node.lineno, radius=18))
            report.append("")

            if fn:
                for sub in ast.walk(fn):
                    if isinstance(sub, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                        seg = ast.get_source_segment(text, sub) or ""
                        seg_low = seg.lower()
                        nums = num_literals(sub)
                        names = target_names(sub, text)
                        if not (nums or any(h in seg_low for h in MUTATION_HINTS)):
                            continue

                        param_rows.append({
                            "file": str(path.relative_to(STAGE2_ROOT)),
                            "failure": node.value,
                            "enclosing_function": fn_name,
                            "line": sub.lineno,
                            "kind": "assignment",
                            "targets": ";".join(names),
                            "numeric_literals": ";".join(map(str, nums)),
                            "source": seg.replace("\n", " "),
                            "local_context": context(lines, sub.lineno, radius=4),
                        })

                    elif isinstance(sub, ast.Call):
                        seg = ast.get_source_segment(text, sub) or ""
                        seg_low = seg.lower()
                        if any(tok in seg_low for tok in [
                            "uniform", "normal", "random", "choice",
                            "reset", "position", "pose", "joint",
                            "target", "shift", "displacement", "object"
                        ]):
                            param_rows.append({
                                "file": str(path.relative_to(STAGE2_ROOT)),
                                "failure": node.value,
                                "enclosing_function": fn_name,
                                "line": sub.lineno,
                                "kind": "call",
                                "targets": "",
                                "numeric_literals": ";".join(map(str, num_literals(sub))),
                                "source": seg.replace("\n", " "),
                                "local_context": context(lines, sub.lineno, radius=4),
                            })

    exact_df = pd.DataFrame(exact_rows)
    param_df = pd.DataFrame(param_rows)

    if not param_df.empty:
        param_df = param_df.drop_duplicates(
            subset=["file", "failure", "enclosing_function", "line", "kind", "source"]
        ).sort_values(["failure", "file", "line"])

    out_exact = RESULTS_DIR / "experiment13B_exact_failure_occurrences.csv"
    out_params = RESULTS_DIR / "experiment13B_enclosing_function_parameters.csv"
    out_report = RESULTS_DIR / "experiment13B_context_report.txt"
    out_summary = RESULTS_DIR / "experiment13B_summary.json"

    exact_df.to_csv(out_exact, index=False)
    param_df.to_csv(out_params, index=False)
    out_report.write_text("\n".join(report), encoding="utf-8")

    summary = {
        "experiment": "Stage 3 Experiment 13B — targeted failure-injection audit",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "exact_occurrences": int(len(exact_df)),
        "candidate_parameter_rows": int(len(param_df)),
        "failures_found": sorted(exact_df["failure"].unique().tolist()) if not exact_df.empty else [],
        "next_step": (
            "Use exact failure-injection context to select one physically meaningful "
            "severity parameter for a frozen-gate OOD stress test."
        ),
    }
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 126)
    print("STAGE 3 — EXPERIMENT 13B: TARGETED FAILURE-INJECTION PARAMETER AUDIT")
    print("=" * 126)
    print(f"Exact failure-label occurrences: {len(exact_df)}")
    print(f"Candidate parameter rows:       {len(param_df)}")

    print("\nEXACT FAILURE LOCATIONS")
    print("-" * 126)
    if exact_df.empty:
        print("No exact failure labels found.")
    else:
        print(exact_df[["file", "line", "failure", "enclosing_function"]].to_string(index=False))

    print("\nTOP TARGETED PARAMETER CANDIDATES")
    print("-" * 126)
    if param_df.empty:
        print("No targeted candidates found.")
    else:
        show = ["failure", "file", "line", "kind", "targets", "numeric_literals", "source"]
        print(param_df[show].head(80).to_string(index=False))

    print("\nOUTPUTS")
    print("-" * 126)
    print(out_exact)
    print(out_params)
    print(out_report)
    print(out_summary)

    print("\nIMPORTANT")
    print("-" * 126)
    print("Audit only. Do not modify the frozen Stage 3 gate.")


if __name__ == "__main__":
    main()
