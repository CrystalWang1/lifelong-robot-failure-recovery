#!/usr/bin/env python
"""
Stage 3 Experiment 04 — Stage 2 Logging Hook Audit
==================================================

Purpose
-------
Experiment 03 established that no existing Stage 2 CSV contains a safely
mergeable, high-coverage post-step-1 decision state for the 300 paired
Experiment 15L episodes.

Before re-running Stage 2 with additional logging, this audit inspects the
frozen Stage 2 source code to identify the exact functions, variables, loops,
and CSV-writing locations used by:

    15J_direct_sequence_outcome_model.py
    15K_v2_context_preserving_direct_outcome_replanning.py
    15L_final_multiseed_robustness_validation.py

The script does NOT modify Stage 2. It produces a structured report that tells
us where to instrument a Stage 3-only copy/wrapper next.

Run
---
python experiments\\04_stage2_logging_hook_audit.py

Optional:
python experiments\\04_stage2_logging_hook_audit.py --show-source-context

Outputs
-------
results/experiment04_function_inventory.csv
results/experiment04_symbol_hits.csv
results/experiment04_logging_hook_audit.json
results/experiment04_logging_hook_report.txt
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


THIS_FILE = Path(__file__).resolve()
STAGE3_ROOT = THIS_FILE.parents[1]
DEFAULT_STAGE2_ROOT = STAGE3_ROOT.parent / "robot_recovery_stage2_kb_value_search"
RESULTS_DIR = STAGE3_ROOT / "results"

TARGET_FILES = [
    "experiments/15J_direct_sequence_outcome_model.py",
    "experiments/15K_v2_context_preserving_direct_outcome_replanning.py",
    "experiments/15L_final_multiseed_robustness_validation.py",
]

SEARCH_TERMS = [
    # execution / episode
    "run_episode",
    "run_trial",
    "episode",
    "trial",
    "execute",
    "step",
    "first_action",
    "action",
    # state / history
    "state",
    "history",
    "feature",
    "observation",
    "build_state",
    "context",
    # planning / scoring
    "plan",
    "sequence",
    "score",
    "predict",
    "prob",
    "margin",
    "confidence",
    "horizon",
    "replan",
    # results/logging
    "rows",
    "records",
    "append",
    "to_csv",
    "DataFrame",
    "csv",
    # identities
    "seed",
    "seed_base",
    "trial",
    "failure1",
    "failure2",
    "failure3",
]

DECISION_SIGNAL_PATTERNS = [
    r"state",
    r"history",
    r"observation",
    r"feature",
    r"plan",
    r"sequence",
    r"score",
    r"predict",
    r"prob",
    r"margin",
    r"confidence",
    r"horizon",
    r"replan",
    r"action",
    r"step",
]

WRITE_PATTERNS = [
    r"to_csv",
    r"csv\.writer",
    r"csv\.DictWriter",
    r"DataFrame",
    r"append",
]

IDENTITY_PATTERNS = [
    r"seed",
    r"trial",
    r"failure1",
    r"failure2",
    r"failure3",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stage2-root", type=Path, default=DEFAULT_STAGE2_ROOT)
    p.add_argument("--show-source-context", action="store_true")
    return p.parse_args()


def safe_unparse(node):
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def get_source_segment(lines, start, end, pad=2):
    lo = max(1, start - pad)
    hi = min(len(lines), end + pad)
    return "\n".join(
        f"{i:04d}: {lines[i-1]}"
        for i in range(lo, hi + 1)
    )


class FunctionVisitor(ast.NodeVisitor):
    def __init__(self):
        self.functions = []
        self.calls = []
        self.assignments = []

    def visit_FunctionDef(self, node):
        args = [a.arg for a in node.args.args]
        self.functions.append({
            "function": node.name,
            "start_line": node.lineno,
            "end_line": getattr(node, "end_lineno", node.lineno),
            "args": ", ".join(args),
            "n_args": len(args),
        })
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node):
        args = [a.arg for a in node.args.args]
        self.functions.append({
            "function": node.name,
            "start_line": node.lineno,
            "end_line": getattr(node, "end_lineno", node.lineno),
            "args": ", ".join(args),
            "n_args": len(args),
        })
        self.generic_visit(node)

    def visit_Call(self, node):
        self.calls.append({
            "line": node.lineno,
            "call": safe_unparse(node.func),
            "expr": safe_unparse(node),
        })
        self.generic_visit(node)

    def visit_Assign(self, node):
        targets = ", ".join(safe_unparse(t) for t in node.targets)
        self.assignments.append({
            "line": node.lineno,
            "targets": targets,
            "value": safe_unparse(node.value),
        })
        self.generic_visit(node)


def scan_symbol_hits(path: Path, source: str):
    rows = []
    lines = source.splitlines()

    for lineno, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        matched = []
        for term in SEARCH_TERMS:
            if re.search(rf"\b{re.escape(term)}\b", line, flags=re.I):
                matched.append(term)

        if not matched:
            continue

        categories = []
        low = line.lower()
        if any(re.search(p, low) for p in DECISION_SIGNAL_PATTERNS):
            categories.append("DECISION_SIGNAL")
        if any(re.search(p, low) for p in WRITE_PATTERNS):
            categories.append("WRITE_OR_RECORD")
        if any(re.search(p, low) for p in IDENTITY_PATTERNS):
            categories.append("IDENTITY")

        rows.append({
            "file": path.name,
            "line": lineno,
            "matched_terms": " | ".join(sorted(set(matched))),
            "categories": " | ".join(categories),
            "source": stripped[:500],
        })
    return rows


def rank_hook_candidates(function_rows, symbol_rows):
    scores = []

    by_file_func = {}
    for f in function_rows:
        by_file_func.setdefault(f["file"], []).append(f)

    for row in symbol_rows:
        score = 0
        cats = row["categories"]
        src = row["source"].lower()

        if "DECISION_SIGNAL" in cats:
            score += 3
        if "WRITE_OR_RECORD" in cats:
            score += 3
        if "IDENTITY" in cats:
            score += 2

        if "replan" in src:
            score += 4
        if "first_action" in src or "step == 1" in src or "step_idx" in src:
            score += 4
        if "to_csv" in src:
            score += 5
        if "append" in src:
            score += 2
        if "score" in src or "predict" in src:
            score += 2
        if "state" in src or "history" in src:
            score += 2

        containing = None
        for f in by_file_func.get(row["file"], []):
            if f["start_line"] <= row["line"] <= f["end_line"]:
                containing = f["function"]
                break

        scores.append({
            **row,
            "hook_score": score,
            "containing_function": containing,
        })

    scores.sort(key=lambda r: (r["hook_score"], r["file"], -r["line"]), reverse=True)
    return scores


def main():
    args = parse_args()
    stage2 = args.stage2_root.resolve()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 110)
    print("STAGE 3 — EXPERIMENT 04: STAGE 2 LOGGING HOOK AUDIT")
    print("=" * 110)
    print(f"Stage 2 root: {stage2}")

    function_rows = []
    symbol_rows = []
    parsed_files = []

    source_cache = {}

    for rel in TARGET_FILES:
        path = stage2 / rel
        if not path.is_file():
            print(f"[MISSING] {path}")
            continue

        print(f"[FOUND]   {path}")
        source = path.read_text(encoding="utf-8", errors="ignore")
        source_cache[path.name] = source
        lines = source.splitlines()

        try:
            tree = ast.parse(source, filename=str(path))
        except SyntaxError as e:
            print(f"  SyntaxError: {e}")
            continue

        v = FunctionVisitor()
        v.visit(tree)

        for f in v.functions:
            function_rows.append({
                "file": path.name,
                **f,
            })

        symbol_rows.extend(scan_symbol_hits(path, source))
        parsed_files.append(str(path))

    if not parsed_files:
        raise RuntimeError("None of the target Stage 2 scripts could be parsed.")

    ranked = rank_hook_candidates(function_rows, symbol_rows)

    functions_df = pd.DataFrame(function_rows)
    symbols_df = pd.DataFrame(ranked)

    function_path = RESULTS_DIR / "experiment04_function_inventory.csv"
    symbol_path = RESULTS_DIR / "experiment04_symbol_hits.csv"
    functions_df.to_csv(function_path, index=False)
    symbols_df.to_csv(symbol_path, index=False)

    # Summarize likely hook functions.
    function_scores = {}
    for r in ranked:
        fn = r["containing_function"] or "<module>"
        key = (r["file"], fn)
        function_scores.setdefault(key, {
            "file": r["file"],
            "function": fn,
            "score": 0,
            "decision_hits": 0,
            "write_hits": 0,
            "identity_hits": 0,
            "top_lines": [],
        })
        rec = function_scores[key]
        rec["score"] += r["hook_score"]
        if "DECISION_SIGNAL" in r["categories"]:
            rec["decision_hits"] += 1
        if "WRITE_OR_RECORD" in r["categories"]:
            rec["write_hits"] += 1
        if "IDENTITY" in r["categories"]:
            rec["identity_hits"] += 1
        if len(rec["top_lines"]) < 8 and r["hook_score"] >= 5:
            rec["top_lines"].append({
                "line": r["line"],
                "source": r["source"],
                "score": r["hook_score"],
            })

    function_rank = sorted(
        function_scores.values(),
        key=lambda x: x["score"],
        reverse=True,
    )

    # Identify concrete likely logging fields from symbol/source names.
    likely_fields = set()
    field_patterns = [
        r"\b(seed_set|seed_base|seed|trial)\b",
        r"\b(failure1|failure2|failure3)\b",
        r"\b(first_action|action|executed_action)\b",
        r"\b(state|next_state|observed_state|current_state)\b",
        r"\b(history|context)\b",
        r"\b(plan|remaining_plan|sequence)\b",
        r"\b(score|plan_score|margin|confidence|prob)\b",
        r"\b(horizon|remaining_horizon)\b",
    ]
    for r in ranked:
        for pat in field_patterns:
            for m in re.finditer(pat, r["source"], flags=re.I):
                likely_fields.add(m.group(1))

    summary = {
        "experiment": "Stage 3 Experiment 04 — Stage 2 Logging Hook Audit",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage2_root": str(stage2),
        "parsed_files": parsed_files,
        "n_functions": len(function_rows),
        "n_symbol_hits": len(ranked),
        "top_hook_functions": function_rank[:20],
        "likely_logging_fields_seen_in_source": sorted(likely_fields),
        "recommended_next_step": (
            "Create a Stage 3-only instrumented runner that imports or copies "
            "the frozen 15L/15K-v2 policy logic unchanged, and logs the verified "
            "post-action-1 state plus plan/confidence variables at the exact "
            "KEEP-vs-REPLAN decision point. Reproduce the 300-episode Stage 2 "
            "benchmark before using the new log for Stage 3 training."
        ),
    }

    summary_path = RESULTS_DIR / "experiment04_logging_hook_audit.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report_lines = []
    report_lines.append("STAGE 3 EXPERIMENT 04 — LOGGING HOOK AUDIT")
    report_lines.append("=" * 78)
    report_lines.append("")
    report_lines.append("TARGET SCRIPTS")
    for p in parsed_files:
        report_lines.append(f"  {p}")

    report_lines.append("")
    report_lines.append("TOP CANDIDATE FUNCTIONS / MODULE BLOCKS")
    report_lines.append("-" * 78)
    for rec in function_rank[:15]:
        report_lines.append(
            f"{rec['file']} :: {rec['function']} "
            f"[score={rec['score']}, decision={rec['decision_hits']}, "
            f"write={rec['write_hits']}, identity={rec['identity_hits']}]"
        )
        for x in rec["top_lines"][:5]:
            report_lines.append(
                f"    L{x['line']}: {x['source']}"
            )

    report_lines.append("")
    report_lines.append("LIKELY FIELDS SEEN")
    report_lines.append("-" * 78)
    for f in sorted(likely_fields):
        report_lines.append(f"  {f}")

    report_lines.append("")
    report_lines.append("RECOMMENDED NEXT STEP")
    report_lines.append("-" * 78)
    report_lines.append(
        "Build a Stage 3-only instrumented rerun. Keep Stage 2 policy logic "
        "frozen. Add logging immediately after verified action 1 and before "
        "the KEEP/REPLAN branch. Log episode identity, failure order, observed "
        "post-action state/history, current remaining plan, candidate replan, "
        "plan scores/probabilities/margins if available, and eventual outcomes."
    )

    if args.show_source_context:
        report_lines.append("")
        report_lines.append("TOP SOURCE CONTEXT")
        report_lines.append("-" * 78)
        for r in ranked[:25]:
            src = source_cache.get(r["file"], "")
            lines = src.splitlines()
            lo = max(1, r["line"] - 2)
            hi = min(len(lines), r["line"] + 2)
            report_lines.append(
                f"\n{r['file']} :: {r['containing_function']} :: L{r['line']} "
                f"(score={r['hook_score']})"
            )
            for i in range(lo, hi + 1):
                report_lines.append(f"{i:04d}: {lines[i-1]}")

    report_path = RESULTS_DIR / "experiment04_logging_hook_report.txt"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print("\nTOP HOOK CANDIDATES")
    print("-" * 110)
    for rec in function_rank[:10]:
        print(
            f"{rec['file']:<52} "
            f"{rec['function']:<35} "
            f"score={rec['score']}"
        )
        for x in rec["top_lines"][:3]:
            print(f"    L{x['line']}: {x['source'][:120]}")

    print("\nLIKELY LOGGING FIELDS SEEN")
    print("-" * 110)
    print(", ".join(sorted(likely_fields)) if likely_fields else "None")

    print("\nOUTPUTS")
    print("-" * 110)
    print(function_path)
    print(symbol_path)
    print(summary_path)
    print(report_path)

    print(
        "\nExperiment 04 complete. Paste the TOP HOOK CANDIDATES section here; "
        "the next script can then instrument the exact Stage 2 decision point "
        "without changing the frozen policy."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
