#!/usr/bin/env python
"""
Stage 3 Experiment 05 — Instrumented 15L Decision-Point Logging
==============================================================

Purpose
-------
Run the frozen Stage 2 Experiment 15L logic WITHOUT editing Stage 2 source code,
while tracing the exact local variables inside:

    15K_v2_context_preserving_direct_outcome_replanning.py :: run_episode

immediately after the first recovery step has been appended and before step 2
is executed.

This gives Stage 3 the verified post-action-1 decision state needed to learn:

    KEEP_PLAN  vs.  REPLAN

Safety
------
- Stage 2 Python files and models are never edited.
- Stage 2 CSV writes produced by the 15L rerun are redirected into Stage 3.
- The trace logger writes only under Stage 3/results and Stage 3/data.
- The frozen Stage 2 policy logic itself is unchanged.

How it works
------------
Python's tracing API observes local variables in the frozen 15K-v2 run_episode
function. As soon as the local `steps` list contains exactly one completed
step, this script snapshots compact JSON-serializable local state. It does not
change those locals or return values.

Run
---
From the Stage 3 repository:

    python experiments\\05_instrumented_15L_decision_point_logging.py

Optional dry audit:
    python experiments\\05_instrumented_15L_decision_point_logging.py --dry-run

Optional verbose tracing:
    python experiments\\05_instrumented_15L_decision_point_logging.py --verbose

Expected output
---------------
results/experiment05_instrumented_15L_console_redirects.json
results/experiment05_decision_point_snapshots.jsonl
data/experiment05_decision_point_flat.csv
results/experiment05_summary.json

Important
---------
This run may take roughly as long as the original Stage 2 Experiment 15L.
"""

from __future__ import annotations

import argparse
import builtins
import json
import math
import os
import runpy
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd


THIS_FILE = Path(__file__).resolve()
STAGE3_ROOT = THIS_FILE.parents[1]
DEFAULT_STAGE2_ROOT = STAGE3_ROOT.parent / "robot_recovery_stage2_kb_value_search"

RESULTS_DIR = STAGE3_ROOT / "results"
DATA_DIR = STAGE3_ROOT / "data"

TARGET_15L = "experiments/15L_final_multiseed_robustness_validation.py"
TARGET_15K_NAME = "15K_v2_context_preserving_direct_outcome_replanning.py"

SNAPSHOT_JSONL = RESULTS_DIR / "experiment05_decision_point_snapshots.jsonl"
FLAT_CSV = DATA_DIR / "experiment05_decision_point_flat.csv"
SUMMARY_JSON = RESULTS_DIR / "experiment05_summary.json"
REDIRECT_JSON = RESULTS_DIR / "experiment05_instrumented_15L_console_redirects.json"


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stage2-root", type=Path, default=DEFAULT_STAGE2_ROOT)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def is_simple_scalar(x: Any) -> bool:
    return (
        x is None
        or isinstance(x, (bool, int, float, str))
    )


def safe_scalar(x: Any):
    if x is None or isinstance(x, (bool, int, str)):
        return x
    if isinstance(x, float):
        if math.isfinite(x):
            return x
        return str(x)

    # numpy scalars without importing numpy directly
    if hasattr(x, "item"):
        try:
            y = x.item()
            if is_simple_scalar(y):
                return safe_scalar(y)
        except Exception:
            pass
    return None


def compact_value(x: Any, depth=0, max_depth=4, max_items=80):
    """
    Convert local values into compact JSON-safe structures.
    Skip modules, callables, classes, huge objects, simulator handles, etc.
    """
    if depth > max_depth:
        return None

    s = safe_scalar(x)
    if s is not None or x is None:
        return s

    if isinstance(x, ModuleType):
        return None
    if callable(x):
        return None
    if isinstance(x, Path):
        return str(x)

    if isinstance(x, dict):
        out = {}
        n = 0
        for k, v in x.items():
            if n >= max_items:
                break
            if not isinstance(k, (str, int, float, bool)):
                continue
            cv = compact_value(v, depth + 1, max_depth, max_items)
            if cv is not None:
                out[str(k)] = cv
                n += 1
        return out if out else None

    if isinstance(x, (list, tuple)):
        out = []
        for v in list(x)[:max_items]:
            cv = compact_value(v, depth + 1, max_depth, max_items)
            if cv is not None:
                out.append(cv)
        return out if out else None

    # numpy arrays / pandas-like values
    if hasattr(x, "tolist"):
        try:
            y = x.tolist()
            return compact_value(y, depth + 1, max_depth, max_items)
        except Exception:
            pass

    return None


def flatten(obj, prefix="", out=None):
    if out is None:
        out = {}

    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            flatten(v, key, out)
    elif isinstance(obj, list):
        # Keep short scalar vectors as indexed columns.
        if len(obj) <= 40 and all(is_simple_scalar(v) for v in obj):
            for i, v in enumerate(obj):
                out[f"{prefix}[{i}]"] = v
        else:
            out[prefix] = json.dumps(obj, ensure_ascii=False)
    else:
        out[prefix] = obj

    return out


def snapshot_locals(frame, line_no):
    local_copy = {}
    for name, value in frame.f_locals.items():
        if name.startswith("__"):
            continue
        cv = compact_value(value)
        if cv is not None:
            local_copy[name] = cv

    return {
        "captured_utc": now_utc(),
        "source_file": frame.f_code.co_filename,
        "function": frame.f_code.co_name,
        "line": line_no,
        "locals": local_copy,
    }


def main():
    args = parse_args()
    stage2_root = args.stage2_root.resolve()
    stage2_15l = stage2_root / TARGET_15L

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 112)
    print("STAGE 3 — EXPERIMENT 05: INSTRUMENTED 15L DECISION-POINT LOGGING")
    print("=" * 112)
    print(f"Stage 2 root: {stage2_root}")
    print(f"Frozen 15L runner: {stage2_15l}")
    print(f"Stage 3 output root: {STAGE3_ROOT}")

    if not stage2_15l.is_file():
        raise FileNotFoundError(stage2_15l)

    if args.dry_run:
        print("\nDRY RUN ONLY")
        print("No Stage 2 experiment will execute.")
        print("Target trace function:")
        print(f"  filename endswith: {TARGET_15K_NAME}")
        print("  function: run_episode")
        print("  trigger: local `steps` has length exactly 1")
        return 0

    # ---------------------------------------------------------------------
    # Redirect pandas CSV writes that would otherwise land in frozen Stage 2.
    # ---------------------------------------------------------------------
    redirect_log = []
    original_to_csv = pd.DataFrame.to_csv

    redirected_dir = RESULTS_DIR / "experiment05_stage2_rerun_outputs"
    redirected_dir.mkdir(parents=True, exist_ok=True)

    def redirected_to_csv(self, path_or_buf=None, *a, **kw):
        target = path_or_buf
        if isinstance(target, (str, os.PathLike, Path)):
            p = Path(target)
            try:
                resolved = p.resolve()
            except Exception:
                resolved = p

            try:
                inside_stage2 = resolved.is_relative_to(stage2_root)
            except AttributeError:
                try:
                    resolved.relative_to(stage2_root)
                    inside_stage2 = True
                except Exception:
                    inside_stage2 = False

            if inside_stage2:
                new_path = redirected_dir / resolved.name
                redirect_log.append({
                    "original": str(resolved),
                    "redirected": str(new_path),
                })
                if args.verbose:
                    print(f"[REDIRECT CSV] {resolved} -> {new_path}")
                target = new_path

        return original_to_csv(self, target, *a, **kw)

    pd.DataFrame.to_csv = redirected_to_csv

    # ---------------------------------------------------------------------
    # Trace 15K-v2 run_episode.
    # Capture once per function invocation, when first completed step exists.
    # ---------------------------------------------------------------------
    snapshots = []
    captured_frames = set()

    def tracer(frame, event, arg):
        try:
            filename = Path(frame.f_code.co_filename).name
        except Exception:
            return tracer

        if filename != TARGET_15K_NAME:
            return tracer

        if frame.f_code.co_name != "run_episode":
            return tracer

        frame_id = id(frame)

        if event == "line" and frame_id not in captured_frames:
            steps = frame.f_locals.get("steps")
            if isinstance(steps, list) and len(steps) == 1:
                snap = snapshot_locals(frame, frame.f_lineno)
                snapshots.append(snap)
                captured_frames.add(frame_id)

                if args.verbose:
                    seed = snap["locals"].get("seed")
                    triple = snap["locals"].get("triple")
                    print(
                        f"[CAPTURE] #{len(snapshots)} "
                        f"seed={seed} triple={triple} line={frame.f_lineno}"
                    )

        if event == "return":
            captured_frames.discard(frame_id)

        return tracer

    # ---------------------------------------------------------------------
    # Execute original 15L under trace, preserving policy logic.
    # ---------------------------------------------------------------------
    old_argv = sys.argv[:]
    old_trace = sys.gettrace()
    run_error = None

    try:
        # Avoid forwarding wrapper flags into Stage 2 argparse.
        sys.argv = [str(stage2_15l)]
        sys.settrace(tracer)

        print("\nRunning frozen Stage 2 Experiment 15L under read-only instrumentation...")
        print("This may take a while.\n")

        runpy.run_path(str(stage2_15l), run_name="__main__")

    except SystemExit as e:
        # argparse/main scripts often terminate with SystemExit(0).
        if e.code not in (0, None):
            run_error = f"SystemExit({e.code})"
    except Exception as e:
        run_error = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        sys.settrace(old_trace)
        sys.argv = old_argv
        pd.DataFrame.to_csv = original_to_csv

    # ---------------------------------------------------------------------
    # Persist raw snapshots.
    # ---------------------------------------------------------------------
    with SNAPSHOT_JSONL.open("w", encoding="utf-8") as f:
        for s in snapshots:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    flat_rows = []
    for i, s in enumerate(snapshots):
        row = {
            "stage3_trace_id": i,
            "captured_utc": s["captured_utc"],
            "source_file": s["source_file"],
            "function": s["function"],
            "line": s["line"],
        }
        flatten(s["locals"], "local", row)
        flat_rows.append(row)

    flat_df = pd.DataFrame(flat_rows)
    flat_df.to_csv(FLAT_CSV, index=False)

    REDIRECT_JSON.write_text(
        json.dumps(redirect_log, indent=2),
        encoding="utf-8",
    )

    # ---------------------------------------------------------------------
    # Assess whether trace produced the expected episode surface.
    # ---------------------------------------------------------------------
    expected_min = 250  # tolerate some errored episodes but expect ~300
    enough_snapshots = len(snapshots) >= expected_min

    # Look for identity/state signals in flattened columns.
    columns = list(flat_df.columns)
    low_cols = [c.lower() for c in columns]

    has_seed = any("seed" in c for c in low_cols)
    has_failure = any("failure" in c or "triple" in c for c in low_cols)
    has_state = any(
        x in c
        for c in low_cols
        for x in [
            "episode_state",
            "state_change",
            "no_progress",
            "estimated_shift",
            "ik_failed",
            "visibility",
            "clearance",
            "lidar",
            "history",
            "context",
        ]
    )
    has_plan = any(
        x in c
        for c in low_cols
        for x in ["best3", "sequence", "plan", "prob", "score", "horizon"]
    )

    ready_for_merge = bool(
        enough_snapshots and has_seed and has_failure and (has_state or has_plan)
    )

    summary = {
        "experiment": "Stage 3 Experiment 05 — Instrumented 15L Decision-Point Logging",
        "timestamp_utc": now_utc(),
        "stage2_runner": str(stage2_15l),
        "run_error": run_error,
        "snapshots_captured": len(snapshots),
        "expected_minimum_snapshots": expected_min,
        "redirected_stage2_csv_writes": len(redirect_log),
        "flat_columns": columns,
        "signals": {
            "has_seed_identity": has_seed,
            "has_failure_identity": has_failure,
            "has_state_like_information": has_state,
            "has_plan_like_information": has_plan,
        },
        "ready_for_merge": ready_for_merge,
        "outputs": {
            "raw_snapshots_jsonl": str(SNAPSHOT_JSONL),
            "flat_decision_points_csv": str(FLAT_CSV),
            "redirect_log": str(REDIRECT_JSON),
            "rerun_outputs_dir": str(redirected_dir),
        },
    }

    SUMMARY_JSON.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nINSTRUMENTATION SUMMARY")
    print("-" * 112)
    print(f"Run error:                    {run_error}")
    print(f"Decision snapshots captured:  {len(snapshots)}")
    print(f"Stage 2 CSV writes redirected:{len(redirect_log)}")
    print(f"Seed identity found:          {has_seed}")
    print(f"Failure identity found:       {has_failure}")
    print(f"State-like data found:        {has_state}")
    print(f"Plan-like data found:         {has_plan}")
    print(f"READY FOR MERGE:              {ready_for_merge}")

    print("\nOUTPUTS")
    print("-" * 112)
    print(SNAPSHOT_JSONL)
    print(FLAT_CSV)
    print(REDIRECT_JSON)
    print(SUMMARY_JSON)
    print(redirected_dir)

    if run_error:
        print(
            "\nThe frozen 15L run raised an error. The trace files were still "
            "saved. Paste this console output before proceeding."
        )
        return 1

    if ready_for_merge:
        print(
            "\nExperiment 05 succeeded. The next step is to merge these verified "
            "decision-point snapshots with the 300 paired KEEP/REPLAN outcomes "
            "and build the leakage-safe Stage 3 training table."
        )
    else:
        print(
            "\nExperiment 05 completed, but the trace did not expose enough "
            "decision-state information. Inspect the flat CSV columns before "
            "training any gate."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
