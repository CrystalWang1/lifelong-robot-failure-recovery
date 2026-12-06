#!/usr/bin/env python
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


THIS_FILE = Path(__file__).resolve()
STAGE3_ROOT = THIS_FILE.parents[1]
DEFAULT_STAGE2_ROOT = STAGE3_ROOT.parent / "robot_recovery_stage2_kb_value_search"

RESULTS_DIR = STAGE3_ROOT / "results"
DATA_DIR = STAGE3_ROOT / "data"
CLONE_ROOT = STAGE3_ROOT / "_stage2_instrumented_clone"

TARGET_15K_REL = Path("experiments") / "15K_v2_context_preserving_direct_outcome_replanning.py"
TARGET_15L_REL = Path("experiments") / "15L_final_multiseed_robustness_validation.py"

JSONL_PATH = RESULTS_DIR / "experiment05B_decision_point_snapshots.jsonl"
FLAT_PATH = DATA_DIR / "experiment05B_decision_point_flat.csv"
SUMMARY_PATH = RESULTS_DIR / "experiment05B_summary.json"
STDOUT_PATH = RESULTS_DIR / "experiment05B_15L_stdout.txt"

REFERENCE = {
    "n": 300,
    "j_rate": 0.830,
    "k_rate": 0.8466666666666667,
    "both_success": 203,
    "j_only": 46,
    "k_only": 51,
    "both_fail": 0,
}


def now():
    return datetime.now(timezone.utc).isoformat()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stage2-root", type=Path, default=DEFAULT_STAGE2_ROOT)
    p.add_argument("--refresh-clone", action="store_true")
    p.add_argument("--skip-run", action="store_true")
    return p.parse_args()


def ignore_copy(directory, names):
    ignore = set()
    for n in names:
        low = n.lower()
        if low in {".venv", "venv", ".git", "__pycache__", ".pytest_cache", ".mypy_cache"}:
            ignore.add(n)
        elif low.endswith(".pyc"):
            ignore.add(n)
    return ignore


def clone_stage2(stage2_root: Path, refresh: bool):
    if refresh and CLONE_ROOT.exists():
        shutil.rmtree(CLONE_ROOT)

    if not CLONE_ROOT.exists():
        print(f"Creating private Stage 3 clone:\n  {CLONE_ROOT}")
        shutil.copytree(stage2_root, CLONE_ROOT, ignore=ignore_copy)
    else:
        print(f"Using existing private clone:\n  {CLONE_ROOT}")


def find_first_step_append(source: str):
    tree = ast.parse(source)
    target = None

    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name != "run_episode":
            continue

        candidates = []
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Expr):
                continue
            call = sub.value
            if not isinstance(call, ast.Call):
                continue

            func = call.func
            if not (
                isinstance(func, ast.Attribute)
                and func.attr == "append"
                and isinstance(func.value, ast.Name)
                and func.value.id == "steps"
            ):
                continue

            is_step1 = False
            if call.args and isinstance(call.args[0], ast.Dict):
                d = call.args[0]
                for k, v in zip(d.keys, d.values):
                    if isinstance(k, ast.Constant) and k.value == "step":
                        if isinstance(v, ast.Constant) and v.value == 1:
                            is_step1 = True

            candidates.append((0 if is_step1 else 1, sub))

        if candidates:
            candidates.sort(key=lambda x: (x[0], x[1].lineno))
            target = candidates[0][1]
            break

    if target is None:
        raise RuntimeError(
            "Could not locate the first steps.append(...) inside 15K-v2 run_episode()."
        )

    return target


HELPER = '''
# ===== STAGE 3 INSTRUMENTATION: BEGIN =====
def _stage3_make_json_safe(_x, _depth=0):
    if _depth > 5:
        return None
    if _x is None or isinstance(_x, (bool, int, str)):
        return _x
    if isinstance(_x, float):
        return _x if _x == _x and abs(_x) != float("inf") else str(_x)
    if isinstance(_x, dict):
        _out = {}
        for _i, (_k, _v) in enumerate(_x.items()):
            if _i >= 120:
                break
            _sv = _stage3_make_json_safe(_v, _depth + 1)
            if _sv is not None:
                _out[str(_k)] = _sv
        return _out
    if isinstance(_x, (list, tuple)):
        _out = []
        for _v in list(_x)[:120]:
            _sv = _stage3_make_json_safe(_v, _depth + 1)
            if _sv is not None:
                _out.append(_sv)
        return _out
    if hasattr(_x, "item"):
        try:
            return _stage3_make_json_safe(_x.item(), _depth + 1)
        except Exception:
            pass
    if hasattr(_x, "tolist"):
        try:
            return _stage3_make_json_safe(_x.tolist(), _depth + 1)
        except Exception:
            pass
    return None


def _stage3_log_decision_point(_locals):
    import json as _json
    import os as _os
    from datetime import datetime as _datetime, timezone as _timezone

    _path = _os.environ.get("STAGE3_DECISION_LOG")
    if not _path:
        return

    _payload = {
        "captured_utc": _datetime.now(_timezone.utc).isoformat(),
        "locals": {},
    }

    for _name, _value in _locals.items():
        if _name.startswith("__"):
            continue
        _safe = _stage3_make_json_safe(_value)
        if _safe is not None:
            _payload["locals"][_name] = _safe

    with open(_path, "a", encoding="utf-8") as _f:
        _f.write(_json.dumps(_payload, ensure_ascii=False) + "\\n")
# ===== STAGE 3 INSTRUMENTATION: END =====
'''


def patch_15k(clone_15k: Path):
    source = clone_15k.read_text(encoding="utf-8", errors="ignore")

    if "STAGE 3 INSTRUMENTATION: BEGIN" in source:
        print("15K-v2 clone is already instrumented.")
        return

    node = find_first_step_append(source)
    lines = source.splitlines()

    tree = ast.parse(source)
    top_defs = [
        n for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    if not top_defs:
        raise RuntimeError("Could not find a top-level definition in 15K-v2 source.")

    helper_insert_line = top_defs[0].lineno - 1

    start_line = node.lineno
    end_line = getattr(node, "end_lineno", node.lineno)
    original_line = lines[start_line - 1]
    indent = original_line[: len(original_line) - len(original_line.lstrip())]

    lines.insert(end_line, indent + "_stage3_log_decision_point(locals())")

    if helper_insert_line > end_line:
        helper_insert_line += 1

    helper_lines = HELPER.strip("\n").splitlines()
    lines[helper_insert_line:helper_insert_line] = helper_lines + [""]

    clone_15k.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        "Instrumented cloned 15K-v2 after first step append "
        f"(original lines {start_line}-{end_line})."
    )


def flatten(obj: Any, prefix="", out=None):
    if out is None:
        out = {}

    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            flatten(v, key, out)
    elif isinstance(obj, list):
        if len(obj) <= 60 and all(
            x is None or isinstance(x, (bool, int, float, str)) for x in obj
        ):
            for i, v in enumerate(obj):
                out[f"{prefix}[{i}]"] = v
        else:
            out[prefix] = json.dumps(obj, ensure_ascii=False)
    else:
        out[prefix] = obj

    return out


def parse_snapshots():
    rows = []
    if not JSONL_PATH.is_file():
        return pd.DataFrame()

    with JSONL_PATH.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            row = {
                "stage3_snapshot_id": idx,
                "captured_utc": obj.get("captured_utc"),
            }
            flatten(obj.get("locals", {}), "local", row)
            rows.append(row)

    return pd.DataFrame(rows)


def validate_clone_results():
    paired = CLONE_ROOT / "results" / "experiment15L_multiseed_paired_comparison.csv"
    if not paired.is_file():
        return {"found": False, "reference_match": False, "path": str(paired)}

    df = pd.read_csv(paired)
    if len(df) != 1:
        return {
            "found": True,
            "reference_match": False,
            "path": str(paired),
            "rows": len(df),
        }

    r = df.iloc[0]

    def close(a, b, tol=0.002):
        return abs(float(a) - float(b)) <= tol

    match = (
        int(r["n_paired_episodes"]) == REFERENCE["n"]
        and close(r["15J_success_rate"], REFERENCE["j_rate"])
        and close(r["15K_v2_success_rate"], REFERENCE["k_rate"])
        and int(r["both_success"]) == REFERENCE["both_success"]
        and int(r["15J_only_success"]) == REFERENCE["j_only"]
        and int(r["15K_v2_only_success"]) == REFERENCE["k_only"]
        and int(r["both_fail"]) == REFERENCE["both_fail"]
    )

    return {
        "found": True,
        "reference_match": match,
        "path": str(paired),
        "record": {
            c: (r[c].item() if hasattr(r[c], "item") else r[c])
            for c in df.columns
        },
    }


def main():
    args = parse_args()
    stage2_root = args.stage2_root.resolve()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 114)
    print("STAGE 3 — EXPERIMENT 05B: CLONE + SOURCE-INSTRUMENTED 15L")
    print("=" * 114)
    print(f"Original Stage 2 (read only): {stage2_root}")
    print(f"Private clone:                {CLONE_ROOT}")

    if not stage2_root.is_dir():
        raise FileNotFoundError(stage2_root)

    clone_stage2(stage2_root, args.refresh_clone)

    clone_15k = CLONE_ROOT / TARGET_15K_REL
    clone_15l = CLONE_ROOT / TARGET_15L_REL

    if not clone_15k.is_file():
        raise FileNotFoundError(clone_15k)
    if not clone_15l.is_file():
        raise FileNotFoundError(clone_15l)

    patch_15k(clone_15k)

    if JSONL_PATH.exists() and not args.skip_run:
        JSONL_PATH.unlink()

    return_code = None
    stdout = ""

    if not args.skip_run:
        env = os.environ.copy()
        env["STAGE3_DECISION_LOG"] = str(JSONL_PATH)
        env["PYTHONUNBUFFERED"] = "1"

        print("\nRunning cloned Experiment 15L...")
        print("The original Stage 2 repository will not be touched.\n")

        proc = subprocess.run(
            [sys.executable, str(clone_15l)],
            cwd=str(CLONE_ROOT),
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        return_code = proc.returncode
        stdout = proc.stdout or ""
        STDOUT_PATH.write_text(stdout, encoding="utf-8")
        print(stdout)
    else:
        print("\n--skip-run supplied: parsing existing snapshots/results only.")

    flat = parse_snapshots()
    flat.to_csv(FLAT_PATH, index=False)

    validation = validate_clone_results()

    cols = [str(c).lower() for c in flat.columns]
    has_seed = any("seed" in c for c in cols)
    has_failure = any("failure" in c or "triple" in c for c in cols)
    has_state = any(
        any(term in c for term in [
            "state", "history", "no_progress", "shift", "ik_failed",
            "visibility", "clearance", "lidar", "context"
        ])
        for c in cols
    )
    has_plan = any(
        any(term in c for term in [
            "plan", "sequence", "best3", "score", "prob", "horizon"
        ])
        for c in cols
    )

    ready = bool(
        len(flat) >= 250
        and has_seed
        and has_failure
        and (has_state or has_plan)
        and validation.get("reference_match") is True
    )

    summary = {
        "experiment": "Stage 3 Experiment 05B — Clone + Source-Instrumented 15L",
        "timestamp_utc": now(),
        "original_stage2_root": str(stage2_root),
        "clone_root": str(CLONE_ROOT),
        "subprocess_return_code": return_code,
        "snapshots_captured": int(len(flat)),
        "snapshot_columns": list(flat.columns),
        "signals": {
            "has_seed": has_seed,
            "has_failure_identity": has_failure,
            "has_state_like_data": has_state,
            "has_plan_like_data": has_plan,
        },
        "clone_stage2_result_validation": validation,
        "ready_for_merge": ready,
        "outputs": {
            "jsonl": str(JSONL_PATH),
            "flat_csv": str(FLAT_PATH),
            "stdout": str(STDOUT_PATH),
        },
    }

    SUMMARY_PATH.write_text(
        json.dumps(summary, indent=2, default=str),
        encoding="utf-8",
    )

    print("\nEXPERIMENT 05B SUMMARY")
    print("-" * 114)
    print(f"Cloned 15L return code:       {return_code}")
    print(f"Decision snapshots captured:  {len(flat)}")
    print(f"Seed identity found:          {has_seed}")
    print(f"Failure identity found:       {has_failure}")
    print(f"State-like data found:        {has_state}")
    print(f"Plan-like data found:         {has_plan}")
    print(f"Stage 2 benchmark reproduced: {validation.get('reference_match')}")
    print(f"READY FOR MERGE:              {ready}")

    print("\nOUTPUTS")
    print("-" * 114)
    print(JSONL_PATH)
    print(FLAT_PATH)
    print(SUMMARY_PATH)
    print(STDOUT_PATH)

    if return_code not in (0, None):
        print("\nThe cloned 15L run failed. Paste the end of the console output.")
        return 1

    if ready:
        print(
            "\nSuccess: the next experiment can merge these verified "
            "post-action-1 snapshots with the 300 KEEP/REPLAN oracle outcomes."
        )
    else:
        print(
            "\nInstrumentation ran, but the merge prerequisites were not all "
            "satisfied. Paste the EXPERIMENT 05B SUMMARY before proceeding."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
