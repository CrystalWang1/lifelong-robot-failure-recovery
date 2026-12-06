#!/usr/bin/env python
from __future__ import annotations

import argparse, ast, json, os, shutil, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import pandas as pd

THIS_FILE = Path(__file__).resolve()
STAGE3_ROOT = THIS_FILE.parents[1]
ROBOT_ROOT = STAGE3_ROOT.parent

DEFAULT_STAGE2_ROOT = ROBOT_ROOT / "robot_recovery_stage2_kb_value_search"
DEFAULT_STAGE1_ROOT = ROBOT_ROOT / "pybullet_failure_recover_mir250_ur5"

RESULTS_DIR = STAGE3_ROOT / "results"
DATA_DIR = STAGE3_ROOT / "data"
CLONE_ROOT = STAGE3_ROOT / "_stage2_instrumented_clone"

TARGET_15K_REL = Path("experiments") / "15K_v2_context_preserving_direct_outcome_replanning.py"
TARGET_15L_REL = Path("experiments") / "15L_final_multiseed_robustness_validation.py"
TARGET_07_REL = Path("experiments") / "07_live_compound_execution.py"

JSONL_PATH = RESULTS_DIR / "experiment05E_decision_point_snapshots.jsonl"
FLAT_PATH = DATA_DIR / "experiment05E_decision_point_flat.csv"
SUMMARY_PATH = RESULTS_DIR / "experiment05E_summary.json"
STDOUT_PATH = RESULTS_DIR / "experiment05E_15L_stdout.txt"

FRESH_OUTPUT_NAMES = [
    "experiment15L_multiseed_paired_episodes.csv",
    "experiment15L_multiseed_errors.csv",
    "experiment15L_multiseed_per_seed_summary.csv",
    "experiment15L_multiseed_aggregate_summary.csv",
    "experiment15L_multiseed_paired_comparison.csv",
]

REFERENCE = {
    "n": 300,
    "j_rate": 0.830,
    "k_rate": 0.8466666666666667,
    "both_success": 203,
    "j_only": 46,
    "k_only": 51,
    "both_fail": 0,
}

HELPER_SOURCE = '# ===== STAGE 3 INSTRUMENTATION: BEGIN =====\ndef _stage3_make_json_safe(_x, _depth=0):\n    if _depth > 5:\n        return None\n    if _x is None or isinstance(_x, (bool, int, str)):\n        return _x\n    if isinstance(_x, float):\n        return _x if _x == _x and abs(_x) != float("inf") else str(_x)\n    if isinstance(_x, dict):\n        _out = {}\n        for _i, (_k, _v) in enumerate(_x.items()):\n            if _i >= 160:\n                break\n            _sv = _stage3_make_json_safe(_v, _depth + 1)\n            if _sv is not None:\n                _out[str(_k)] = _sv\n        return _out\n    if isinstance(_x, (list, tuple)):\n        _out = []\n        for _v in list(_x)[:160]:\n            _sv = _stage3_make_json_safe(_v, _depth + 1)\n            if _sv is not None:\n                _out.append(_sv)\n        return _out\n    if hasattr(_x, "item"):\n        try:\n            return _stage3_make_json_safe(_x.item(), _depth + 1)\n        except Exception:\n            pass\n    if hasattr(_x, "tolist"):\n        try:\n            return _stage3_make_json_safe(_x.tolist(), _depth + 1)\n        except Exception:\n            pass\n    return None\n\ndef _stage3_log_decision_point(_locals):\n    import json as _json\n    import os as _os\n    from datetime import datetime as _datetime, timezone as _timezone\n    _path = _os.environ.get("STAGE3_DECISION_LOG")\n    if not _path:\n        return\n    _payload = {"captured_utc": _datetime.now(_timezone.utc).isoformat(), "locals": {}}\n    for _name, _value in _locals.items():\n        if _name.startswith("__"):\n            continue\n        _safe = _stage3_make_json_safe(_value)\n        if _safe is not None:\n            _payload["locals"][_name] = _safe\n    with open(_path, "a", encoding="utf-8") as _f:\n        _f.write(_json.dumps(_payload, ensure_ascii=False) + "\\n")\n# ===== STAGE 3 INSTRUMENTATION: END ====='

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stage2-root", type=Path, default=DEFAULT_STAGE2_ROOT)
    p.add_argument("--stage1-root", type=Path, default=DEFAULT_STAGE1_ROOT)
    p.add_argument("--refresh-clone", action="store_true")
    return p.parse_args()

def ignore_copy(_directory, names):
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

def find_step1_append(source: str):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name != "run_episode":
            continue
        candidates = []
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Expr) or not isinstance(sub.value, ast.Call):
                continue
            call = sub.value
            func = call.func
            if not (isinstance(func, ast.Attribute) and func.attr == "append"
                    and isinstance(func.value, ast.Name) and func.value.id == "steps"):
                continue
            is_step1 = False
            if call.args and isinstance(call.args[0], ast.Dict):
                for k, v in zip(call.args[0].keys, call.args[0].values):
                    if (isinstance(k, ast.Constant) and k.value == "step"
                        and isinstance(v, ast.Constant) and v.value == 1):
                        is_step1 = True
                        break
            candidates.append((0 if is_step1 else 1, sub))
        if candidates:
            candidates.sort(key=lambda x: (x[0], x[1].lineno))
            return candidates[0][1]
    raise RuntimeError("Could not locate first steps.append(...) in 15K-v2 run_episode().")

def patch_15k(clone_15k: Path):
    source = clone_15k.read_text(encoding="utf-8", errors="ignore")
    if "STAGE 3 INSTRUMENTATION: BEGIN" in source:
        print("15K-v2 clone already instrumented.")
        return
    node = find_step1_append(source)
    lines = source.splitlines()
    tree = ast.parse(source)
    top_defs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    if not top_defs:
        raise RuntimeError("No top-level definition found in cloned 15K-v2.")
    helper_insert_idx = top_defs[0].lineno - 1
    end_line = getattr(node, "end_lineno", node.lineno)
    src_line = lines[node.lineno - 1]
    indent = src_line[:len(src_line) - len(src_line.lstrip())]
    lines.insert(end_line, indent + "_stage3_log_decision_point(locals())")
    if helper_insert_idx > end_line:
        helper_insert_idx += 1
    lines[helper_insert_idx:helper_insert_idx] = HELPER_SOURCE.splitlines() + [""]
    clone_15k.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Instrumented cloned 15K-v2 after first-step append (original lines {node.lineno}-{end_line}).")

def patch_named_assignment(path: Path, variable_name: str, replacement_expr: str):
    source = path.read_text(encoding="utf-8", errors="ignore")
    tree = ast.parse(source)
    targets = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == variable_name:
                    targets.append(node)
                    break
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == variable_name:
                targets.append(node)
    if not targets:
        return 0

    lines = source.splitlines()
    # Patch from bottom to top to preserve line numbers.
    count = 0
    for node in sorted(targets, key=lambda n: n.lineno, reverse=True):
        start = node.lineno - 1
        end = getattr(node, "end_lineno", node.lineno) - 1
        old = lines[start]
        indent = old[:len(old) - len(old.lstrip())]
        lines[start:end + 1] = [indent + f"{variable_name} = {replacement_expr}"]
        count += 1

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return count

def patch_runtime_paths(clone_15l: Path, clone_07: Path, stage1_root: Path, stage1_python: Path):
    # 15L ensure_pybullet() local variable `py`
    source = clone_15l.read_text(encoding="utf-8", errors="ignore")
    tree = ast.parse(source)
    target = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "ensure_pybullet":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign):
                    for t in sub.targets:
                        if isinstance(t, ast.Name) and t.id == "py":
                            target = sub
                            break
                if target is not None:
                    break
        if target is not None:
            break
    if target is None:
        raise RuntimeError("Could not locate `py = ...` inside cloned 15L ensure_pybullet().")

    lines = source.splitlines()
    start = target.lineno - 1
    end = getattr(target, "end_lineno", target.lineno) - 1
    old = lines[start]
    indent = old[:len(old) - len(old.lstrip())]
    lines[start:end + 1] = [indent + f'py = Path(r"{stage1_python}")']
    clone_15l.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Patched cloned 15L Stage 1 Python -> {stage1_python}")

    # 07 loader module-level STAGE1_ROOT
    n = patch_named_assignment(
        clone_07,
        "STAGE1_ROOT",
        f'Path(r"{stage1_root}")'
    )
    if n == 0:
        raise RuntimeError("Could not find STAGE1_ROOT assignment in cloned 07_live_compound_execution.py")
    print(f"Patched cloned 07 STAGE1_ROOT -> {stage1_root} ({n} assignment(s))")

    # Be defensive: patch any STAGE1_PYTHON/PYTHON_EXE-like constants if present.
    for var in ["STAGE1_PYTHON", "STAGE1_PY", "PYTHON_EXE"]:
        c = patch_named_assignment(clone_07, var, f'Path(r"{stage1_python}")')
        if c:
            print(f"Patched cloned 07 {var} -> {stage1_python} ({c} assignment(s))")

def clear_stale_clone_outputs():
    clone_results = CLONE_ROOT / "results"
    for name in FRESH_OUTPUT_NAMES:
        p = clone_results / name
        if p.exists():
            p.unlink()

def flatten(obj: Any, prefix="", out=None):
    if out is None:
        out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            flatten(v, key, out)
    elif isinstance(obj, list):
        if len(obj) <= 80 and all(x is None or isinstance(x, (bool, int, float, str)) for x in obj):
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
            row = {"stage3_snapshot_id": idx, "captured_utc": obj.get("captured_utc")}
            flatten(obj.get("locals", {}), "local", row)
            rows.append(row)
    return pd.DataFrame(rows)

def validate_fresh_results(run_start_ts: float):
    p = CLONE_ROOT / "results" / "experiment15L_multiseed_paired_comparison.csv"
    if not p.is_file():
        return {"found": False, "fresh": False, "reference_match": False}
    fresh = p.stat().st_mtime >= run_start_ts - 2.0
    df = pd.read_csv(p)
    if len(df) != 1:
        return {"found": True, "fresh": fresh, "reference_match": False, "rows": len(df)}
    r = df.iloc[0]
    def close(a, b, tol=0.002):
        return abs(float(a) - float(b)) <= tol
    match = (
        fresh
        and int(r["n_paired_episodes"]) == REFERENCE["n"]
        and close(r["15J_success_rate"], REFERENCE["j_rate"])
        and close(r["15K_v2_success_rate"], REFERENCE["k_rate"])
        and int(r["both_success"]) == REFERENCE["both_success"]
        and int(r["15J_only_success"]) == REFERENCE["j_only"]
        and int(r["15K_v2_only_success"]) == REFERENCE["k_only"]
        and int(r["both_fail"]) == REFERENCE["both_fail"]
    )
    return {
        "found": True, "fresh": fresh, "reference_match": match,
        "record": {c: (r[c].item() if hasattr(r[c], "item") else r[c]) for c in df.columns},
    }

def main():
    args = parse_args()
    stage2_root = args.stage2_root.resolve()
    stage1_root = args.stage1_root.resolve()
    stage1_python = stage1_root / ".venv" / "Scripts" / "python.exe"

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 120)
    print("STAGE 3 — EXPERIMENT 05E: CLONE-INSTRUMENTED 15L + STAGE1 PATH FIX")
    print("=" * 120)
    print(f"Original Stage 2 (read only): {stage2_root}")
    print(f"Original Stage 1 (read only): {stage1_root}")
    print(f"Real Stage 1 Python:          {stage1_python}")
    print(f"Private clone:                {CLONE_ROOT}")

    if not stage2_root.is_dir():
        raise FileNotFoundError(stage2_root)
    if not stage1_root.is_dir():
        raise FileNotFoundError(stage1_root)
    if not stage1_python.is_file():
        raise FileNotFoundError(stage1_python)

    clone_stage2(stage2_root, args.refresh_clone)

    clone_15k = CLONE_ROOT / TARGET_15K_REL
    clone_15l = CLONE_ROOT / TARGET_15L_REL
    clone_07 = CLONE_ROOT / TARGET_07_REL

    for p in [clone_15k, clone_15l, clone_07]:
        if not p.is_file():
            raise FileNotFoundError(p)

    patch_15k(clone_15k)
    patch_runtime_paths(clone_15l, clone_07, stage1_root, stage1_python)
    clear_stale_clone_outputs()

    if JSONL_PATH.exists():
        JSONL_PATH.unlink()

    env = os.environ.copy()
    env["STAGE3_DECISION_LOG"] = str(JSONL_PATH)
    env["PYTHONUNBUFFERED"] = "1"

    run_start_ts = datetime.now(timezone.utc).timestamp()

    print("\nRunning cloned Experiment 15L...\n")
    proc = subprocess.run(
        [sys.executable, str(clone_15l)],
        cwd=str(CLONE_ROOT),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    STDOUT_PATH.write_text(proc.stdout or "", encoding="utf-8")
    print(proc.stdout or "")

    flat = parse_snapshots()
    flat.to_csv(FLAT_PATH, index=False)

    validation = validate_fresh_results(run_start_ts)
    cols = [str(c).lower() for c in flat.columns]

    has_seed = any("seed" in c for c in cols)
    has_failure = any("failure" in c or "triple" in c for c in cols)
    has_state = any(any(term in c for term in [
        "state","history","no_progress","shift","ik_failed",
        "visibility","clearance","lidar","context"
    ]) for c in cols)
    has_plan = any(any(term in c for term in [
        "plan","sequence","best3","score","prob","horizon"
    ]) for c in cols)

    ready = bool(
        len(flat) >= 250
        and has_seed and has_failure and (has_state or has_plan)
        and validation.get("reference_match") is True
        and proc.returncode == 0
    )

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "return_code": proc.returncode,
        "snapshots_captured": int(len(flat)),
        "has_seed": has_seed,
        "has_failure": has_failure,
        "has_state": has_state,
        "has_plan": has_plan,
        "validation": validation,
        "ready_for_merge": ready,
        "outputs": {
            "jsonl": str(JSONL_PATH),
            "flat_csv": str(FLAT_PATH),
            "stdout": str(STDOUT_PATH),
        },
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    print("\nEXPERIMENT 05E SUMMARY")
    print("-" * 120)
    print(f"Cloned 15L return code:       {proc.returncode}")
    print(f"Decision snapshots captured:  {len(flat)}")
    print(f"Seed identity found:          {has_seed}")
    print(f"Failure identity found:       {has_failure}")
    print(f"State-like data found:        {has_state}")
    print(f"Plan-like data found:         {has_plan}")
    print(f"Fresh 15L result generated:   {validation.get('fresh')}")
    print(f"Stage 2 benchmark reproduced: {validation.get('reference_match')}")
    print(f"READY FOR MERGE:              {ready}")

    print("\nOUTPUTS")
    print("-" * 120)
    print(JSONL_PATH)
    print(FLAT_PATH)
    print(SUMMARY_PATH)
    print(STDOUT_PATH)

    return 0 if proc.returncode == 0 else 1

if __name__ == "__main__":
    raise SystemExit(main())
