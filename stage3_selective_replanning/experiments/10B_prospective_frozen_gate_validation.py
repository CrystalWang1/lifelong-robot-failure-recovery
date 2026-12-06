#!/usr/bin/env python
from __future__ import annotations

import argparse, ast, hashlib, json, os, re, shutil, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest

THIS_FILE = Path(__file__).resolve()
STAGE3_ROOT = THIS_FILE.parents[1]
ROBOT_ROOT = STAGE3_ROOT.parent

STAGE2_ROOT = ROBOT_ROOT / "robot_recovery_stage2_kb_value_search"
STAGE1_ROOT = ROBOT_ROOT / "pybullet_failure_recover_mir250_ur5"

MODEL_PATH = STAGE3_ROOT / "models" / "experiment10A_frozen_compact_gate.joblib"
MANIFEST_PATH = STAGE3_ROOT / "models" / "experiment10A_frozen_compact_gate_manifest.json"

RESULTS_DIR = STAGE3_ROOT / "results"
DATA_DIR = STAGE3_ROOT / "data"
CLONE_ROOT = STAGE3_ROOT / "_stage2_prospective_clone"

TARGET_15K_REL = Path("experiments") / "15K_v2_context_preserving_direct_outcome_replanning.py"
TARGET_15L_REL = Path("experiments") / "15L_final_multiseed_robustness_validation.py"
TARGET_07_REL = Path("experiments") / "07_live_compound_execution.py"

JSONL_PATH = RESULTS_DIR / "experiment10B_prospective_decision_snapshots.jsonl"
FLAT_PATH = DATA_DIR / "experiment10B_prospective_decision_points.csv"
MERGED_PATH = DATA_DIR / "experiment10B_prospective_paired_with_gate.csv"
PER_SEED_PATH = RESULTS_DIR / "experiment10B_prospective_per_seed.csv"
STATS_PATH = RESULTS_DIR / "experiment10B_prospective_paired_tests.csv"
SUMMARY_PATH = RESULTS_DIR / "experiment10B_prospective_summary.json"
STDOUT_PATH = RESULTS_DIR / "experiment10B_15L_stdout.txt"
SEED_MANIFEST_PATH = RESULTS_DIR / "experiment10B_prospective_seed_manifest.json"

OLD_SEED_BASES = [230027, 330027, 530027, 730027, 830027]
NEW_SEED_BASES = [930027, 1030027, 1230027, 1430027, 1630027]

FEATURES = [
    "dp_local_best3_p",
    "dp_local_s2_state_change_magnitude",
    "dp_local_s2_last_action_changed_state",
    "dp_local_s2_ik_failed",
    "dp_local_s2_estimated_shift_m_filled",
]

HELPER_SOURCE = '# ===== STAGE 3 PROSPECTIVE INSTRUMENTATION: BEGIN =====\ndef _stage3_make_json_safe(_x, _depth=0):\n    if _depth > 5:\n        return None\n    if _x is None or isinstance(_x, (bool, int, str)):\n        return _x\n    if isinstance(_x, float):\n        return _x if _x == _x and abs(_x) != float("inf") else str(_x)\n    if isinstance(_x, dict):\n        _out = {}\n        for _i, (_k, _v) in enumerate(_x.items()):\n            if _i >= 160: break\n            _sv = _stage3_make_json_safe(_v, _depth + 1)\n            if _sv is not None: _out[str(_k)] = _sv\n        return _out\n    if isinstance(_x, (list, tuple)):\n        _out = []\n        for _v in list(_x)[:160]:\n            _sv = _stage3_make_json_safe(_v, _depth + 1)\n            if _sv is not None: _out.append(_sv)\n        return _out\n    if hasattr(_x, "item"):\n        try: return _stage3_make_json_safe(_x.item(), _depth + 1)\n        except Exception: pass\n    if hasattr(_x, "tolist"):\n        try: return _stage3_make_json_safe(_x.tolist(), _depth + 1)\n        except Exception: pass\n    return None\n\ndef _stage3_log_decision_point(_locals):\n    import json as _json\n    import os as _os\n    from datetime import datetime as _datetime, timezone as _timezone\n    _path = _os.environ.get("STAGE3_DECISION_LOG")\n    if not _path: return\n    _payload = {"captured_utc": _datetime.now(_timezone.utc).isoformat(), "locals": {}}\n    for _name, _value in _locals.items():\n        if _name.startswith("__"): continue\n        _safe = _stage3_make_json_safe(_value)\n        if _safe is not None: _payload["locals"][_name] = _safe\n    with open(_path, "a", encoding="utf-8") as _f:\n        _f.write(_json.dumps(_payload, ensure_ascii=False) + "\\n")\n# ===== STAGE 3 PROSPECTIVE INSTRUMENTATION: END ====='


def sha256_file(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--force-rerun", action="store_true")
    return p.parse_args()


def ignore_copy(_directory, names):
    out = set()
    for n in names:
        low = n.lower()
        if low in {".venv", "venv", ".git", "__pycache__", ".pytest_cache", ".mypy_cache"}:
            out.add(n)
        elif low.endswith(".pyc"):
            out.add(n)
    return out


def clone_stage2():
    if CLONE_ROOT.exists():
        shutil.rmtree(CLONE_ROOT)
    shutil.copytree(STAGE2_ROOT, CLONE_ROOT, ignore=ignore_copy)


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
    raise RuntimeError("Could not locate step-1 append in cloned 15K-v2.")


def instrument_15k(path: Path):
    source = path.read_text(encoding="utf-8", errors="ignore")
    node = find_step1_append(source)
    lines = source.splitlines()
    tree = ast.parse(source)
    top_defs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    helper_idx = top_defs[0].lineno - 1
    end_line = getattr(node, "end_lineno", node.lineno)
    src = lines[node.lineno - 1]
    indent = src[:len(src) - len(src.lstrip())]
    lines.insert(end_line, indent + "_stage3_log_decision_point(locals())")
    if helper_idx > end_line:
        helper_idx += 1
    lines[helper_idx:helper_idx] = HELPER_SOURCE.splitlines() + [""]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def patch_named_assignment(path: Path, variable: str, expr: str):
    source = path.read_text(encoding="utf-8", errors="ignore")
    tree = ast.parse(source)
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == variable for t in node.targets):
                hits.append(node)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == variable:
                hits.append(node)
    if not hits:
        return 0
    lines = source.splitlines()
    for node in sorted(hits, key=lambda n: n.lineno, reverse=True):
        s = node.lineno - 1
        e = getattr(node, "end_lineno", node.lineno) - 1
        indent = lines[s][:len(lines[s]) - len(lines[s].lstrip())]
        lines[s:e+1] = [indent + f"{variable} = {expr}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(hits)


def patch_runtime_paths(clone_15l: Path, clone_07: Path):
    stage1_python = STAGE1_ROOT / ".venv" / "Scripts" / "python.exe"
    source = clone_15l.read_text(encoding="utf-8", errors="ignore")
    tree = ast.parse(source)
    target = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "ensure_pybullet":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign):
                    if any(isinstance(t, ast.Name) and t.id == "py" for t in sub.targets):
                        target = sub
                        break
            if target is not None:
                break
    if target is None:
        raise RuntimeError("Could not patch ensure_pybullet() in cloned 15L.")
    lines = source.splitlines()
    s = target.lineno - 1
    e = getattr(target, "end_lineno", target.lineno) - 1
    indent = lines[s][:len(lines[s]) - len(lines[s].lstrip())]
    lines[s:e+1] = [indent + f'py = Path(r"{stage1_python}")']
    clone_15l.write_text("\n".join(lines) + "\n", encoding="utf-8")

    n = patch_named_assignment(clone_07, "STAGE1_ROOT", f'Path(r"{STAGE1_ROOT}")')
    if n == 0:
        raise RuntimeError("Could not patch STAGE1_ROOT in cloned 07 script.")


def patch_prospective_seed_bases(path: Path):
    source = path.read_text(encoding="utf-8", errors="ignore")

    # First try exact textual sequence with arbitrary whitespace.
    pat = r"\[\s*230027\s*,\s*330027\s*,\s*530027\s*,\s*730027\s*,\s*830027\s*\]"
    repl = "[" + ", ".join(map(str, NEW_SEED_BASES)) + "]"
    new_source, n = re.subn(pat, repl, source, flags=re.S)

    if n == 0:
        # AST fallback: locate list/tuple literal containing exactly old seed bases.
        tree = ast.parse(source)
        target = None
        for node in ast.walk(tree):
            if isinstance(node, (ast.List, ast.Tuple)):
                vals = []
                ok = True
                for elt in node.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, int):
                        vals.append(elt.value)
                    else:
                        ok = False
                        break
                if ok and vals == OLD_SEED_BASES:
                    target = node
                    break
        if target is None:
            raise RuntimeError(
                "Could not locate original 15L seed-base list. "
                "Prospective run aborted rather than reusing development seeds."
            )
        lines = source.splitlines()
        s = target.lineno - 1
        e = getattr(target, "end_lineno", target.lineno) - 1
        if s != e:
            # Replace exact source segment across lines conservatively.
            before = "\n".join(lines[s:e+1])
            old_expr = ast.get_source_segment(source, target)
            if not old_expr:
                raise RuntimeError("Could not recover seed-list source segment.")
            before2 = before.replace(old_expr, repl, 1)
            lines[s:e+1] = before2.splitlines()
        else:
            line = lines[s]
            old_expr = ast.get_source_segment(source, target)
            lines[s] = line.replace(old_expr, repl, 1)
        new_source = "\n".join(lines) + "\n"
        n = 1

    path.write_text(new_source, encoding="utf-8")

    check = path.read_text(encoding="utf-8", errors="ignore")
    if not all(str(x) in check for x in NEW_SEED_BASES):
        raise RuntimeError("Prospective seed patch verification failed.")
    return n


def clear_clone_15l_outputs():
    r = CLONE_ROOT / "results"
    for p in r.glob("experiment15L_multiseed_*.csv"):
        p.unlink()


def flatten(obj: Any, prefix="", out=None):
    if out is None:
        out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            flatten(v, f"{prefix}.{k}" if prefix else str(k), out)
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
    with JSONL_PATH.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            obj = json.loads(line)
            row = {"snapshot_id": i, "captured_utc": obj.get("captured_utc")}
            flatten(obj.get("locals", {}), "local", row)
            rows.append(row)
    return pd.DataFrame(rows)


def find_snapshot_keys(df):
    candidates = {
        "seed": ["local.seed"],
        "failure1": ["local.triple[0]", "local.failure1"],
        "failure2": ["local.triple[1]", "local.failure2"],
        "failure3": ["local.triple[2]", "local.failure3"],
    }
    result = {}
    for key, opts in candidates.items():
        result[key] = next((c for c in opts if c in df.columns), None)
    if any(v is None for v in result.values()):
        raise RuntimeError(f"Could not resolve prospective snapshot keys: {result}")
    return result


def exact_test(a, b):
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    a_only = int(((a == 1) & (b == 0)).sum())
    b_only = int(((a == 0) & (b == 1)).sum())
    n = a_only + b_only
    p = 1.0 if n == 0 else float(binomtest(min(a_only, b_only), n, 0.5).pvalue)
    return a_only, b_only, n, p


def main():
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if SUMMARY_PATH.exists() and not args.force_rerun:
        raise RuntimeError(
            "Prospective Experiment 10B already has a completed summary. "
            "Refusing to rerun after outcomes may have been viewed. "
            "Use --force-rerun only for a documented technical reason."
        )

    for p in [MODEL_PATH, MANIFEST_PATH]:
        if not p.is_file():
            raise FileNotFoundError(p)

    frozen = joblib.load(MODEL_PATH)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if frozen.get("features") != FEATURES:
        raise RuntimeError("Frozen model feature schema differs from Experiment 10B preregistration.")

    seed_manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PROSPECTIVE_SEEDS_FIXED_BEFORE_OUTCOME_RUN",
        "development_seed_bases": OLD_SEED_BASES,
        "prospective_seed_bases": NEW_SEED_BASES,
        "frozen_model_sha256": sha256_file(MODEL_PATH),
        "frozen_manifest_sha256": sha256_file(MANIFEST_PATH),
        "planned_n_seed_sets": 5,
        "planned_episodes_per_seed_set": 60,
        "planned_total_episodes": 300,
        "primary_endpoint": "final recovery success rate",
        "primary_comparators": ["Always KEEP (15J)", "Always REPLAN (15K-v2)"],
        "gate_rule": "frozen Experiment 10A 5-feature logistic model at threshold 0.5",
        "no_tuning_rule": "No model or threshold changes after prospective outcomes are viewed.",
    }
    SEED_MANIFEST_PATH.write_text(json.dumps(seed_manifest, indent=2), encoding="utf-8")

    print("=" * 122)
    print("STAGE 3 — EXPERIMENT 10B: PROSPECTIVE FROZEN-GATE VALIDATION")
    print("=" * 122)
    print(f"Frozen model:       {MODEL_PATH}")
    print(f"Prospective seeds:  {NEW_SEED_BASES}")
    print(f"Planned episodes:   300")

    clone_stage2()
    clone_15k = CLONE_ROOT / TARGET_15K_REL
    clone_15l = CLONE_ROOT / TARGET_15L_REL
    clone_07 = CLONE_ROOT / TARGET_07_REL

    instrument_15k(clone_15k)
    patch_runtime_paths(clone_15l, clone_07)
    patch_prospective_seed_bases(clone_15l)
    clear_clone_15l_outputs()

    if JSONL_PATH.exists():
        JSONL_PATH.unlink()

    env = os.environ.copy()
    env["STAGE3_DECISION_LOG"] = str(JSONL_PATH)
    env["PYTHONUNBUFFERED"] = "1"

    print("\nRunning fresh prospective 15L paired benchmark...\n")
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

    if proc.returncode != 0:
        raise RuntimeError(
            f"Prospective Stage 2 clone failed with return code {proc.returncode}. "
            f"See {STDOUT_PATH}"
        )

    paired_path = CLONE_ROOT / "results" / "experiment15L_multiseed_paired_episodes.csv"
    if not paired_path.is_file():
        raise FileNotFoundError(paired_path)
    if not JSONL_PATH.is_file():
        raise FileNotFoundError(JSONL_PATH)

    paired = pd.read_csv(paired_path)
    snap = parse_snapshots()
    snap.to_csv(FLAT_PATH, index=False)

    if len(paired) != 300 or len(snap) != 300:
        raise RuntimeError(f"Expected 300 paired + 300 snapshots; got {len(paired)} + {len(snap)}.")

    # Validate first-action equivalence before using paired counterfactual outcomes.
    first_action_agreement = None
    if "15J_step1" in paired.columns and "15K_v2_step1" in paired.columns:
        first_action_agreement = float(
            (paired["15J_step1"].astype(str) == paired["15K_v2_step1"].astype(str)).mean()
        )
        if first_action_agreement != 1.0:
            raise RuntimeError(
                f"First-action agreement is {first_action_agreement:.3%}, not 100%. "
                "Counterfactual paired gate evaluation is invalid."
            )

    keys = find_snapshot_keys(snap)
    left = paired.copy()
    right = snap.copy()

    for k in ["seed", "failure1", "failure2", "failure3"]:
        left[f"__{k}"] = left[k].astype(str)
        right[f"__{k}"] = right[keys[k]].astype(str)

    mkeys = [f"__{k}" for k in ["seed", "failure1", "failure2", "failure3"]]
    if left.duplicated(mkeys).any() or right.duplicated(mkeys).any():
        raise RuntimeError("Prospective merge keys are not one-to-one.")

    # Rename flattened decision columns exactly as Experiment 10A expects.
    rename = {}
    for c in right.columns:
        if c.startswith("local."):
            new = "dp_" + c.lower().replace(".", "_").replace("[", "_").replace("]", "")
            rename[c] = new
    right = right.rename(columns=rename)

    needed_right = mkeys + [c for c in FEATURES if c in right.columns]
    missing = [c for c in FEATURES if c not in right.columns]
    if missing:
        raise RuntimeError(f"Prospective snapshot missing frozen features: {missing}")

    merged = left.merge(
        right[needed_right],
        on=mkeys,
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if int((merged["_merge"] == "both").sum()) != 300:
        raise RuntimeError("Prospective snapshot/outcome merge did not match 300/300.")
    merged.drop(columns=mkeys + ["_merge"], inplace=True)

    pipe = frozen["pipeline"]
    prob = pipe.predict_proba(merged[FEATURES])[:, 1]
    pred_replan = (prob >= float(frozen["decision_threshold"])).astype(int)

    keep_success = pd.to_numeric(merged["15J_success"]).astype(int).to_numpy()
    replan_success = pd.to_numeric(merged["15K_v2_success"]).astype(int).to_numpy()
    selective_success = np.where(pred_replan == 1, replan_success, keep_success).astype(int)
    oracle_success = np.maximum(keep_success, replan_success)

    merged["frozen_gate_replan_probability"] = prob
    merged["frozen_gate_choice"] = np.where(pred_replan == 1, "REPLAN", "KEEP_PLAN")
    merged["frozen_gate_success"] = selective_success
    merged["oracle_success"] = oracle_success
    merged.to_csv(MERGED_PATH, index=False)

    per_seed_rows = []
    for ss, sub in merged.groupby("seed_set"):
        idx = sub.index.to_numpy()
        per_seed_rows.append({
            "seed_set": ss,
            "seed_base": sub["seed_base"].iloc[0] if "seed_base" in sub.columns else None,
            "n": len(sub),
            "always_keep_success": float(np.mean(keep_success[idx])),
            "always_replan_success": float(np.mean(replan_success[idx])),
            "frozen_gate_success": float(np.mean(selective_success[idx])),
            "oracle_success": float(np.mean(oracle_success[idx])),
            "gate_replan_rate": float(np.mean(pred_replan[idx])),
        })
    per_seed = pd.DataFrame(per_seed_rows)
    per_seed.to_csv(PER_SEED_PATH, index=False)

    stats_rows = []
    for name, base in [("always_keep", keep_success), ("always_replan", replan_success)]:
        a_only, b_only, discordant, p = exact_test(selective_success, base)
        stats_rows.append({
            "comparison": f"frozen_gate_vs_{name}",
            "gate_only_success": a_only,
            "baseline_only_success": b_only,
            "discordant_pairs": discordant,
            "exact_two_sided_p": p,
        })
    stats = pd.DataFrame(stats_rows)
    stats.to_csv(STATS_PATH, index=False)

    gate_rate = float(np.mean(selective_success))
    keep_rate = float(np.mean(keep_success))
    replan_rate = float(np.mean(replan_success))
    oracle_rate = float(np.mean(oracle_success))

    summary = {
        "experiment": "Stage 3 Experiment 10B — prospective frozen-gate validation",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "prospective_seed_bases": NEW_SEED_BASES,
        "n_episodes": 300,
        "frozen_model_sha256": sha256_file(MODEL_PATH),
        "first_action_agreement": first_action_agreement,
        "results": {
            "always_keep_success_rate": keep_rate,
            "always_replan_success_rate": replan_rate,
            "frozen_gate_success_rate": gate_rate,
            "oracle_success_rate": oracle_rate,
            "gain_vs_keep_pp": 100 * (gate_rate - keep_rate),
            "gain_vs_replan_pp": 100 * (gate_rate - replan_rate),
            "gap_to_oracle_pp": 100 * (oracle_rate - gate_rate),
            "gate_replan_rate": float(np.mean(pred_replan)),
        },
        "paired_tests": stats.to_dict(orient="records"),
        "per_seed": per_seed.to_dict(orient="records"),
        "integrity": {
            "model_frozen_before_test": True,
            "test_seeds_fixed_before_run": True,
            "model_retuned_on_test": False,
            "prospective_rows_used_for_training": False,
        },
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nPROSPECTIVE RESULTS")
    print("-" * 122)
    print(f"Always KEEP:                {keep_rate:.3%}")
    print(f"Always REPLAN:              {replan_rate:.3%}")
    print(f"Frozen selective gate:      {gate_rate:.3%}")
    print(f"Oracle ceiling:             {oracle_rate:.3%}")
    print(f"Gain vs KEEP:               {100*(gate_rate-keep_rate):+.2f} pp")
    print(f"Gain vs REPLAN:             {100*(gate_rate-replan_rate):+.2f} pp")
    print(f"Gap to oracle:              {100*(oracle_rate-gate_rate):.2f} pp")
    print(f"Gate replanning rate:       {float(np.mean(pred_replan)):.3%}")
    if first_action_agreement is not None:
        print(f"15J/15K-v2 step-1 agreement:{first_action_agreement:.3%}")

    print("\nPER-SEED RESULTS")
    print("-" * 122)
    print(per_seed.to_string(index=False))

    print("\nPAIRED EXACT TESTS")
    print("-" * 122)
    print(stats.to_string(index=False))

    print("\nOUTPUTS")
    print("-" * 122)
    print(SEED_MANIFEST_PATH)
    print(FLAT_PATH)
    print(MERGED_PATH)
    print(PER_SEED_PATH)
    print(STATS_PATH)
    print(SUMMARY_PATH)
    print(STDOUT_PATH)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
