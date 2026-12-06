#!/usr/bin/env python
"""
Stage 3 Experiment 14G — TRUE OOD Slip-Severity Frozen-Gate Validation
=====================================================================

Purpose
-------
Run the full frozen-gate prospective validation under a VERIFIED OOD
POST_GRASP_OBJECT_LOSS severity shift.

Experiment 14F established that the actual benchmark path reaches:
    experiments/09_history_aware_search.py
and that BOTH of its sample_post_grasp_loss() callsites must be patched
(along with the reachable 07 callsite for completeness).

OOD condition
-------------
ID slip range:   0.04–0.08 m
OOD slip range:  0.09–0.13 m

Important
---------
- Uses NEW fresh seeds.
- Frozen Stage 3 gate is NOT retrained or tuned.
- Original Stage 1/2/3 source files are NOT modified.
- A private Stage 2 clone is patched.
- Reuses the existing Experiment 10B prospective frozen-gate pipeline.
- Runtime logging verifies that the OOD slip actually reached execution.

Run
---
python experiments\\14G_true_ood_slip_frozen_gate_validation.py
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import shutil
from pathlib import Path

THIS_FILE = Path(__file__).resolve()
ROOT = THIS_FILE.parents[1]

BASE10B_PATH = ROOT / "experiments" / "10B_prospective_frozen_gate_validation.py"
if not BASE10B_PATH.is_file():
    raise FileNotFoundError(BASE10B_PATH)

spec = importlib.util.spec_from_file_location("exp10b_base_for_14g", BASE10B_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError("Could not load Experiment 10B.")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

OOD_MIN = 0.09
OOD_MAX = 0.13
NEW_SEEDS = [2530027, 2630027, 2730027, 2830027, 2930027]

CLONE = ROOT / "_stage2_true_ood_slip_clone"
SLIP_LOG = ROOT / "results" / "experiment14G_runtime_slip_log.jsonl"

# Redirect common Experiment 10B output constants if they exist.
overrides = {
    "CLONE_ROOT": CLONE,
    "CLONE": CLONE,
    "SNAPSHOT_PATH": ROOT / "results" / "experiment14G_ood_decision_snapshots.jsonl",
    "SNAPSHOT_LOG": ROOT / "results" / "experiment14G_ood_decision_snapshots.jsonl",
    "DECISION_POINTS_PATH": ROOT / "data" / "experiment14G_true_ood_decision_points.csv",
    "PAIRED_GATE_PATH": ROOT / "data" / "experiment14G_true_ood_paired_with_gate.csv",
    "PER_SEED_PATH": ROOT / "results" / "experiment14G_true_ood_per_seed.csv",
    "PAIRED_TESTS_PATH": ROOT / "results" / "experiment14G_true_ood_paired_tests.csv",
    "SUMMARY_PATH": ROOT / "results" / "experiment14G_true_ood_summary.json",
    "STDOUT_PATH": ROOT / "results" / "experiment14G_15L_stdout.txt",
    "SEED_MANIFEST_PATH": ROOT / "results" / "experiment14G_seed_manifest.json",
    "MANIFEST_PATH": ROOT / "results" / "experiment14G_preregistered_manifest.json",
}
for name, value in overrides.items():
    if hasattr(base, name):
        setattr(base, name, value)

for name in [
    "NEW_SEED_BASES", "PROSPECTIVE_SEED_BASES", "SEED_BASES",
    "TEST_SEED_BASES", "FRESH_SEED_BASES"
]:
    if hasattr(base, name):
        setattr(base, name, list(NEW_SEEDS))


def find_pg_loss_assignments(text: str):
    tree = ast.parse(text)
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        call = node.value
        if not isinstance(call, ast.Call):
            continue

        fn = None
        if isinstance(call.func, ast.Attribute):
            fn = call.func.attr
        elif isinstance(call.func, ast.Name):
            fn = call.func.id

        if fn != "sample_post_grasp_loss":
            continue

        shift_var = None
        tgt = node.targets[0] if node.targets else None
        if isinstance(tgt, (ast.Tuple, ast.List)) and len(tgt.elts) >= 2:
            if isinstance(tgt.elts[1], ast.Name):
                shift_var = tgt.elts[1].id

        if shift_var is None:
            raise RuntimeError(f"Cannot infer shift variable at line {node.lineno}")

        found.append((node.lineno, node.end_lineno, shift_var))

    return sorted(found)


def patch_one_file(path: Path):
    text = path.read_text(encoding="utf-8", errors="ignore")
    assigns = find_pg_loss_assignments(text)
    if not assigns:
        return 0

    lines = text.splitlines()

    for start, end, shift_var in sorted(assigns, reverse=True):
        first = lines[start - 1]
        indent = first[:len(first) - len(first.lstrip())]

        before = [
            indent + "# EXP14G TRUE OOD: force non-overlapping slip severity",
            indent + f"args.min_slip = {OOD_MIN:.2f}",
            indent + f"args.max_slip = {OOD_MAX:.2f}",
        ]

        after = [
            indent + "try:",
            indent + "    import json as _json14g, os as _os14g",
            indent + "    _p14g = _os14g.environ.get('STAGE3_TRUE_OOD_SLIP_LOG')",
            indent + "    if _p14g:",
            indent + "        with open(_p14g, 'a', encoding='utf-8') as _f14g:",
            indent + "            _f14g.write(_json14g.dumps({",
            indent + f"                'source_file': r'{path.name}',",
            indent + f"                'source_line': {start},",
            indent + "                'min_slip': float(args.min_slip),",
            indent + "                'max_slip': float(args.max_slip),",
            indent + f"                'returned_shift': float({shift_var})",
            indent + "            }) + '\\n')",
            indent + "except Exception:",
            indent + "    pass",
        ]

        lines[start - 1:start - 1] = before
        after_idx = end + len(before)
        lines[after_idx:after_idx] = after

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(assigns)


def patch_all_reachable_callsites(clone_root: Path):
    targets = [
        clone_root / "experiments" / "07_live_compound_execution.py",
        clone_root / "experiments" / "09_history_aware_search.py",
    ]
    detail = {}
    total = 0
    for p in targets:
        if not p.is_file():
            raise FileNotFoundError(p)
        n = patch_one_file(p)
        detail[p.name] = n
        total += n

    if total != 3:
        raise RuntimeError(
            f"Expected exactly 3 post-grasp-loss callsites; patched {total}: {detail}"
        )

    print(f"[14G] OOD-patched callsites: {detail}")


def clone_exists():
    return CLONE.exists()


# Wrap shutil.copytree inside base10B so immediately after its private Stage2
# clone is created, all reachable post-grasp-loss callsites are patched.
if not hasattr(base, "shutil"):
    raise RuntimeError("Experiment 10B does not expose shutil as expected.")

_original_copytree = base.shutil.copytree

def _copytree_wrapper(src, dst, *args, **kwargs):
    result = _original_copytree(src, dst, *args, **kwargs)
    dstp = Path(dst)
    try:
        if dstp.resolve() == CLONE.resolve():
            patch_all_reachable_callsites(dstp)
    except FileNotFoundError:
        pass
    return result

base.shutil.copytree = _copytree_wrapper

# Fresh seed override fallback: replace common module-level lists.
for name, value in list(vars(base).items()):
    if isinstance(value, list) and value == [930027, 1030027, 1230027, 1430027, 1630027]:
        setattr(base, name, list(NEW_SEEDS))
    elif isinstance(value, list) and value == [1830027, 1930027, 2030027, 2130027, 2230027]:
        setattr(base, name, list(NEW_SEEDS))

os.environ["STAGE3_TRUE_OOD_SLIP_LOG"] = str(SLIP_LOG)


def write_manifest():
    out = ROOT / "results" / "experiment14G_preregistered_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "experiment": "14G_true_ood_slip_frozen_gate_validation",
        "fresh_seed_bases": NEW_SEEDS,
        "expected_total_episodes": 300,
        "id_slip_range_m": [0.04, 0.08],
        "ood_slip_range_m": [0.09, 0.13],
        "gate": "Experiment 10A frozen compact gate; no retraining/tuning",
        "patch_scope": [
            "07_live_compound_execution.py: one sample_post_grasp_loss callsite",
            "09_history_aware_search.py: two sample_post_grasp_loss callsites",
        ],
        "runtime_verification_required": True,
    }
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def verify_runtime():
    print("\n" + "=" * 120)
    print("EXPERIMENT 14G — RUNTIME OOD MANIPULATION CHECK")
    print("=" * 120)

    if not SLIP_LOG.exists():
        print("FAILED: no runtime slip log was created.")
        return False

    rows = [
        json.loads(line)
        for line in SLIP_LOG.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        print("FAILED: runtime slip log is empty.")
        return False

    shifts = [float(r["returned_shift"]) for r in rows]
    mins = sorted(set(float(r["min_slip"]) for r in rows))
    maxs = sorted(set(float(r["max_slip"]) for r in rows))
    sources = {}
    for r in rows:
        sources[r["source_file"]] = sources.get(r["source_file"], 0) + 1

    print(f"Logged post-grasp-loss calls: {len(rows)}")
    print(f"Runtime source counts:       {sources}")
    print(f"Observed min_slip values:    {mins}")
    print(f"Observed max_slip values:    {maxs}")
    print(f"Returned shift range:        {min(shifts):.6f} to {max(shifts):.6f} m")
    print(f"Mean returned shift:         {sum(shifts)/len(shifts):.6f} m")

    passed = (
        mins == [OOD_MIN]
        and maxs == [OOD_MAX]
        and min(shifts) >= OOD_MIN - 1e-9
        and max(shifts) <= OOD_MAX + 1e-9
    )

    print(f"OOD MANIPULATION VERIFIED:   {passed}")
    return passed


def main():
    if SLIP_LOG.exists():
        SLIP_LOG.unlink()

    summary = ROOT / "results" / "experiment14G_true_ood_summary.json"
    if summary.exists():
        raise RuntimeError(
            f"Completed Experiment 14G output already exists: {summary}\n"
            "Do not overwrite a completed prospective OOD test."
        )

    write_manifest()

    print("=" * 120)
    print("STAGE 3 — EXPERIMENT 14G: TRUE OOD SLIP-SEVERITY FROZEN-GATE VALIDATION")
    print("=" * 120)
    print(f"Fresh seeds: {NEW_SEEDS}")
    print(f"OOD slip:    {OOD_MIN:.2f}–{OOD_MAX:.2f} m")
    print("Gate:        frozen; no retraining or tuning")
    print()

    result = base.main()

    if not verify_runtime():
        raise RuntimeError(
            "Benchmark completed, but runtime OOD manipulation was not verified. "
            "Do not interpret it as OOD evidence."
        )

    print("\nFINAL STATUS")
    print("-" * 120)
    print("Experiment 14G completed with VERIFIED runtime OOD manipulation.")
    print("The prospective frozen-gate results above are valid OOD evidence.")

    return result


if __name__ == "__main__":
    main()
