#!/usr/bin/env python
"""
Stage 3 Experiment 00 — Stage 2 Freeze & Provenance Audit

Run from:
    C:\\robot_research\\robot_recovery_stage3_selective_replanning

Command:
    py experiments\\00_stage3_setup_and_stage2_freeze_audit.py

Purpose:
- Verify frozen Stage 1 and Stage 2 repositories/artifacts exist.
- Discover final Stage 2 15J / 15K / 15L artifacts without assuming exact filenames.
- Hash upstream artifacts for provenance.
- Write audit outputs ONLY inside Stage 3/results.
- Never modify Stage 1 or Stage 2.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

THIS_FILE = Path(__file__).resolve()
STAGE3_ROOT = THIS_FILE.parents[1]
DEFAULT_STAGE2 = STAGE3_ROOT.parent / "robot_recovery_stage2_kb_value_search"
DEFAULT_STAGE1 = STAGE3_ROOT.parent / "pybullet_failure_recover_mir250_ur5"
RESULTS_DIR = STAGE3_ROOT / "results"

REFERENCE_RESULTS = {
    "15J_initial_success": 0.783,
    "15J_multiseed_mean_success": 0.830,
    "15K_v2_initial_success": 0.933,
    "15K_v2_multiseed_mean_success": 0.847,
    "15L_paired_episodes": 300,
    "15L_both_succeeded": 203,
    "15L_15J_only_succeeded": 46,
    "15L_15K_v2_only_succeeded": 51,
    "15L_both_failed": 0,
    "15L_mcnemar_p": 0.685,
}

KNOWN_STAGE1 = {
    "stage1_four_skill_model":
        "models/open_world_v26_18_four_skill_adaptive_xgb.joblib",
    "stage1_v26_18_script":
        "experiments/research_v26_18_fourth_skill_post_grasp_object_loss_FIXED.py",
}

KNOWN_STAGE2 = {
    "validated_recovery_kb": "data/validated_recovery_kb.csv",
    "exp01": "experiments/01_kb_retrieval_baseline.py",
    "exp02": "experiments/02_execution_retrieval_vs_stage1_xgb_FIXED.py",
    "exp03": "experiments/03_matched_new_execution_baseline_v5.py",
    "exp04": "experiments/04_train_value_model_v2.py",
    "exp05": "experiments/05_value_guided_search.py",
    "exp06": "experiments/06_transition_aware_search.py",
    "exp07": "experiments/07_live_compound_execution.py",
    "exp08": "experiments/08_oracle_order_ablation.py",
    "exp09": "experiments/09_history_aware_search.py",
    "exp10": "experiments/10_transition_value_adaptation.py",
    "exp11": "experiments/11_freeze_and_consolidate_stage2.py",
    "exp12": "experiments/12_learned_transition_search.py",
    "exp13": "experiments/13_three_step_learned_search.py",
    "exp14": "experiments/14_horizon_failure_diagnostic_v4.py",
    "exp15A": "experiments/15A_burden_horizon_adaptation_v2.py",
    "exp15B": "experiments/15B_rollout_aware_transition_adaptation_v3.py",
}

REQUIRED_STAGE2 = {
    "validated_recovery_kb", "exp11", "exp12", "exp13", "exp14", "exp15B"
}


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk=1024 * 1024):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def package_version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stage1-root", type=Path, default=DEFAULT_STAGE1)
    p.add_argument("--stage2-root", type=Path, default=DEFAULT_STAGE2)
    p.add_argument("--strict", action="store_true")
    p.add_argument("--max-scan-mb", type=float, default=25.0)
    return p.parse_args()


def status_row(name, status, path="", detail=""):
    return {
        "name": name,
        "status": status,
        "path": str(path) if path else "",
        "detail": detail,
    }


def add_manifest(manifest, label, path: Path, repo_root: Path):
    if not path.is_file():
        return
    stat = path.stat()
    try:
        rel = str(path.resolve().relative_to(repo_root.resolve()))
    except Exception:
        rel = str(path.resolve())
    manifest.append({
        "label": label,
        "path": str(path.resolve()),
        "relative_to_repo": rel,
        "size_bytes": stat.st_size,
        "modified_utc": datetime.fromtimestamp(
            stat.st_mtime, timezone.utc
        ).isoformat(),
        "sha256": sha256_file(path),
    })


def exact_check(checks, manifest, root, label, rel, required):
    path = root / rel
    if path.exists():
        checks.append(status_row(
            label, "PASS", path, "Frozen artifact found."
        ))
        if path.is_file():
            add_manifest(manifest, label, path, root)
    else:
        checks.append(status_row(
            label,
            "FAIL" if required else "WARN",
            path,
            "Artifact not found at canonical path."
        ))


def iter_artifacts(root: Path):
    skip = {
        ".venv", "venv", ".git", "__pycache__", ".pytest_cache",
        ".mypy_cache", "node_modules"
    }
    suffixes = {
        ".py", ".csv", ".json", ".txt", ".joblib", ".pkl",
        ".pickle", ".md", ".yaml", ".yml", ".npz", ".npy"
    }
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in skip]
        base = Path(dirpath)
        for filename in filenames:
            p = base / filename
            if p.suffix.lower() in suffixes:
                yield p


def discover_late_stage2(stage2_root: Path, max_scan_mb: float):
    groups = {"15J": set(), "15K": set(), "15L": set()}
    filename_rx = {
        "15J": re.compile(r"15J|direct.*outcome|outcome.*direct", re.I),
        "15K": re.compile(r"15K|receding.*horizon|replan", re.I),
        "15L": re.compile(r"15L|robust|multiseed|multi_seed", re.I),
    }
    content_rx = {
        "15J": re.compile(r"\b15J\b|Experiment\s+15J", re.I),
        "15K": re.compile(r"\b15K(?:-v2)?\b|Experiment\s+15K", re.I),
        "15L": re.compile(r"\b15L\b|Experiment\s+15L", re.I),
    }
    max_bytes = int(max_scan_mb * 1024 * 1024)

    for p in iter_artifacts(stage2_root):
        for key, rx in filename_rx.items():
            if rx.search(p.name):
                groups[key].add(p)

        if p.suffix.lower() not in {".py", ".csv", ".json", ".txt", ".md"}:
            continue
        try:
            if p.stat().st_size > max_bytes:
                continue
            text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue

        for key, rx in content_rx.items():
            if rx.search(text):
                groups[key].add(p)

    return {k: sorted(v) for k, v in groups.items()}


def main():
    args = parse_args()
    stage1 = args.stage1_root.resolve()
    stage2 = args.stage2_root.resolve()
    stage3 = STAGE3_ROOT.resolve()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    checks = []
    manifest = []

    print("=" * 100)
    print("STAGE 3 — EXPERIMENT 00: STAGE 2 FREEZE & PROVENANCE AUDIT")
    print("=" * 100)
    print(f"Stage 1: {stage1}")
    print(f"Stage 2: {stage2}")
    print(f"Stage 3: {stage3}")
    print()

    for label, root in [
        ("stage1_repository", stage1),
        ("stage2_repository", stage2),
        ("stage3_repository", stage3),
    ]:
        checks.append(status_row(
            label,
            "PASS" if root.is_dir() else "FAIL",
            root,
            "Repository directory exists."
            if root.is_dir()
            else "Repository directory is missing."
        ))

    if not stage1.is_dir() or not stage2.is_dir():
        print("ERROR: Stage 1 or Stage 2 repository is missing.")
        return 2

    # Safety: Stage 3 must be separate from the upstream frozen repos.
    isolation_ok = True
    for upstream in [stage1, stage2]:
        try:
            stage3.relative_to(upstream)
            isolation_ok = False
        except ValueError:
            pass
    checks.append(status_row(
        "repository_isolation",
        "PASS" if isolation_ok else "FAIL",
        stage3,
        "Stage 3 is separate from frozen Stage 1/2."
        if isolation_ok
        else "Stage 3 is nested inside an upstream repository."
    ))

    for label, rel in KNOWN_STAGE1.items():
        exact_check(checks, manifest, stage1, label, rel, required=True)

    for label, rel in KNOWN_STAGE2.items():
        exact_check(
            checks, manifest, stage2, label, rel,
            required=(label in REQUIRED_STAGE2)
        )

    late = discover_late_stage2(stage2, args.max_scan_mb)
    for key in ["15J", "15K", "15L"]:
        files = late[key]
        if files:
            checks.append(status_row(
                f"exp{key}_final_artifacts",
                "PASS",
                "; ".join(str(x) for x in files[:5]),
                f"Discovered {len(files)} candidate artifact(s)."
            ))
            for i, p in enumerate(files):
                add_manifest(manifest, f"exp{key}[{i}]", p, stage2)
        else:
            checks.append(status_row(
                f"exp{key}_final_artifacts",
                "FAIL" if args.strict else "WARN",
                "",
                "No candidate artifact discovered; filename may differ "
                "or artifact may not be present in this repo."
            ))

    # Deduplicate manifest by absolute path.
    dedup = {}
    for row in manifest:
        dedup.setdefault(row["path"], row)
    manifest = list(dedup.values())

    env = {
        "timestamp_utc": now_utc(),
        "python_executable": sys.executable,
        "python_version": sys.version,
        "platform": platform.platform(),
        "packages": {
            name: package_version(name)
            for name in [
                "numpy", "pandas", "scikit-learn", "xgboost",
                "joblib", "pybullet", "scipy"
            ]
        },
    }

    audit = {
        "audit": "Stage 3 Experiment 00 — Stage 2 Freeze & Provenance Audit",
        "timestamp_utc": now_utc(),
        "stage1_root": str(stage1),
        "stage2_root": str(stage2),
        "stage3_root": str(stage3),
        "strict_mode": bool(args.strict),
        "checks": checks,
        "reference_stage2_results": REFERENCE_RESULTS,
        "environment": env,
        "manifest_file_count": len(manifest),
        "manifest": manifest,
        "safety_statement": (
            "Upstream artifacts were read only. All outputs are written "
            "under Stage 3/results."
        ),
    }

    audit_path = RESULTS_DIR / "experiment00_stage2_freeze_audit.json"
    manifest_path = RESULTS_DIR / "experiment00_stage2_freeze_manifest.csv"
    env_path = RESULTS_DIR / "experiment00_environment.json"

    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    env_path.write_text(json.dumps(env, indent=2), encoding="utf-8")

    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        fields = [
            "label", "path", "relative_to_repo",
            "size_bytes", "modified_utc", "sha256"
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(manifest)

    print("AUDIT CHECKS")
    print("-" * 100)
    for c in checks:
        print(f"[{c['status']:4s}] {c['name']}")
        if c["path"]:
            print(f"       {c['path']}")
        if c["detail"]:
            print(f"       {c['detail']}")

    print()
    print("REFERENCE STAGE 2 BENCHMARKS")
    print("-" * 100)
    print(f"15J multi-seed mean:  {REFERENCE_RESULTS['15J_multiseed_mean_success']:.1%}")
    print(f"15K-v2 multi-seed:    {REFERENCE_RESULTS['15K_v2_multiseed_mean_success']:.1%}")
    print(
        "15L paired test:       "
        f"n={REFERENCE_RESULTS['15L_paired_episodes']}, "
        f"both_failed={REFERENCE_RESULTS['15L_both_failed']}, "
        f"McNemar p={REFERENCE_RESULTS['15L_mcnemar_p']}"
    )

    print()
    print("OUTPUTS")
    print("-" * 100)
    print(audit_path)
    print(manifest_path)
    print(env_path)

    failures = [c for c in checks if c["status"] == "FAIL"]
    if failures and args.strict:
        print("\nStrict audit FAILED.")
        return 1

    if failures:
        print(
            "\nAudit completed with missing canonical artifacts. "
            "Review FAIL entries before building Stage 3."
        )
    else:
        print("\nFreeze audit passed. Stage 3 may proceed.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
