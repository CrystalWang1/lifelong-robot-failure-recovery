from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

STAGE3 = Path(r"C:\robot_research\robot_recovery_stage3_selective_replanning")
STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")

SOURCE = STAGE3 / "experiments" / "14G_true_ood_slip_frozen_gate_validation.py"

MODEL_PATH = STAGE4 / "models" / "experiment09_frozen_observable_knn5.joblib"
MANIFEST_PATH = STAGE4 / "models" / "experiment09_frozen_observable_knn5_manifest.json"
MEMORY_PATH = STAGE4 / "data" / "episodic_memory.csv"

PATCHED_SOURCE = STAGE4 / "archive" / "experiment10_patched_14G_generator.py"
GENERATOR_STDOUT = STAGE4 / "results" / "experiment10_generator_console.txt"
BACKUP_DIR = STAGE4 / "archive" / "experiment10_stage3_output_backup"

CANONICAL_PAIRED = STAGE4 / "data" / "experiment10_observable_policy_paired.csv"
PER_EPISODE = STAGE4 / "results" / "experiment10_observable_policy_comparison.csv"
PER_SEQUENCE = STAGE4 / "results" / "experiment10_observable_policy_per_sequence.csv"
SUMMARY = STAGE4 / "results" / "experiment10_observable_policy_summary.json"
PREREG = STAGE4 / "results" / "experiment10_preregistered_manifest.json"

FRESH_SEEDS = [3530027, 3630027, 3730027, 3830027, 3930027]

FEATURE_MAP = {
    "best3_p": "dp_local_best3_p",
    "last_action_changed_state": "dp_local_s2_last_action_changed_state",
    "state_change_magnitude": "dp_local_s2_state_change_magnitude",
    "ik_failed": "dp_local_s2_ik_failed",
    "estimated_shift_m_filled": "dp_local_s2_estimated_shift_m_filled",
}

def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def normalize_gate_choice(v) -> str:
    t = str(v).strip().upper()
    if t in {"KEEP", "KEEP_PLAN", "0", "0.0"}:
        return "KEEP"
    if t in {"REPLAN", "REPLAN_PLAN", "1", "1.0"}:
        return "REPLAN"
    raise ValueError(f"Unexpected Stage 3 gate choice: {v!r}")

def exact_mcnemar_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)

def weighted_knn_predict(frozen, q):
    X = frozen["X_memory"]
    y = np.asarray(frozen["y_memory"])
    k = int(frozen["k"])

    d = np.sqrt(((X - q) ** 2).sum(axis=1))
    idx = np.argsort(d)[: min(k, len(d))]
    w = 1.0 / np.maximum(d[idx], 1e-9)

    keep_w = float(w[y[idx] == "KEEP"].sum())
    replan_w = float(w[y[idx] == "REPLAN"].sum())

    if np.isclose(keep_w, replan_w):
        return "ABSTAIN", 0.0, float(d[idx[0]])

    pred = "KEEP" if keep_w > replan_w else "REPLAN"
    conf = abs(keep_w - replan_w) / (keep_w + replan_w)
    return pred, conf, float(d[idx[0]])

def patch_generator(source_text: str) -> str:
    text = source_text

    # Temporary wrapper lives in Stage 4, but all frozen code dependencies
    # continue to come from the Stage 3 repository.
    root_pattern = re.compile(r"^ROOT\s*=.*$", re.MULTILINE)
    if not root_pattern.search(text):
        raise RuntimeError("Could not locate ROOT assignment.")
    replacement = (
        'ROOT = Path(r"C:\\robot_research\\robot_recovery_stage3_selective_replanning")\n'
        'STAGE4_ROOT = Path(r"C:\\robot_research\\robot_recovery_stage4_episodic_memory")'
    )
    text = root_pattern.sub(lambda _m: replacement, text, count=1)

    # Fresh seeds are fixed before any outcomes are produced.
    seed_pattern = re.compile(r"^NEW_SEEDS\s*=.*$", re.MULTILINE)
    if not seed_pattern.search(text):
        raise RuntimeError("Could not locate NEW_SEEDS.")
    text = seed_pattern.sub(
        lambda _m: f"NEW_SEEDS = {FRESH_SEEDS!r}",
        text,
        count=1,
    )

    # Keep the private execution clone in Stage 4.
    clone_pattern = re.compile(r"^CLONE\s*=.*$", re.MULTILINE)
    if not clone_pattern.search(text):
        raise RuntimeError("Could not locate CLONE.")
    text = clone_pattern.sub(
        lambda _m: 'CLONE = STAGE4_ROOT / "_experiment10_stage2_true_ood_slip_clone"',
        text,
        count=1,
    )

    # Critical correction: give the temporary prospective generator its own
    # experiment namespace. This moves BOTH its output paths and its
    # "do not overwrite completed Experiment 14G" guard away from frozen 14G.
    text = text.replace("experiment14G", "experiment10fresh")

    # Redirect every new experiment10fresh data/result artifact into Stage 4.
    # Use callable replacements so Windows backslashes are never reinterpreted
    # by re.sub replacement processing.
    results_pat = re.compile(
        r'ROOT\s*/\s*"results"\s*/\s*("experiment10fresh[^"]*")'
    )
    text = results_pat.sub(
        lambda m: f'STAGE4_ROOT / "results" / {m.group(1)}',
        text,
    )

    data_pat = re.compile(
        r'ROOT\s*/\s*"data"\s*/\s*("experiment10fresh[^"]*")'
    )
    text = data_pat.sub(
        lambda m: f'STAGE4_ROOT / "data" / {m.group(1)}',
        text,
    )

    return text

def stage3_output_files():
    files = []
    for root in [STAGE3 / "data", STAGE3 / "results"]:
        if root.exists():
            files.extend(root.glob("experiment10B*"))
            files.extend(root.glob("experiment14G*"))
    # unique
    seen, out = set(), []
    for p in files:
        rp = str(p.resolve()).lower()
        if rp not in seen:
            seen.add(rp)
            out.append(p)
    return sorted(out)

def backup_stage3_outputs(paths):
    if BACKUP_DIR.exists():
        shutil.rmtree(BACKUP_DIR)
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for p in paths:
        rel = p.relative_to(STAGE3)
        dest = BACKUP_DIR / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
        manifest[str(rel)] = {
            "existed_before": True,
            "sha256": sha256_file(p),
        }
    return manifest

def restore_stage3_outputs(before_manifest):
    # Remove newly-created experiment10B/14G files not present before.
    current = stage3_output_files()
    before_set = {str(Path(k)).lower() for k in before_manifest}
    for p in current:
        rel = str(p.relative_to(STAGE3))
        if rel.lower() not in before_set:
            p.unlink()

    # Restore all pre-existing files byte-for-byte.
    for rel, rec in before_manifest.items():
        src = BACKUP_DIR / rel
        dst = STAGE3 / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        if sha256_file(dst) != rec["sha256"]:
            raise RuntimeError(f"Failed to restore frozen Stage 3 artifact: {dst}")

def identify_fresh_paired():
    required = {
        "seed_base","seed","trial","failure1","failure2","failure3",
        "15J_success","15K_v2_success",
        "dp_local_best3_p","dp_local_s2_state_change_magnitude",
        "dp_local_s2_last_action_changed_state","dp_local_s2_ik_failed",
        "dp_local_s2_estimated_shift_m_filled",
        "frozen_gate_choice","frozen_gate_success","oracle_success",
    }

    candidates = []
    for root in [STAGE3/"data", STAGE3/"results", STAGE4/"data", STAGE4/"results"]:
        if not root.exists():
            continue
        for p in root.glob("*.csv"):
            try:
                df = pd.read_csv(p)
            except Exception:
                continue
            if not required.issubset(df.columns):
                continue
            try:
                seeds = sorted(set(pd.to_numeric(df["seed_base"], errors="raise").astype(int)))
            except Exception:
                continue
            if len(df) == 300 and seeds == sorted(FRESH_SEEDS):
                candidates.append((p, df))

    if not candidates:
        raise FileNotFoundError(
            "Could not locate a 300-row paired output for the new Experiment 10 seed bases."
        )

    candidates.sort(key=lambda x: x[0].stat().st_mtime, reverse=True)
    return candidates[0], [str(p) for p, _ in candidates]

def main():
    for sub in ["archive", "results", "data"]:
        (STAGE4/sub).mkdir(parents=True, exist_ok=True)

    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)
    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(MANIFEST_PATH)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    frozen = joblib.load(MODEL_PATH)

    if manifest.get("memory_source_sha256") != sha256_file(MEMORY_PATH):
        raise RuntimeError("Historical Stage 4 memory changed after Experiment 09 freeze.")
    if manifest.get("model_sha256") != sha256_file(MODEL_PATH):
        raise RuntimeError("Frozen Experiment 09 model hash mismatch.")

    prereg = {
        "experiment": "10",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "design": "fresh-seed prospective test of frozen observable-only episodic kNN5 policy",
        "fresh_seed_bases": FRESH_SEEDS,
        "ood_slip_range_m": [0.09, 0.13],
        "frozen_model_path": str(MODEL_PATH),
        "frozen_model_sha256": sha256_file(MODEL_PATH),
        "frozen_manifest_sha256": sha256_file(MANIFEST_PATH),
        "historical_memory_sha256": sha256_file(MEMORY_PATH),
        "features": frozen["features"],
        "k": frozen["k"],
        "failure_sequence_used_by_stage4_policy": False,
        "future_failure_identity_used": False,
        "tie_behavior": frozen["tie_behavior"],
        "policy_changes_after_outcomes": False,
    }
    PREREG.write_text(json.dumps(prereg, indent=2), encoding="utf-8")

    source_before_hash = sha256_file(SOURCE)
    before_paths = stage3_output_files()
    backup_manifest = backup_stage3_outputs(before_paths)

    patched_text = patch_generator(SOURCE.read_text(encoding="utf-8"))
    PATCHED_SOURCE.write_text(patched_text, encoding="utf-8")

    print("="*108)
    print("STAGE 4 EXPERIMENT 10: PROSPECTIVE OBSERVABLE-ONLY EPISODIC MEMORY TEST")
    print("="*108)
    print("Fresh seed bases:", FRESH_SEEDS)
    print("Frozen k:", frozen["k"])
    print("Frozen features:", frozen["features"])
    print("Full failure sequence used by Stage 4 policy: NO")
    print()
    print("Running fresh true-OOD simulation batch...")

    try:
        proc = subprocess.run(
            [sys.executable, str(PATCHED_SOURCE)],
            cwd=str(STAGE4),
            text=True,
            capture_output=True,
        )
        GENERATOR_STDOUT.write_text(
            proc.stdout + "\n\n--- STDERR ---\n" + proc.stderr,
            encoding="utf-8",
        )

        if proc.stdout:
            print(proc.stdout)
        if proc.stderr:
            print("--- GENERATOR STDERR ---")
            print(proc.stderr)

        if proc.returncode != 0:
            raise RuntimeError(
                f"Generator failed with return code {proc.returncode}. See {GENERATOR_STDOUT}"
            )

        (source_path, df), all_matches = identify_fresh_paired()

        # Copy fresh paired data out before restoring Stage 3 outputs.
        shutil.copy2(source_path, CANONICAL_PAIRED)

    finally:
        restore_stage3_outputs(backup_manifest)

    if sha256_file(SOURCE) != source_before_hash:
        raise RuntimeError("Frozen Stage 3 generator source changed.")

    # Analyze canonical fresh copy only.
    df = pd.read_csv(CANONICAL_PAIRED)
    if len(df) != 300:
        raise RuntimeError(f"Expected 300 fresh prospective rows, found {len(df)}.")

    records = []

    scaler = frozen["scaler"]
    features = frozen["features"]

    for _, r in df.iterrows():
        q_raw = np.array(
            [float(r[FEATURE_MAP[f]]) for f in features],
            dtype=float,
        ).reshape(1, -1)
        q = scaler.transform(q_raw)[0]

        mem_pred, mem_conf, nearest_dist = weighted_knn_predict(frozen, q)

        gate_choice = normalize_gate_choice(r["frozen_gate_choice"])
        final_choice = gate_choice if mem_pred == "ABSTAIN" else mem_pred

        keep_success = int(float(r["15J_success"]))
        replan_success = int(float(r["15K_v2_success"]))
        gate_success = int(float(r["frozen_gate_success"]))
        oracle_success = int(float(r["oracle_success"]))

        stage4_success = keep_success if final_choice == "KEEP" else replan_success

        triple = " -> ".join(
            [str(r["failure1"]), str(r["failure2"]), str(r["failure3"])]
        )

        records.append({
            "seed_base": int(r["seed_base"]),
            "seed": int(r["seed"]),
            "trial": int(r["trial"]),
            "failure_sequence_analysis_only": triple,
            "stage3_gate_choice": gate_choice,
            "stage3_gate_success": gate_success,
            "memory_prediction": mem_pred,
            "memory_confidence": mem_conf,
            "nearest_memory_distance": nearest_dist,
            "stage4_final_choice": final_choice,
            "stage4_success": stage4_success,
            "keep_success": keep_success,
            "replan_success": replan_success,
            "oracle_success": oracle_success,
            "decision_changed": int(final_choice != gate_choice),
        })

    out = pd.DataFrame(records)
    out.to_csv(PER_EPISODE, index=False, encoding="utf-8-sig")

    s3 = float(out["stage3_gate_success"].mean())
    s4 = float(out["stage4_success"].mean())
    oracle = float(out["oracle_success"].mean())

    memory_only = int(((out.stage4_success==1)&(out.stage3_gate_success==0)).sum())
    stage3_only = int(((out.stage4_success==0)&(out.stage3_gate_success==1)).sum())
    both_success = int(((out.stage4_success==1)&(out.stage3_gate_success==1)).sum())
    both_fail = int(((out.stage4_success==0)&(out.stage3_gate_success==0)).sum())
    p = exact_mcnemar_two_sided(memory_only, stage3_only)

    changed = int(out.decision_changed.sum())
    helpful = int(((out.decision_changed==1)&(out.stage4_success==1)&(out.stage3_gate_success==0)).sum())
    harmful = int(((out.decision_changed==1)&(out.stage4_success==0)&(out.stage3_gate_success==1)).sum())

    seq_rows = []
    for triple, g in out.groupby("failure_sequence_analysis_only", sort=True):
        seq_rows.append({
            "failure_sequence": triple,
            "n": len(g),
            "stage3_success_rate": float(g.stage3_gate_success.mean()),
            "stage4_success_rate": float(g.stage4_success.mean()),
            "oracle_success_rate": float(g.oracle_success.mean()),
            "decisions_changed": int(g.decision_changed.sum()),
        })
    seq_df = pd.DataFrame(seq_rows)
    seq_df.to_csv(PER_SEQUENCE, index=False, encoding="utf-8-sig")

    summary = {
        "experiment": "10",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "n_episodes": len(out),
        "fresh_seed_bases": FRESH_SEEDS,
        "ood_slip_range_m": [0.09, 0.13],
        "policy": "frozen observable-only weighted 5-NN episodic memory",
        "features": features,
        "failure_sequence_used_by_policy": False,
        "frozen_stage3_gate_success": s3,
        "frozen_stage4_memory_success": s4,
        "oracle_success": oracle,
        "absolute_gain_vs_stage3": s4 - s3,
        "gap_to_oracle": oracle - s4,
        "decision_changes": changed,
        "helpful_changes": helpful,
        "harmful_changes": harmful,
        "paired_counts": {
            "both_success": both_success,
            "memory_only_success": memory_only,
            "stage3_only_success": stage3_only,
            "both_fail": both_fail,
        },
        "mcnemar_exact_two_sided_p": p,
        "historical_memory_unchanged": manifest.get("memory_source_sha256") == sha256_file(MEMORY_PATH),
        "stage3_source_unchanged": source_before_hash == sha256_file(SOURCE),
        "stage3_outputs_restored": True,
        "prospective_rows_appended_to_memory": False,
        "status": "PASS_PROSPECTIVE_OBSERVABLE_TEST",
    }
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print()
    print("="*108)
    print("STAGE 4 EXPERIMENT 10 RESULTS")
    print("="*108)
    print(f"Episodes:                     {len(out)}")
    print(f"Frozen Stage 3 gate success:  {s3:.6f}")
    print(f"Frozen Stage 4 memory success:{s4:.6f}")
    print(f"Oracle success:               {oracle:.6f}")
    print(f"Absolute gain vs Stage 3:     {s4-s3:+.6f}")
    print(f"Gap to oracle:                {oracle-s4:+.6f}")
    print()
    print(f"Decisions changed:            {changed}")
    print(f"Helpful changes:              {helpful}")
    print(f"Harmful changes:              {harmful}")
    print()
    print("Paired outcomes:")
    print(f"  both success:               {both_success}")
    print(f"  Stage 4 only success:       {memory_only}")
    print(f"  Stage 3 only success:       {stage3_only}")
    print(f"  both fail:                  {both_fail}")
    print(f"  exact McNemar p:            {p:.12g}")
    print()
    print("Per-sequence analysis (analysis only; NOT used by Stage 4 policy):")
    for _, r in seq_df.iterrows():
        print(
            f"  n={int(r['n']):2d} "
            f"S3={r['stage3_success_rate']:.3f} "
            f"S4={r['stage4_success_rate']:.3f} "
            f"oracle={r['oracle_success_rate']:.3f} "
            f"changed={int(r['decisions_changed']):2d}  "
            f"{r['failure_sequence']}"
        )
    print()
    print("Canonical paired data:", CANONICAL_PAIRED)
    print("Per-episode results:", PER_EPISODE)
    print("Summary:", SUMMARY)
    print()
    print("STATUS: PASS_PROSPECTIVE_OBSERVABLE_TEST")
    print("Fresh Experiment 10 episodes were NOT appended to memory.")
    print("Frozen Stage 3 outputs were restored after the run.")

if __name__ == "__main__":
    main()
