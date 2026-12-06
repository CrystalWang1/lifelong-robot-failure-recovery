from __future__ import annotations

import hashlib
import json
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
STAGE5 = Path(r"C:\robot_research\robot_recovery_stage5_lifelong_recovery")

SOURCE = STAGE3 / "experiments" / "14G_true_ood_slip_frozen_gate_validation.py"
MODEL_PATH = STAGE4 / "models" / "experiment09_frozen_observable_knn5.joblib"
MANIFEST_PATH = STAGE4 / "models" / "experiment09_frozen_observable_knn5_manifest.json"
MEMORY_PATH = STAGE4 / "data" / "episodic_memory.csv"

PLAN_PATH = STAGE5 / "config" / "experiment5A02_development_regime_plan.json"

DEV_SEEDS = [5030027, 5130027, 5230027]
EXPECTED_EPISODES = 60 * len(DEV_SEEDS)

CANDIDATES = [
    {"name": "moderate_shift", "min_slip": 0.13, "max_slip": 0.17},
    {"name": "strong_shift",   "min_slip": 0.17, "max_slip": 0.21},
]

# Frozen BEFORE outcomes are seen.
SELECTION_RULE = {
    "min_oracle_success": 0.80,
    "min_stage4_success": 0.50,
    "min_headroom_pp": 5.0,
    "preference": "mildest qualifying regime",
}

FEATURE_MAP = {
    "best3_p": "dp_local_best3_p",
    "last_action_changed_state": "dp_local_s2_last_action_changed_state",
    "state_change_magnitude": "dp_local_s2_state_change_magnitude",
    "ik_failed": "dp_local_s2_ik_failed",
    "estimated_shift_m_filled": "dp_local_s2_estimated_shift_m_filled",
}

SUMMARY_PATH = STAGE5 / "results" / "experiment5A03_severity_calibration_summary.json"
TABLE_PATH = STAGE5 / "results" / "experiment5A03_severity_calibration.csv"
SELECTED_PATH = STAGE5 / "config" / "experiment5A03_selected_deployment_regime.json"
BACKUP_ROOT = STAGE5 / "archive" / "experiment5A03_stage3_output_backup"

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

def stage3_output_files():
    files = []
    for root in [STAGE3 / "data", STAGE3 / "results"]:
        if root.exists():
            files.extend(root.glob("experiment10B*"))
            files.extend(root.glob("experiment14G*"))
    seen, out = set(), []
    for p in files:
        key = str(p.resolve()).lower()
        if key not in seen:
            seen.add(key)
            out.append(p)
    return sorted(out)

def backup_stage3_outputs(tag: str):
    backup_dir = BACKUP_ROOT / tag
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    backup_dir.mkdir(parents=True, exist_ok=True)

    manifest = {}
    for p in stage3_output_files():
        rel = p.relative_to(STAGE3)
        dest = backup_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
        manifest[str(rel)] = sha256_file(p)
    return backup_dir, manifest

def restore_stage3_outputs(backup_dir: Path, manifest: dict):
    before = {k.lower() for k in manifest}
    for p in stage3_output_files():
        rel = str(p.relative_to(STAGE3))
        if rel.lower() not in before:
            p.unlink()

    for rel, expected_hash in manifest.items():
        src = backup_dir / rel
        dst = STAGE3 / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        if sha256_file(dst) != expected_hash:
            raise RuntimeError(f"Failed to restore frozen Stage 3 artifact: {dst}")

def patch_generator(source_text: str, condition: dict) -> str:
    text = source_text
    tag = condition["name"]
    namespace = f"experiment5A03_{tag}"

    root_pattern = re.compile(r"^ROOT\s*=.*$", re.MULTILINE)
    if not root_pattern.search(text):
        raise RuntimeError("Could not locate ROOT assignment.")
    text = root_pattern.sub(
        lambda _m: (
            'ROOT = Path(r"C:\\robot_research\\robot_recovery_stage3_selective_replanning")\n'
            'STAGE5_ROOT = Path(r"C:\\robot_research\\robot_recovery_stage5_lifelong_recovery")'
        ),
        text,
        count=1,
    )

    seed_pattern = re.compile(r"^NEW_SEEDS\s*=.*$", re.MULTILINE)
    if not seed_pattern.search(text):
        raise RuntimeError("Could not locate NEW_SEEDS.")
    text = seed_pattern.sub(lambda _m: f"NEW_SEEDS = {DEV_SEEDS!r}", text, count=1)

    min_pattern = re.compile(r"^OOD_MIN\s*=\s*[0-9.]+.*$", re.MULTILINE)
    max_pattern = re.compile(r"^OOD_MAX\s*=\s*[0-9.]+.*$", re.MULTILINE)
    if not min_pattern.search(text) or not max_pattern.search(text):
        raise RuntimeError("Could not locate OOD_MIN/OOD_MAX.")
    text = min_pattern.sub(
        lambda _m: f'OOD_MIN = {condition["min_slip"]}',
        text, count=1
    )
    text = max_pattern.sub(
        lambda _m: f'OOD_MAX = {condition["max_slip"]}',
        text, count=1
    )

    clone_pattern = re.compile(r"^CLONE\s*=.*$", re.MULTILINE)
    if not clone_pattern.search(text):
        raise RuntimeError("Could not locate CLONE.")
    text = clone_pattern.sub(
        lambda _m: f'CLONE = STAGE5_ROOT / "_experiment5A03_{tag}_stage2_clone"',
        text,
        count=1,
    )

    # Give the calibration run its own namespace so the completed Stage 3 14G
    # guard does not block it.
    text = text.replace("experiment14G", namespace)

    # Redirect all newly namespaced generator artifacts into Stage 5.
    results_pat = re.compile(
        rf'ROOT\s*/\s*"results"\s*/\s*("{re.escape(namespace)}[^"]*")'
    )
    text = results_pat.sub(
        lambda m: f'STAGE5_ROOT / "results" / {m.group(1)}',
        text
    )
    data_pat = re.compile(
        rf'ROOT\s*/\s*"data"\s*/\s*("{re.escape(namespace)}[^"]*")'
    )
    text = data_pat.sub(
        lambda m: f'STAGE5_ROOT / "data" / {m.group(1)}',
        text
    )

    return text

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
    for root in [STAGE3/"data", STAGE3/"results", STAGE5/"data", STAGE5/"results"]:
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
            if len(df) == EXPECTED_EPISODES and seeds == sorted(DEV_SEEDS):
                candidates.append((p, df))
    if not candidates:
        raise FileNotFoundError(
            f"Could not locate a {EXPECTED_EPISODES}-row paired output for development seeds."
        )
    candidates.sort(key=lambda x: x[0].stat().st_mtime, reverse=True)
    return candidates[0]

def analyze_condition(df: pd.DataFrame, frozen, condition: dict):
    rows = []
    scaler = frozen["scaler"]
    features = frozen["features"]

    for _, r in df.iterrows():
        q_raw = np.array(
            [float(r[FEATURE_MAP[f]]) for f in features],
            dtype=float
        ).reshape(1, -1)
        q = scaler.transform(q_raw)[0]
        mem_pred, conf, nearest = weighted_knn_predict(frozen, q)

        gate_choice = normalize_gate_choice(r["frozen_gate_choice"])
        final_choice = gate_choice if mem_pred == "ABSTAIN" else mem_pred

        keep_success = int(float(r["15J_success"]))
        replan_success = int(float(r["15K_v2_success"]))
        s3_success = int(float(r["frozen_gate_success"]))
        oracle_success = int(float(r["oracle_success"]))
        s4_success = keep_success if final_choice == "KEEP" else replan_success

        rows.append({
            "condition": condition["name"],
            "seed_base": int(r["seed_base"]),
            "seed": int(r["seed"]),
            "trial": int(r["trial"]),
            "stage3_choice": gate_choice,
            "stage4_choice": final_choice,
            "memory_prediction": mem_pred,
            "memory_confidence": conf,
            "nearest_memory_distance": nearest,
            "stage3_success": s3_success,
            "stage4_success": s4_success,
            "oracle_success": oracle_success,
            "decision_changed": int(final_choice != gate_choice),
            "failure_sequence_analysis_only": " -> ".join(
                [str(r["failure1"]), str(r["failure2"]), str(r["failure3"])]
            ),
        })

    out = pd.DataFrame(rows)
    s3 = float(out.stage3_success.mean())
    s4 = float(out.stage4_success.mean())
    oracle = float(out.oracle_success.mean())
    gap = oracle - s4

    qualifies = (
        oracle >= SELECTION_RULE["min_oracle_success"]
        and s4 >= SELECTION_RULE["min_stage4_success"]
        and gap * 100.0 >= SELECTION_RULE["min_headroom_pp"]
    )

    return out, {
        "condition": condition["name"],
        "min_slip": condition["min_slip"],
        "max_slip": condition["max_slip"],
        "n": len(out),
        "stage3_success": s3,
        "stage4_fixed_memory_success": s4,
        "oracle_success": oracle,
        "headroom_pp": 100.0 * gap,
        "decision_change_rate": float(out.decision_changed.mean()),
        "mean_nearest_memory_distance": float(out.nearest_memory_distance.mean()),
        "qualifies": bool(qualifies),
    }

def main():
    for sub in ["archive", "results", "data", "config"]:
        (STAGE5/sub).mkdir(parents=True, exist_ok=True)

    for p in [SOURCE, MODEL_PATH, MANIFEST_PATH, MEMORY_PATH, PLAN_PATH]:
        if not p.exists():
            raise FileNotFoundError(p)

    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    if sorted(plan["development_only_seeds"]) != sorted(DEV_SEEDS):
        raise RuntimeError("Development seeds differ from frozen Experiment 5A-02 plan.")

    final_seeds = set(plan["final_stage5_seeds_reserved_untouched"])
    if final_seeds.intersection(DEV_SEEDS):
        raise RuntimeError("Development seeds overlap final Stage 5 seeds.")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    frozen = joblib.load(MODEL_PATH)

    if manifest.get("memory_source_sha256") != sha256_file(MEMORY_PATH):
        raise RuntimeError("Frozen Stage 4 memory hash mismatch.")
    if manifest.get("model_sha256") != sha256_file(MODEL_PATH):
        raise RuntimeError("Frozen Stage 4 model hash mismatch.")

    source_hash = sha256_file(SOURCE)

    prereg = {
        "experiment": "5A-03",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "development_only": True,
        "development_seeds": DEV_SEEDS,
        "final_stage5_seeds_touched": False,
        "candidate_ranges": CANDIDATES,
        "selection_rule": SELECTION_RULE,
        "frozen_stage4_model_sha256": sha256_file(MODEL_PATH),
        "frozen_stage4_memory_sha256": sha256_file(MEMORY_PATH),
    }
    (STAGE5/"results"/"experiment5A03_preregistered_manifest.json").write_text(
        json.dumps(prereg, indent=2), encoding="utf-8"
    )

    print("=" * 110)
    print("STAGE 5A EXPERIMENT 03: DEVELOPMENT-ONLY SEVERITY CALIBRATION")
    print("=" * 110)
    print("Development seeds:", DEV_SEEDS)
    print("Final Stage 5 seeds used: NO")
    print("Selection rule frozen before outcomes:")
    print(
        f"  oracle >= {SELECTION_RULE['min_oracle_success']:.2f}, "
        f"Stage4 >= {SELECTION_RULE['min_stage4_success']:.2f}, "
        f"headroom >= {SELECTION_RULE['min_headroom_pp']:.1f} pp; "
        "choose mildest qualifying regime"
    )

    all_episode_frames = []
    summaries = []

    for condition in CANDIDATES:
        tag = condition["name"]
        print()
        print("-" * 110)
        print(
            f"RUNNING {tag}: "
            f"{condition['min_slip']:.2f}-{condition['max_slip']:.2f} m"
        )
        print("-" * 110)

        clone_dir = STAGE5 / f"_experiment5A03_{tag}_stage2_clone"
        if clone_dir.exists():
            shutil.rmtree(clone_dir)

        patched_path = STAGE5 / "archive" / f"experiment5A03_{tag}_generator.py"
        console_path = STAGE5 / "results" / f"experiment5A03_{tag}_console.txt"
        canonical_path = STAGE5 / "data" / f"experiment5A03_{tag}_paired.csv"

        backup_dir, before_manifest = backup_stage3_outputs(tag)

        patched_text = patch_generator(
            SOURCE.read_text(encoding="utf-8"), condition
        )
        patched_path.write_text(patched_text, encoding="utf-8")

        try:
            proc = subprocess.run(
                [sys.executable, str(patched_path)],
                cwd=str(STAGE5),
                text=True,
                capture_output=True,
            )
            console_path.write_text(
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
                    f"{tag} generator failed with return code {proc.returncode}. "
                    f"See {console_path}"
                )

            source_path, fresh_df = identify_fresh_paired()
            shutil.copy2(source_path, canonical_path)

        finally:
            restore_stage3_outputs(backup_dir, before_manifest)

        if sha256_file(SOURCE) != source_hash:
            raise RuntimeError("Frozen Stage 3 generator source changed.")

        df = pd.read_csv(canonical_path)
        episodes, summary = analyze_condition(df, frozen, condition)
        episodes.to_csv(
            STAGE5/"results"/f"experiment5A03_{tag}_episode_analysis.csv",
            index=False, encoding="utf-8-sig"
        )
        all_episode_frames.append(episodes)
        summaries.append(summary)

        print(
            f"{tag}: Stage3={summary['stage3_success']:.3f}  "
            f"Stage4={summary['stage4_fixed_memory_success']:.3f}  "
            f"Oracle={summary['oracle_success']:.3f}  "
            f"Headroom={summary['headroom_pp']:.2f} pp  "
            f"QUALIFIES={summary['qualifies']}"
        )

    table = pd.DataFrame(summaries)
    table.to_csv(TABLE_PATH, index=False, encoding="utf-8-sig")

    combined = pd.concat(all_episode_frames, ignore_index=True)
    combined.to_csv(
        STAGE5/"results"/"experiment5A03_all_episode_analysis.csv",
        index=False, encoding="utf-8-sig"
    )

    qualifying = [s for s in summaries if s["qualifies"]]
    selected = qualifying[0] if qualifying else None

    selection_record = {
        "experiment": "5A-03",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "selection_rule": SELECTION_RULE,
        "development_seeds": DEV_SEEDS,
        "final_stage5_seeds_used": False,
        "candidate_results": summaries,
        "selected_regime": selected,
        "status": (
            "PASS_REGIME_SELECTED"
            if selected is not None
            else "NO_CANDIDATE_QUALIFIED"
        ),
        "next_experiment": (
            "5A-04: develop the factual-only sequential memory-update rule "
            "using the selected development regime only."
            if selected is not None
            else
            "Design one additional development-only severity candidate before "
            "touching the final Stage 5 stream."
        ),
    }
    SELECTED_PATH.write_text(json.dumps(selection_record, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(json.dumps(selection_record, indent=2), encoding="utf-8")

    print()
    print("=" * 110)
    print("CALIBRATION SUMMARY")
    print("=" * 110)
    for s in summaries:
        print(
            f"{s['condition']:16s} "
            f"S3={s['stage3_success']:.3f} "
            f"S4={s['stage4_fixed_memory_success']:.3f} "
            f"oracle={s['oracle_success']:.3f} "
            f"headroom={s['headroom_pp']:.2f} pp "
            f"qualifies={s['qualifies']}"
        )

    if selected:
        print()
        print("SELECTED DEVELOPMENT REGIME:")
        print(
            f"  {selected['condition']} "
            f"({selected['min_slip']:.2f}-{selected['max_slip']:.2f} m)"
        )
        print("STATUS: PASS_REGIME_SELECTED")
        print()
        print("Next: 5A-04 factual-only sequential memory-update development.")
    else:
        print()
        print("STATUS: NO_CANDIDATE_QUALIFIED")
        print("Do not use final Stage 5 seeds.")
        print("We will add one development-only candidate based on these diagnostics.")

    print()
    print("Saved:", TABLE_PATH)
    print("Saved:", SELECTED_PATH)
    print("Frozen Stage 3 outputs restored: YES")

if __name__ == "__main__":
    main()
