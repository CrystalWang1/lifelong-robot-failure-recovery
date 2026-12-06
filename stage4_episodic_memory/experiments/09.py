from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")

MEMORY_PATH = STAGE4 / "data" / "episodic_memory.csv"
MODEL_PATH = STAGE4 / "models" / "experiment09_frozen_observable_knn5.joblib"
MANIFEST_PATH = STAGE4 / "models" / "experiment09_frozen_observable_knn5_manifest.json"
SUMMARY_PATH = STAGE4 / "results" / "experiment09_freeze_observable_policy_summary.json"

FEATURES = [
    "best3_p",
    "last_action_changed_state",
    "state_change_magnitude",
    "ik_failed",
    "estimated_shift_m_filled",
]

K = 5

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def weighted_knn_predict(X, y, q, k=5):
    d = np.sqrt(((X - q) ** 2).sum(axis=1))
    idx = np.argsort(d)[: min(k, len(d))]
    w = 1.0 / np.maximum(d[idx], 1e-9)

    yy = np.asarray(y)
    keep_w = float(w[yy[idx] == "KEEP"].sum())
    replan_w = float(w[yy[idx] == "REPLAN"].sum())

    if np.isclose(keep_w, replan_w):
        return "ABSTAIN", 0.0, float(d[idx[0]])

    pred = "KEEP" if keep_w > replan_w else "REPLAN"
    conf = abs(keep_w - replan_w) / (keep_w + replan_w)
    return pred, conf, float(d[idx[0]])

def main():
    if not MEMORY_PATH.exists():
        raise FileNotFoundError(MEMORY_PATH)

    mem = pd.read_csv(MEMORY_PATH)

    if len(mem) != 300:
        raise RuntimeError(f"Expected 300 historical memory rows, found {len(mem)}.")

    critical = mem[mem["oracle_meta_decision"].isin(["KEEP", "REPLAN"])].copy()

    if len(critical) != 112:
        raise RuntimeError(f"Expected 112 decision-critical rows, found {len(critical)}.")

    for c in FEATURES:
        critical[c] = pd.to_numeric(critical[c], errors="raise")
        mem[c] = pd.to_numeric(mem[c], errors="raise")

    scaler = StandardScaler()
    X = scaler.fit_transform(critical[FEATURES].to_numpy(float))
    y = critical["oracle_meta_decision"].to_numpy(str)

    frozen = {
        "policy_name": "Observable-only episodic weighted kNN",
        "features": FEATURES,
        "k": K,
        "scaler": scaler,
        "X_memory": X,
        "y_memory": y,
        "episode_ids": critical["episode_id"].astype(str).to_numpy(),
        "base_policy": "Frozen Stage 3 gate",
        "tie_behavior": "FALLBACK_TO_STAGE3_GATE",
        "memory_source_path": str(MEMORY_PATH),
        "memory_source_sha256": sha256_file(MEMORY_PATH),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(frozen, MODEL_PATH)

    # Development replay across all 300 historical episodes.
    preds = []
    successes = []
    changed = 0

    for _, r in mem.iterrows():
        q = scaler.transform(r[FEATURES].to_numpy(float).reshape(1, -1))[0]
        pred, conf, dist = weighted_knn_predict(X, y, q, K)

        gate = str(r["stage3_gate_decision"]).strip().upper()
        if gate not in {"KEEP", "REPLAN"}:
            raise RuntimeError(f"Unexpected Stage 3 gate decision: {gate}")

        choice = gate if pred == "ABSTAIN" else pred
        if choice != gate:
            changed += 1

        success = (
            int(r["keep_success_if_paired"])
            if choice == "KEEP"
            else int(r["replan_success_if_paired"])
        )

        preds.append(choice)
        successes.append(success)

    replay_success = float(np.mean(successes))
    stage3_success = float(pd.to_numeric(mem["final_success"]).mean())
    oracle_success = float(
        np.maximum(
            pd.to_numeric(mem["keep_success_if_paired"]).to_numpy(int),
            pd.to_numeric(mem["replan_success_if_paired"]).to_numpy(int),
        ).mean()
    )

    manifest = {
        "experiment": "09",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "FROZEN_BEFORE_NEW_PROSPECTIVE_TEST",
        "features": FEATURES,
        "k": K,
        "training_rows": len(critical),
        "label_counts": critical["oracle_meta_decision"].value_counts().to_dict(),
        "excluded_from_training": {
            "EQUIVALENT": int((mem["oracle_meta_decision"] == "EQUIVALENT").sum()),
            "BOTH_FAIL": int((mem["oracle_meta_decision"] == "BOTH_FAIL").sum()),
        },
        "explicitly_not_used": [
            "failure1",
            "failure2",
            "failure3",
            "failure_sequence",
            "future failure identity/order",
            "Experiment 07B prospective outcomes",
        ],
        "base_policy": "Frozen Stage 3 gate",
        "tie_behavior": "FALLBACK_TO_STAGE3_GATE",
        "memory_source_sha256": sha256_file(MEMORY_PATH),
        "model_path": str(MODEL_PATH),
        "model_sha256": sha256_file(MODEL_PATH),
        "prospective_rule": (
            "At the post-Step-1 decision point, standardize the five frozen Stage 3 observable "
            "features using the frozen scaler, retrieve the 5 nearest decision-critical historical "
            "episodes, and use inverse-distance weighted voting for KEEP vs REPLAN. "
            "If the weighted vote ties, use the unchanged frozen Stage 3 gate."
        ),
        "no_changes_after_new_test": True,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    summary = {
        "experiment": "09",
        "historical_development_replay_only": {
            "frozen_stage3_success": stage3_success,
            "observable_knn5_success": replay_success,
            "oracle_success": oracle_success,
            "decisions_changed_vs_stage3": changed,
        },
        "scientific_basis": (
            "Experiment 08A achieved 100% leave-one-seed-base-out accuracy and balanced accuracy "
            "for k=1,3,5,7,11 using only the five observable Stage 3 decision features. "
            "k=5 is frozen as the simple pre-specified middle setting."
        ),
        "status": "PASS_OBSERVABLE_POLICY_FROZEN",
        "next_experiment": (
            "Generate a completely new fresh-seed OOD batch and compare the frozen observable-only "
            "memory policy against the frozen Stage 3 gate."
        ),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 104)
    print("STAGE 4 EXPERIMENT 09: FREEZE OBSERVABLE-ONLY EPISODIC POLICY")
    print("=" * 104)
    print(f"Historical memory rows:       {len(mem)}")
    print(f"Decision-critical train rows: {len(critical)}")
    print(f"Frozen k:                     {K}")
    print("Features:")
    for f in FEATURES:
        print("  ", f)
    print()
    print("Explicitly excluded:")
    print("  failure sequence / future failure identity")
    print("  Experiment 07B outcomes")
    print()
    print("Historical replay only:")
    print(f"  Frozen Stage 3 success:      {stage3_success:.6f}")
    print(f"  Observable kNN5 success:     {replay_success:.6f}")
    print(f"  Oracle success:              {oracle_success:.6f}")
    print(f"  Decisions changed:           {changed}")
    print()
    print("Model:", MODEL_PATH)
    print("Manifest:", MANIFEST_PATH)
    print("Summary:", SUMMARY_PATH)
    print()
    print("STATUS: PASS_OBSERVABLE_POLICY_FROZEN")
    print()
    print("IMPORTANT: do not modify k, features, scaler, labels, or voting rule after this point.")
    print("Next: one completely new fresh-seed prospective Stage 4 test.")

if __name__ == "__main__":
    main()
