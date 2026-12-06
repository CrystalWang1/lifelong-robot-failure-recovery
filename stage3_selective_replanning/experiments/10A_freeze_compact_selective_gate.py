#!/usr/bin/env python
"""
Stage 3 Experiment 10A — Freeze Compact Selective-Replanning Gate
================================================================

Purpose
-------
Freeze the Stage 3 selector BEFORE any prospective evaluation.

Experiment 09 showed the most defensible compact architecture is:

    original-plan confidence
        dp_local_best3_p

    + four verified post-action execution signals
        dp_local_s2_state_change_magnitude
        dp_local_s2_last_action_changed_state
        dp_local_s2_ik_failed
        dp_local_s2_estimated_shift_m_filled

This 5-feature logistic gate achieved:
- 99.0% leave-one-seed-set-out policy success
- 98.67% leave-one-failure-triple-out policy success

The simpler confidence-only threshold was useful mechanistically, but weaker.
Therefore the final Stage 3 gate is frozen as a 5-feature logistic model.

Scientific rule
---------------
After this script is run, DO NOT tune:
- feature membership,
- preprocessing,
- class weighting,
- C,
- decision threshold,
- or model family

using the prospective test set.

The prospective evaluation must be untouched.

Input
-----
data/experiment06_merged_decision_outcomes.csv

Outputs
-------
models/experiment10A_frozen_compact_gate.joblib
models/experiment10A_frozen_compact_gate_manifest.json
results/experiment10A_training_fit_predictions.csv
results/experiment10A_training_summary.json

Run
---
python experiments\\10A_freeze_compact_selective_gate.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


THIS_FILE = Path(__file__).resolve()
STAGE3_ROOT = THIS_FILE.parents[1]
INPUT_PATH = STAGE3_ROOT / "data" / "experiment06_merged_decision_outcomes.csv"

MODELS_DIR = STAGE3_ROOT / "models"
RESULTS_DIR = STAGE3_ROOT / "results"

MODEL_PATH = MODELS_DIR / "experiment10A_frozen_compact_gate.joblib"
MANIFEST_PATH = MODELS_DIR / "experiment10A_frozen_compact_gate_manifest.json"
TRAIN_PRED_PATH = RESULTS_DIR / "experiment10A_training_fit_predictions.csv"
SUMMARY_PATH = RESULTS_DIR / "experiment10A_training_summary.json"

KEEP_LABEL = "KEEP_BETTER"
REPLAN_LABEL = "REPLAN_BETTER"

FEATURES = [
    "dp_local_best3_p",
    "dp_local_s2_state_change_magnitude",
    "dp_local_s2_last_action_changed_state",
    "dp_local_s2_ik_failed",
    "dp_local_s2_estimated_shift_m_filled",
]

FROZEN_SPEC = {
    "model_family": "logistic_regression",
    "features": FEATURES,
    "training_rows": "decision-critical episodes only",
    "preprocessing": {
        "numeric_imputation": "median",
        "scaling": "StandardScaler",
    },
    "hyperparameters": {
        "class_weight": "balanced",
        "C": 1.0,
        "solver": "liblinear",
        "max_iter": 5000,
        "random_state": 20261019,
    },
    "decision_rule": {
        "threshold": 0.5,
        "positive_class": "REPLAN_BETTER",
        "if_probability_gte_threshold": "REPLAN",
        "otherwise": "KEEP_PLAN",
    },
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=INPUT_PATH)
    p.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an already frozen model. Avoid after prospective testing begins.",
    )
    return p.parse_args()


def sha256_file(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def to_binary(s):
    if pd.api.types.is_bool_dtype(s):
        return s.astype(int)
    n = pd.to_numeric(s, errors="coerce")
    if n.notna().all():
        return n.astype(int)
    raise RuntimeError(f"Cannot convert {s.name} to binary.")


def build_model():
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    prep = ColumnTransformer([
        ("num", numeric_pipe, FEATURES),
    ])

    clf = LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        C=1.0,
        solver="liblinear",
        random_state=20261019,
    )

    return Pipeline([
        ("prep", prep),
        ("clf", clf),
    ])


def main():
    args = parse_args()
    input_path = args.input.resolve()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 116)
    print("STAGE 3 — EXPERIMENT 10A: FREEZE COMPACT SELECTIVE-REPLANNING GATE")
    print("=" * 116)
    print(f"Input: {input_path}")

    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    if (MODEL_PATH.exists() or MANIFEST_PATH.exists()) and not args.force:
        raise RuntimeError(
            "A frozen Experiment 10A model/manifest already exists.\n"
            "Refusing to overwrite it because doing so after prospective testing "
            "would invalidate the preregistered-style evaluation.\n"
            "Use --force only if prospective testing has NOT begun."
        )

    df = pd.read_csv(input_path)

    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing frozen gate features: {missing}")

    required = [
        "stage3_decision_critical",
        "stage3_selective_label",
        "15J_success",
        "15K_v2_success",
    ]
    missing_req = [c for c in required if c not in df.columns]
    if missing_req:
        raise RuntimeError(f"Missing required columns: {missing_req}")

    critical = df["stage3_decision_critical"].astype(int).eq(1)
    train = df.loc[critical].copy()

    if len(train) != 97:
        raise RuntimeError(
            f"Expected 97 decision-critical training episodes; found {len(train)}."
        )

    y = train["stage3_selective_label"].map({
        KEEP_LABEL: 0,
        REPLAN_LABEL: 1,
    })

    if y.isna().any():
        raise RuntimeError("Unexpected target label in critical subset.")

    print("\nFROZEN FEATURE SET")
    print("-" * 116)
    for c in FEATURES:
        print(f"  {c}")

    print("\nTRAINING CLASS COUNTS")
    print("-" * 116)
    print(f"KEEP_BETTER:   {int((y == 0).sum())}")
    print(f"REPLAN_BETTER: {int((y == 1).sum())}")

    model = build_model()
    model.fit(train[FEATURES], y)

    # Store feature schema along with model for safer prospective loading.
    artifact = {
        "pipeline": model,
        "features": FEATURES,
        "positive_class": REPLAN_LABEL,
        "decision_threshold": 0.5,
        "frozen_spec": FROZEN_SPEC,
    }
    joblib.dump(artifact, MODEL_PATH)

    # Training fit shown only as a sanity check; not a generalization estimate.
    prob = model.predict_proba(train[FEATURES])[:, 1]
    pred = (prob >= 0.5).astype(int)

    train_out = train[
        [c for c in [
            "seed_set", "seed_base", "seed", "trial",
            "failure1", "failure2", "failure3",
            "stage3_selective_label",
        ] if c in train.columns]
    ].copy()
    train_out["true_replan_better"] = y.to_numpy()
    train_out["predicted_replan_probability"] = prob
    train_out["predicted_replan"] = pred
    train_out["predicted_choice"] = np.where(
        pred == 1, "REPLAN", "KEEP_PLAN"
    )
    train_out.to_csv(TRAIN_PRED_PATH, index=False)

    training_accuracy = float(accuracy_score(y, pred))
    training_balanced_accuracy = float(balanced_accuracy_score(y, pred))

    # Extract standardized logistic coefficients.
    coef = model.named_steps["clf"].coef_[0]
    coefficient_map = {
        f: float(v)
        for f, v in zip(FEATURES, coef)
    }
    intercept = float(model.named_steps["clf"].intercept_[0])

    manifest = {
        "freeze_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "Stage 3 selective replanning",
        "status": "FROZEN_BEFORE_PROSPECTIVE_TEST",
        "source_training_file": str(input_path),
        "source_training_sha256": sha256_file(input_path),
        "model_file": str(MODEL_PATH),
        "training_rows_total": int(len(df)),
        "training_rows_decision_critical": int(len(train)),
        "class_counts": {
            "KEEP_BETTER": int((y == 0).sum()),
            "REPLAN_BETTER": int((y == 1).sum()),
        },
        "frozen_spec": FROZEN_SPEC,
        "standardized_logistic_coefficients": coefficient_map,
        "intercept": intercept,
        "development_evidence": {
            "experiment07_seed_set_cv_best_policy_success": 0.990000,
            "experiment09_failure_triple_cv_compact_policy_success": 0.986667,
            "experiment09_seed_set_cv_compact_policy_success": 0.990000,
            "confidence_only_threshold_failure_triple_cv": 0.963333,
        },
        "prospective_test_rule": (
            "No feature, hyperparameter, preprocessing, model-family, or "
            "decision-threshold changes are permitted after viewing prospective "
            "test outcomes. Prospective episodes must not be used for retraining."
        ),
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    summary = {
        "training_accuracy_sanity_check": training_accuracy,
        "training_balanced_accuracy_sanity_check": training_balanced_accuracy,
        "coefficients": coefficient_map,
        "intercept": intercept,
        "model_sha256": sha256_file(MODEL_PATH),
        "manifest_sha256": sha256_file(MANIFEST_PATH),
        "next_step": (
            "Run a new untouched prospective seed benchmark using this frozen "
            "artifact. Do not refit or tune this model on prospective episodes."
        ),
    }
    SUMMARY_PATH.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nFROZEN MODEL")
    print("-" * 116)
    print(MODEL_PATH)
    print(MANIFEST_PATH)

    print("\nSTANDARDIZED LOGISTIC COEFFICIENTS")
    print("-" * 116)
    for k, v in sorted(
        coefficient_map.items(),
        key=lambda kv: abs(kv[1]),
        reverse=True,
    ):
        print(f"{k:<55} {v:+.6f}")
    print(f"{'INTERCEPT':<55} {intercept:+.6f}")

    print("\nTRAINING-FIT SANITY CHECK — NOT A GENERALIZATION RESULT")
    print("-" * 116)
    print(f"Accuracy:          {training_accuracy:.3%}")
    print(f"Balanced accuracy: {training_balanced_accuracy:.3%}")

    print("\nFREEZE COMPLETE")
    print("-" * 116)
    print(
        "The 5-feature selector is now frozen. The next experiment must be a "
        "new prospective evaluation with no additional gate tuning."
    )

    print("\nOUTPUTS")
    print("-" * 116)
    print(MODEL_PATH)
    print(MANIFEST_PATH)
    print(TRAIN_PRED_PATH)
    print(SUMMARY_PATH)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
