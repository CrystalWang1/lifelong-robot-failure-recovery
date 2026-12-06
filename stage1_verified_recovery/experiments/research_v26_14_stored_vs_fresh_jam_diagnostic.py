"""
V26.14 DIAGNOSTIC: STORED-JAM VS FRESH-JAM FEATURE SHIFT

Purpose
-------
Diagnose why V26.13 candidates retain the stored RETRY_MOTION examples but
select a different action on fresh held-out actuator-jam states.

This script does NOT call the LLM and does NOT change/promote any model.

It compares:
A) stored V26.10 validated RETRY_MOTION states,
B) the exact fresh jam state produced by the current held-out jam generator,
C) V26.13 validated RETRY_ARM_IK states.

It also reconstructs the final rejected V26.13 candidate from the saved
training history and compares predictions/probabilities from:
- original V26.10 student
- reconstructed rejected V26.13 candidate

Outputs
-------
results/research_v26_14_feature_shift_summary.csv
results/research_v26_14_prediction_summary.csv
data/research_v26_14_state_comparison.csv
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
DATA = ROOT / "data"
RES = ROOT / "results"
MOD = ROOT / "models"

V24_PATH = EXP / "research_v24_ur5e_workcell_transfer_OWN_REPO.py"

DEFAULT_STUDENT = MOD / "open_world_v26_10_joint_retention_adaptive_xgb.joblib"
DEFAULT_PRIOR_KB = DATA / "research_v26_10_validated_recovery_kb.csv"
DEFAULT_V26_13_KB = DATA / "research_v26_13_validated_recovery_kb.csv"
DEFAULT_TRAIN = DATA / "research_v26_13_training_history.csv"

SHIFT_OUT = RES / "research_v26_14_feature_shift_summary.csv"
PRED_OUT = RES / "research_v26_14_prediction_summary.csv"
STATE_OUT = DATA / "research_v26_14_state_comparison.csv"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student-model", default=str(DEFAULT_STUDENT))
    ap.add_argument("--prior-kb", default=str(DEFAULT_PRIOR_KB))
    ap.add_argument("--v26-13-kb", default=str(DEFAULT_V26_13_KB))
    ap.add_argument("--training-history", default=str(DEFAULT_TRAIN))
    ap.add_argument("--progress-patience", type=int, default=3)
    ap.add_argument("--fresh-jam-copies", type=int, default=40)
    return ap.parse_args()


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def require(path: Path, label: str):
    if not path.exists():
        raise FileNotFoundError(f"{label} not found:\n  {path}")


def action_maps(bundle):
    amap = {str(k): int(v) for k, v in bundle["action_mapping"].items()}
    inv = {v: k for k, v in amap.items()}
    return amap, inv


def reconstruct_final_rejected_candidate(bundle, train_path: Path, features):
    train = pd.read_csv(train_path)

    if "trained_after_round" not in train.columns:
        raise RuntimeError(
            "training history has no 'trained_after_round' column."
        )

    final_round = int(pd.to_numeric(
        train["trained_after_round"], errors="coerce"
    ).max())

    t = train.loc[
        pd.to_numeric(train["trained_after_round"], errors="coerce").eq(final_round)
    ].copy()

    needed = set(features) | {"target_int", "sample_weight"}
    missing = needed - set(t.columns)
    if missing:
        raise RuntimeError(
            f"Training history missing columns: {sorted(missing)}"
        )

    X = t[features].astype(float)
    y = t["target_int"].astype(int)
    w = t["sample_weight"].astype(float)

    current_model = bundle["model"]
    cls = type(current_model)
    params = current_model.get_params(deep=False).copy()

    candidate = cls(**params)
    candidate.fit(X, y, sample_weight=w)

    return candidate, t, final_round


def predict_rows(model, X: pd.DataFrame, inv):
    pred_int = model.predict(X).astype(int)
    pred_action = [inv[int(x)] for x in pred_int]

    conf = np.full(len(X), np.nan)
    prob_by_action = {}

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
        conf = np.max(probs, axis=1)

        classes = [int(x) for x in model.classes_]
        for j, cls_int in enumerate(classes):
            action = inv.get(cls_int, f"CLASS_{cls_int}")
            prob_by_action[action] = probs[:, j]

    return pred_action, conf, prob_by_action


def numeric_feature_frame(df, features, defaults):
    out = pd.DataFrame(index=df.index)
    for f in features:
        if f in df.columns:
            out[f] = pd.to_numeric(df[f], errors="coerce").fillna(
                defaults.get(f, 0.0)
            )
        else:
            out[f] = defaults.get(f, 0.0)
    return out.astype(float)


def make_fresh_jam_states(v24, features, defaults, n, patience):
    state = v24.feature_state(
        features,
        0.0,
        int(patience),
    )
    base = {
        f: float(state.get(f, defaults.get(f, 0.0)))
        for f in features
    }

    rows = []
    for i in range(n):
        r = dict(base)
        r["state_group"] = "FRESH_JAM_EXACT"
        r["source_row"] = i + 1
        rows.append(r)

    return pd.DataFrame(rows), base


def feature_shift_summary(stored_jam, fresh_jam, ik_rows, features):
    records = []

    for f in features:
        a = stored_jam[f].astype(float)
        b = fresh_jam[f].astype(float)
        c = ik_rows[f].astype(float) if len(ik_rows) else pd.Series(dtype=float)

        a_mean = float(a.mean())
        a_std = float(a.std(ddof=0))
        b_mean = float(b.mean())
        c_mean = float(c.mean()) if len(c) else np.nan

        denom = a_std
        if denom < 1e-12:
            standardized_gap = (
                np.inf if abs(b_mean - a_mean) > 1e-12 else 0.0
            )
        else:
            standardized_gap = abs(b_mean - a_mean) / denom

        outside_range = int(
            b_mean < float(a.min()) - 1e-12
            or b_mean > float(a.max()) + 1e-12
        )

        records.append({
            "feature": f,
            "stored_jam_mean": a_mean,
            "stored_jam_std": a_std,
            "stored_jam_min": float(a.min()),
            "stored_jam_max": float(a.max()),
            "fresh_jam_mean": b_mean,
            "fresh_minus_stored": b_mean - a_mean,
            "abs_gap": abs(b_mean - a_mean),
            "standardized_gap": standardized_gap,
            "fresh_outside_stored_range": outside_range,
            "ik_mean": c_mean,
            "fresh_minus_ik": (
                b_mean - c_mean if np.isfinite(c_mean) else np.nan
            ),
        })

    out = pd.DataFrame(records)
    out["sort_gap"] = out["standardized_gap"].replace(
        [np.inf, -np.inf], 1e12
    )
    out = out.sort_values(
        ["fresh_outside_stored_range", "sort_gap", "abs_gap"],
        ascending=[False, False, False],
    ).drop(columns="sort_gap")
    return out.reset_index(drop=True)


def model_prediction_summary(
    model_name,
    model,
    groups,
    features,
    inv,
):
    rows = []

    for group_name, df in groups.items():
        X = df[features].astype(float)
        pred, conf, probs = predict_rows(model, X, inv)

        temp = pd.DataFrame({
            "predicted_action": pred,
            "confidence": conf,
        })

        counts = temp["predicted_action"].value_counts()
        dominant = counts.index[0]
        dominant_rate = float(counts.iloc[0] / len(temp))

        row = {
            "model": model_name,
            "state_group": group_name,
            "n": len(temp),
            "dominant_action": dominant,
            "dominant_action_rate": dominant_rate,
            "mean_confidence": float(np.nanmean(conf)),
            "retry_motion_rate": float(
                temp["predicted_action"].eq("RETRY_MOTION").mean()
            ),
            "retry_arm_ik_rate": float(
                temp["predicted_action"].eq("RETRY_ARM_IK").mean()
            ),
            "replan_observed_object_rate": float(
                temp["predicted_action"]
                .eq("REPLAN_ARM_TO_OBSERVED_OBJECT")
                .mean()
            ),
        }

        for action, values in probs.items():
            row[f"mean_prob__{action}"] = float(np.mean(values))

        rows.append(row)

    return pd.DataFrame(rows)


def main():
    args = parse_args()

    student_path = Path(args.student_model)
    prior_kb_path = Path(args.prior_kb)
    kb13_path = Path(args.v26_13_kb)
    train_path = Path(args.training_history)

    for pth, label in [
        (student_path, "V26.10 student"),
        (prior_kb_path, "V26.10 validated KB"),
        (kb13_path, "V26.13 cumulative KB"),
        (train_path, "V26.13 training history"),
        (V24_PATH, "V24 backend"),
    ]:
        require(pth, label)

    RES.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)

    v24 = load_module(V24_PATH, "research_v26_14_v24")
    defaults = getattr(v24, "HISTORY_DEFAULTS", {})

    bundle = joblib.load(student_path)
    required = {"model", "features", "action_mapping"}
    missing = required - set(bundle)
    if missing:
        raise RuntimeError(
            f"Student bundle missing keys: {sorted(missing)}"
        )

    original_model = bundle["model"]
    features = list(bundle["features"])
    amap, inv = action_maps(bundle)

    candidate, final_train, final_round = (
        reconstruct_final_rejected_candidate(
            bundle,
            train_path,
            features,
        )
    )

    prior_kb_raw = pd.read_csv(prior_kb_path)
    kb13_raw = pd.read_csv(kb13_path)

    prior_X = numeric_feature_frame(
        prior_kb_raw,
        features,
        defaults,
    )
    prior_X["validated_action"] = (
        prior_kb_raw["validated_action"].astype(str).str.upper().values
    )

    kb13_X = numeric_feature_frame(
        kb13_raw,
        features,
        defaults,
    )
    kb13_X["validated_action"] = (
        kb13_raw["validated_action"].astype(str).str.upper().values
    )

    stored_jam = prior_X.loc[
        prior_X["validated_action"].eq("RETRY_MOTION"),
        features,
    ].copy()

    stored_target = prior_X.loc[
        prior_X["validated_action"].eq("REPLAN_ARM_TO_OBSERVED_OBJECT"),
        features,
    ].copy()

    ik_rows = kb13_X.loc[
        kb13_X["validated_action"].eq("RETRY_ARM_IK"),
        features,
    ].copy()

    if stored_jam.empty:
        raise RuntimeError("No RETRY_MOTION rows found in V26.10 KB.")
    if ik_rows.empty:
        raise RuntimeError("No RETRY_ARM_IK rows found in V26.13 KB.")

    fresh_jam, exact_state = make_fresh_jam_states(
        v24,
        features,
        defaults,
        args.fresh_jam_copies,
        args.progress_patience,
    )

    # Combined state file.
    state_frames = []

    sj = stored_jam.copy()
    sj["state_group"] = "STORED_V26_10_JAM"
    sj["source_row"] = np.arange(1, len(sj) + 1)
    state_frames.append(sj)

    st = stored_target.copy()
    st["state_group"] = "STORED_V26_10_TARGET_DISPLACEMENT"
    st["source_row"] = np.arange(1, len(st) + 1)
    state_frames.append(st)

    ik = ik_rows.copy()
    ik["state_group"] = "V26_13_VALIDATED_IK"
    ik["source_row"] = np.arange(1, len(ik) + 1)
    state_frames.append(ik)

    state_frames.append(fresh_jam)

    states = pd.concat(
        state_frames,
        ignore_index=True,
        sort=False,
    )

    groups = {
        "STORED_V26_10_JAM": stored_jam,
        "FRESH_JAM_EXACT": fresh_jam[features],
        "STORED_V26_10_TARGET_DISPLACEMENT": stored_target,
        "V26_13_VALIDATED_IK": ik_rows,
    }

    pred_original = model_prediction_summary(
        "V26.10_ORIGINAL",
        original_model,
        groups,
        features,
        inv,
    )
    pred_candidate = model_prediction_summary(
        f"V26.13_REJECTED_CANDIDATE_ROUND_{final_round}",
        candidate,
        groups,
        features,
        inv,
    )

    pred_summary = pd.concat(
        [pred_original, pred_candidate],
        ignore_index=True,
        sort=False,
    )

    shift = feature_shift_summary(
        stored_jam,
        fresh_jam[features],
        ik_rows,
        features,
    )

    # Add both model predictions to each individual state row.
    Xall = states[features].astype(float)

    for model_label, model in [
        ("v26_10", original_model),
        ("v26_13_candidate", candidate),
    ]:
        pred, conf, probs = predict_rows(
            model,
            Xall,
            inv,
        )
        states[f"{model_label}_prediction"] = pred
        states[f"{model_label}_confidence"] = conf

        for action, vals in probs.items():
            states[
                f"{model_label}_prob__{action}"
            ] = vals

    states.to_csv(STATE_OUT, index=False)
    shift.to_csv(SHIFT_OUT, index=False)
    pred_summary.to_csv(PRED_OUT, index=False)

    print("=" * 150)
    print("V26.14 STORED-JAM VS FRESH-JAM DIAGNOSTIC")
    print("=" * 150)
    print(f"Original student:              {student_path}")
    print(f"Reconstructed candidate round: {final_round}")
    print(f"Stored jam rows:               {len(stored_jam)}")
    print(f"Stored target rows:            {len(stored_target)}")
    print(f"Validated IK rows:             {len(ik_rows)}")
    print(f"Fresh jam copies:              {len(fresh_jam)}")
    print()

    print("EXACT FRESH JAM STATE")
    print("-" * 150)
    for f in features:
        print(f"{f:36s} {exact_state[f]: .6f}")

    print()
    print("MODEL PREDICTION SUMMARY")
    print("-" * 150)
    display_cols = [
        "model",
        "state_group",
        "n",
        "dominant_action",
        "dominant_action_rate",
        "mean_confidence",
        "retry_motion_rate",
        "retry_arm_ik_rate",
        "replan_observed_object_rate",
    ]
    print(pred_summary[display_cols].to_string(index=False))

    print()
    print("TOP FEATURE SHIFTS: STORED JAM -> FRESH JAM")
    print("-" * 150)
    top = shift.loc[
        (shift["abs_gap"] > 1e-12)
        | (shift["fresh_outside_stored_range"].eq(1))
    ].head(18)

    if top.empty:
        print("No feature difference detected.")
    else:
        print(
            top[
                [
                    "feature",
                    "stored_jam_mean",
                    "stored_jam_min",
                    "stored_jam_max",
                    "fresh_jam_mean",
                    "fresh_minus_stored",
                    "fresh_outside_stored_range",
                    "ik_mean",
                ]
            ].to_string(index=False)
        )

    print()
    print("DIAGNOSTIC FLAGS")
    print("-" * 150)

    original_fresh = pred_summary.loc[
        (pred_summary["model"].eq("V26.10_ORIGINAL"))
        & (pred_summary["state_group"].eq("FRESH_JAM_EXACT"))
    ].iloc[0]

    candidate_stored = pred_summary.loc[
        pred_summary["model"].str.startswith("V26.13_REJECTED")
        & pred_summary["state_group"].eq("STORED_V26_10_JAM")
    ].iloc[0]

    candidate_fresh = pred_summary.loc[
        pred_summary["model"].str.startswith("V26.13_REJECTED")
        & pred_summary["state_group"].eq("FRESH_JAM_EXACT")
    ].iloc[0]

    print(
        f"Original V26.10 RETRY_MOTION on fresh jam: "
        f"{original_fresh['retry_motion_rate']:.4f}"
    )
    print(
        f"Rejected V26.13 candidate RETRY_MOTION on stored jam: "
        f"{candidate_stored['retry_motion_rate']:.4f}"
    )
    print(
        f"Rejected V26.13 candidate RETRY_MOTION on fresh jam: "
        f"{candidate_fresh['retry_motion_rate']:.4f}"
    )

    if (
        candidate_stored["retry_motion_rate"] >= 0.95
        and candidate_fresh["retry_motion_rate"] < 0.95
    ):
        print(
            "FLAG: candidate retains stored jam examples but does not "
            "generalize RETRY_MOTION to the fresh held-out jam state."
        )

    shifted = shift.loc[
        shift["fresh_outside_stored_range"].eq(1)
        & shift["abs_gap"].gt(1e-12)
    ]

    if len(shifted):
        print(
            "FLAG: fresh jam lies outside the stored jam range on: "
            + ", ".join(shifted["feature"].tolist())
        )

    print()
    print("Saved:")
    print(f"  {SHIFT_OUT}")
    print(f"  {PRED_OUT}")
    print(f"  {STATE_OUT}")
    print()
    print(
        "Interpretation: V26.14 is diagnostic only. It does not modify "
        "the lifelong learner. Use the feature-shift table to decide whether "
        "the next correction should target state construction, memory coverage, "
        "or the classifier."
    )


if __name__ == "__main__":
    main()
