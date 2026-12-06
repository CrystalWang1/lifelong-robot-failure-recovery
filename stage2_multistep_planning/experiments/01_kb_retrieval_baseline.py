"""
Stage 2 Experiment 01 — Explicit KB Retrieval Baseline

Purpose
-------
Create the first clean Stage 2 baseline using the frozen Stage 1 validated
four-skill recovery memory.

This experiment intentionally DOES NOT train a new model.

It evaluates:
  A. exact-match retrieval (expected to have low leave-one-out coverage),
  B. 1-nearest-neighbor case retrieval,
  C. top-k similarity-weighted skill retrieval,
  D. robustness to nuisance-variable perturbations, and
  E. optionally, the frozen Stage 1 XGBoost student if its bundle exposes
     enough metadata to decode predictions safely.

Important scientific interpretation
-----------------------------------
This is an ACTION-SELECTION / MEMORY-RETRIEVAL baseline, not a physical
recovery-success experiment. Later Stage 2 experiments will execute selected
recoveries in the simulator.

Positive-memory handling follows the V26.15+ Stage 1 lesson:
  - keep a row if ANY success-status field explicitly equals 1;
  - keep legacy rows if ALL recognized success-status fields are missing;
  - drop rows only when success status is explicitly non-successful.

Default Stage 1 sources
-----------------------
Sibling repository:
  ..\\pybullet_failure_recover_mir250_ur5\\data\\research_v26_18_validated_recovery_kb.csv
  ..\\pybullet_failure_recover_mir250_ur5\\models\\open_world_v26_18_four_skill_adaptive_xgb.joblib

Outputs
-------
data\\validated_recovery_kb.csv
results\\experiment01_kb_source_audit.csv
results\\experiment01_leave_one_out_predictions.csv
results\\experiment01_leave_one_out_summary.csv
results\\experiment01_perturbation_predictions.csv
results\\experiment01_perturbation_summary.csv
results\\experiment01_stage1_xgb_predictions.csv          (when decodable)
results\\experiment01_stage1_xgb_summary.csv              (when decodable)
results\\experiment01_final_summary.csv
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.knowledge_base import RecoveryCase, RecoveryKnowledgeBase
from src.retrieval import RecoveryRetriever


FEATURES = [
    "front_min_clearance_m",
    "front_blockage_fraction",
    "lidar_best_heading_deg",
    "lidar_heading_span_deg",
    "lidar_best_margin_m",
    "lidar_confidence",
    "visibility_fraction",
    "valid_depth_fraction",
    "perception_confidence",
    "estimated_shift_m_filled",
    "shift_measurement_available",
    "observed_base_error_m",
    "ik_failed",
    "no_progress_count",
    "same_action_count",
    "last_action_changed_state",
    "state_change_magnitude",
    "repeated_no_progress_flag",
]

ACTIONS = [
    "REPLAN_BASE_PATH",
    "SEARCH_AND_REOBSERVE",
    "CORRECT_BASE_POSE",
    "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "RETRY_ARM_IK",
    "RETRY_MOTION",
    "REACQUIRE_OBJECT",
]

# Ordered aliases. We never silently guess if no supported action column exists.
ACTION_COLUMN_CANDIDATES = [
    "recovery_skill",
    "validated_action",
    "target_action",
    "correct_action",
    "teacher_action",
    "action",
    "recovery_action",
]

FAILURE_COLUMN_CANDIDATES = [
    "failure_family",
    "mechanism",
    "failure_type",
    "fault_type",
    "scenario",
]

SUCCESS_COLUMN_CANDIDATES = [
    "validated_success",
    "teacher_success",
    "teacher_recovery_success",
    "execution_success",
    "recovery_success",
    "physical_success",
    "success",
]

# The nuisance dimensions deliberately expanded in V26.16.
NUISANCE_RANGES = {
    "visibility_fraction": (0.40, 1.00),
    "valid_depth_fraction": (0.40, 1.00),
    "perception_confidence": (0.70, 1.00),
    "lidar_confidence": (0.80, 1.00),
}


def parse_args() -> argparse.Namespace:
    sibling = ROOT.parent / "pybullet_failure_recover_mir250_ur5"

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage1-kb",
        type=Path,
        default=sibling / "data" / "research_v26_18_validated_recovery_kb.csv",
    )
    ap.add_argument(
        "--stage1-model",
        type=Path,
        default=sibling / "models" / "open_world_v26_18_four_skill_adaptive_xgb.joblib",
    )
    ap.add_argument(
        "--output-kb",
        type=Path,
        default=ROOT / "data" / "validated_recovery_kb.csv",
    )
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--perturbations-per-case", type=int, default=25)
    ap.add_argument("--seed", type=int, default=62027)
    ap.add_argument(
        "--exact-tolerance",
        type=float,
        default=1e-12,
        help="Distance tolerance for exact-match coverage.",
    )
    ap.add_argument(
        "--skip-stage1-xgb",
        action="store_true",
        help="Skip optional frozen Stage 1 XGB comparison.",
    )
    return ap.parse_args()


def first_present(columns: Iterable[str], candidates: Iterable[str]) -> str | None:
    cols = set(columns)
    for c in candidates:
        if c in cols:
            return c
    return None


def canonical_action(value: Any) -> str | None:
    if pd.isna(value):
        return None

    s = str(value).strip()

    # Direct canonical action.
    if s in ACTIONS:
        return s

    # Numeric strings / ints are not decoded here without an explicit mapping.
    return None


def infer_failure_family(action: str) -> str:
    mapping = {
        "RETRY_MOTION": "TRANSIENT_ACTUATOR_JAM",
        "REPLAN_ARM_TO_OBSERVED_OBJECT": "POST_PLAN_TARGET_DISPLACEMENT",
        "RETRY_ARM_IK": "TRANSIENT_IK_FAILURE",
        "REACQUIRE_OBJECT": "POST_GRASP_OBJECT_LOSS",
    }
    return mapping.get(action, "UNKNOWN")


def row_is_validated_positive(row: pd.Series, success_cols: list[str]) -> bool:
    """
    V26.15+ memory-safe rule:
      - any explicit success == 1 -> keep
      - all recognized success fields missing -> keep legacy validated row
      - otherwise -> drop
    """
    if not success_cols:
        return True

    vals = []
    for c in success_cols:
        v = row.get(c, np.nan)
        if pd.isna(v):
            vals.append(np.nan)
        else:
            try:
                vals.append(float(v))
            except Exception:
                txt = str(v).strip().lower()
                if txt in {"true", "yes", "success", "passed", "pass"}:
                    vals.append(1.0)
                elif txt in {"false", "no", "failed", "fail"}:
                    vals.append(0.0)
                else:
                    vals.append(np.nan)

    finite = [v for v in vals if not pd.isna(v)]

    if any(v == 1.0 for v in finite):
        return True

    if len(finite) == 0:
        return True

    return False


def resolve_action_from_row(
    row: pd.Series,
    action_col: str,
) -> str | None:
    action = canonical_action(row.get(action_col))
    if action is not None:
        return action

    # Some historical KBs may contain multiple action fields.
    for c in ACTION_COLUMN_CANDIDATES:
        if c in row.index:
            action = canonical_action(row.get(c))
            if action is not None:
                return action

    return None


def build_stage2_kb(
    stage1_path: Path,
    output_path: Path,
) -> tuple[RecoveryKnowledgeBase, pd.DataFrame]:
    if not stage1_path.exists():
        raise FileNotFoundError(
            "Stage 1 validated KB was not found.\n"
            f"Expected:\n  {stage1_path}\n\n"
            "Use --stage1-kb to point to the frozen Stage 1 KB."
        )

    src = pd.read_csv(stage1_path)

    missing_features = [f for f in FEATURES if f not in src.columns]
    if missing_features:
        raise ValueError(
            "Stage 1 KB does not contain the expected 18 Stage 1 features.\n"
            f"Missing: {missing_features}\n"
            f"Available columns:\n{list(src.columns)}"
        )

    action_col = first_present(src.columns, ACTION_COLUMN_CANDIDATES)
    if action_col is None:
        raise ValueError(
            "Could not identify a recovery-action column.\n"
            f"Tried: {ACTION_COLUMN_CANDIDATES}\n"
            f"Available columns: {list(src.columns)}"
        )

    failure_col = first_present(src.columns, FAILURE_COLUMN_CANDIDATES)
    success_cols = [c for c in SUCCESS_COLUMN_CANDIDATES if c in src.columns]

    audit_rows = []
    cases = []

    for idx, row in src.iterrows():
        positive = row_is_validated_positive(row, success_cols)
        action = resolve_action_from_row(row, action_col)

        reason = "KEEP"
        if not positive:
            reason = "DROP_EXPLICIT_NON_SUCCESS"
        elif action is None:
            reason = "DROP_UNDECODABLE_ACTION"

        feature_missing = [
            f for f in FEATURES if pd.isna(row.get(f, np.nan))
        ]
        if positive and action is not None and feature_missing:
            reason = "DROP_MISSING_FEATURE"

        audit_rows.append(
            {
                "stage1_row_index": idx,
                "keep": int(reason == "KEEP"),
                "reason": reason,
                "resolved_action": action,
                "failure_family_source": failure_col or "inferred_from_action",
                "missing_feature_count": len(feature_missing),
            }
        )

        if reason != "KEEP":
            continue

        state = {f: float(row[f]) for f in FEATURES}

        if failure_col and not pd.isna(row.get(failure_col)):
            failure = str(row[failure_col]).strip()
        else:
            failure = infer_failure_family(action)

        cases.append(
            RecoveryCase(
                failure_family=failure,
                recovery_skill=action,
                state=state,
                validated_success=True,
                source_stage="stage1",
                source_version="V26.18_frozen_four_skill",
                provenance=str(stage1_path),
                case_id=f"stage1_{idx:05d}_{uuid.uuid4().hex[:8]}",
                notes="Imported by Stage2 Experiment 01 using memory-safe positive-row logic.",
            )
        )

    if len(cases) < 4:
        raise RuntimeError(
            f"Only {len(cases)} Stage 1 validated cases were importable. "
            "Inspect experiment01_kb_source_audit.csv after fixing schema."
        )

    # Rebuild atomically to avoid silently appending duplicates on rerun.
    if output_path.exists():
        output_path.unlink()

    kb = RecoveryKnowledgeBase(output_path)
    kb.add_cases(cases, save=True)

    required = {
        "RETRY_MOTION",
        "REPLAN_ARM_TO_OBSERVED_OBJECT",
        "RETRY_ARM_IK",
        "REACQUIRE_OBJECT",
    }
    present = set(kb.unique_skills())
    missing = sorted(required - present)
    if missing:
        raise AssertionError(
            "Imported KB is missing required Stage 1 skills:\n"
            f"  {missing}\n"
            f"Present skills:\n  {sorted(present)}"
        )

    audit = pd.DataFrame(audit_rows)
    return kb, audit


def exact_signature(state: dict[str, float]) -> tuple:
    return tuple(float(state[f]) for f in FEATURES)


def retrieval_predict(
    reference_kb: RecoveryKnowledgeBase,
    query_state: dict[str, float],
    top_k: int,
) -> tuple[str | None, float, int, list[str]]:
    """
    Similarity-weighted voting over retrieved cases.

    Returns:
      predicted_skill, winning_score, n_support, supporting_case_ids
    """
    retriever = RecoveryRetriever(
        reference_kb,
        features=FEATURES,
    )
    cases = retriever.retrieve_cases(
        query_state,
        top_k=max(top_k, 1),
    )

    if not cases:
        return None, 0.0, 0, []

    by_skill = defaultdict(list)
    for c in cases:
        by_skill[c.recovery_skill].append(c)

    scored = []
    for skill, xs in by_skill.items():
        # Sum similarity gives both closeness and support.
        score = float(sum(x.similarity for x in xs))
        best_d = float(min(x.distance for x in xs))
        scored.append((skill, score, best_d, xs))

    scored.sort(key=lambda z: (-z[1], z[2], z[0]))
    skill, score, _, xs = scored[0]

    return (
        skill,
        score,
        len(xs),
        [x.case_id for x in xs],
    )


def single_case_kb(rows: pd.DataFrame, path: Path) -> RecoveryKnowledgeBase:
    """
    Build a temporary in-memory-on-disk KB from already normalized Stage 2 rows.
    """
    if path.exists():
        path.unlink()

    temp = RecoveryKnowledgeBase(path)
    cases = []

    for _, row in rows.iterrows():
        cases.append(
            RecoveryCase(
                failure_family=str(row["failure_family"]),
                recovery_skill=str(row["recovery_skill"]),
                state=json.loads(str(row["state_json"])),
                validated_success=True,
                source_stage=str(row.get("source_stage", "stage1")),
                source_version=str(row.get("source_version", "")),
                provenance=str(row.get("provenance", "")),
                case_id=str(row["case_id"]),
                notes=str(row.get("notes", "")),
            )
        )

    temp.add_cases(cases, save=True)
    return temp


def leave_one_out_evaluation(
    kb: RecoveryKnowledgeBase,
    results_dir: Path,
    top_k: int,
    exact_tolerance: float,
) -> pd.DataFrame:
    df = kb.validated_cases().reset_index(drop=True)
    out = []

    temp_path = results_dir / "_experiment01_tmp_reference_kb.csv"

    for i, qrow in df.iterrows():
        ref = df.drop(index=i).reset_index(drop=True)
        ref_kb = single_case_kb(ref, temp_path)

        qstate = kb.decode_state(qrow)
        true_skill = str(qrow["recovery_skill"])

        retriever = RecoveryRetriever(ref_kb, features=FEATURES)
        nearest = retriever.retrieve_cases(qstate, top_k=1)

        if nearest:
            nn_skill = nearest[0].recovery_skill
            nn_distance = nearest[0].distance
            exact_match = int(nn_distance <= exact_tolerance)
            exact_skill = nn_skill if exact_match else None
        else:
            nn_skill = None
            nn_distance = np.nan
            exact_match = 0
            exact_skill = None

        weighted_skill, weighted_score, n_support, case_ids = retrieval_predict(
            ref_kb,
            qstate,
            top_k=top_k,
        )

        out.append(
            {
                "query_case_id": qrow["case_id"],
                "failure_family": qrow["failure_family"],
                "true_skill": true_skill,
                "exact_match_found": exact_match,
                "exact_predicted_skill": exact_skill,
                "exact_correct": int(exact_skill == true_skill) if exact_match else np.nan,
                "nn1_predicted_skill": nn_skill,
                "nn1_distance": nn_distance,
                "nn1_correct": int(nn_skill == true_skill),
                "weighted_topk_predicted_skill": weighted_skill,
                "weighted_topk_score": weighted_score,
                "weighted_topk_support": n_support,
                "weighted_topk_correct": int(weighted_skill == true_skill),
                "weighted_topk_supporting_case_ids": "|".join(case_ids),
            }
        )

    if temp_path.exists():
        temp_path.unlink()

    return pd.DataFrame(out)


def nuisance_perturb(
    state: dict[str, float],
    rng: np.random.Generator,
) -> dict[str, float]:
    q = dict(state)

    # Sample nuisance variables from the same predeclared operating envelopes
    # used to solve sparse old-skill coverage in V26.16.
    for f, (lo, hi) in NUISANCE_RANGES.items():
        q[f] = float(rng.uniform(lo, hi))

    # Very small measurement noise on continuous geometry/state variables.
    # Mechanism-defining history flags and ik_failed are NOT changed.
    small_noise = {
        "front_min_clearance_m": 0.01,
        "front_blockage_fraction": 0.03,
        "lidar_best_heading_deg": 2.0,
        "lidar_heading_span_deg": 2.0,
        "lidar_best_margin_m": 0.01,
        "observed_base_error_m": 0.003,
        "state_change_magnitude": 0.003,
    }

    for f, sd in small_noise.items():
        if f in q:
            q[f] = float(q[f] + rng.normal(0.0, sd))

    # Keep bounded fractions valid.
    for f in ["front_blockage_fraction", "visibility_fraction",
              "valid_depth_fraction", "perception_confidence", "lidar_confidence"]:
        if f in q:
            q[f] = float(np.clip(q[f], 0.0, 1.0))

    # Preserve Stage 1 causal distinction:
    # RETRY_MOTION may tolerate only small/non-actionable target shift.
    # We do not change estimated_shift_m_filled here because we do not know the
    # action inside this function. The original validated shift is preserved.

    return q


def perturbation_evaluation(
    kb: RecoveryKnowledgeBase,
    n_per_case: int,
    top_k: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = kb.validated_cases().reset_index(drop=True)
    retriever = RecoveryRetriever(kb, features=FEATURES)

    out = []
    for _, row in df.iterrows():
        state = kb.decode_state(row)
        true_skill = str(row["recovery_skill"])

        for j in range(n_per_case):
            q = nuisance_perturb(state, rng)

            nearest = retriever.retrieve_cases(q, top_k=1)
            nn_skill = nearest[0].recovery_skill if nearest else None
            nn_distance = nearest[0].distance if nearest else np.nan

            weighted_skill, score, n_support, ids = retrieval_predict(
                kb,
                q,
                top_k=top_k,
            )

            out.append(
                {
                    "source_case_id": row["case_id"],
                    "failure_family": row["failure_family"],
                    "true_skill": true_skill,
                    "perturbation_id": j,
                    "nn1_predicted_skill": nn_skill,
                    "nn1_distance": nn_distance,
                    "nn1_correct": int(nn_skill == true_skill),
                    "weighted_topk_predicted_skill": weighted_skill,
                    "weighted_topk_score": score,
                    "weighted_topk_support": n_support,
                    "weighted_topk_correct": int(weighted_skill == true_skill),
                    "weighted_topk_supporting_case_ids": "|".join(ids),
                }
            )

    return pd.DataFrame(out)


def summarize_predictions(
    pred: pd.DataFrame,
    prefix: str,
) -> pd.DataFrame:
    rows = []

    for label, group in [("OVERALL", pred)] + [
        (str(skill), g)
        for skill, g in pred.groupby("true_skill", dropna=False)
    ]:
        row = {
            "scope": label,
            "n": len(group),
        }

        if "exact_match_found" in group.columns:
            row["exact_coverage"] = float(
                pd.to_numeric(group["exact_match_found"], errors="coerce").mean()
            )
            covered = group.loc[
                pd.to_numeric(
                    group["exact_match_found"],
                    errors="coerce",
                ).fillna(0).eq(1)
            ]
            row["exact_accuracy_when_covered"] = (
                float(
                    pd.to_numeric(
                        covered["exact_correct"],
                        errors="coerce",
                    ).mean()
                )
                if len(covered)
                else np.nan
            )

        for col, out_name in [
            ("nn1_correct", "nn1_accuracy"),
            ("weighted_topk_correct", "weighted_topk_accuracy"),
        ]:
            if col in group.columns:
                row[out_name] = float(
                    pd.to_numeric(group[col], errors="coerce").mean()
                )

        rows.append(row)

    df = pd.DataFrame(rows)
    df.insert(0, "evaluation", prefix)
    return df


def unwrap_stage1_model(bundle: Any) -> tuple[Any | None, dict[int, str] | None, list[str] | None]:
    """
    Best-effort and conservative. We compare Stage 1 only if prediction labels
    can be decoded safely.
    """
    model = None
    id_to_action = None
    feature_names = None

    if hasattr(bundle, "predict"):
        model = bundle

    if isinstance(bundle, dict):
        for k in ["model", "classifier", "xgb", "student", "adaptive_model"]:
            if k in bundle and hasattr(bundle[k], "predict"):
                model = bundle[k]
                break

        for k in ["feature_names", "features", "feature_columns"]:
            if k in bundle and isinstance(bundle[k], (list, tuple)):
                feature_names = list(bundle[k])
                break

        # Direct id -> action mapping.
        for k in ["id_to_action", "label_to_action", "class_to_action"]:
            m = bundle.get(k)
            if isinstance(m, dict):
                trial = {}
                ok = True
                for key, val in m.items():
                    try:
                        ikey = int(key)
                    except Exception:
                        ok = False
                        break
                    if str(val) not in ACTIONS:
                        ok = False
                        break
                    trial[ikey] = str(val)
                if ok and trial:
                    id_to_action = trial
                    break

        # Invert action -> id mapping.
        if id_to_action is None:
            for k in ["action_to_id", "action_to_label", "action_mapping"]:
                m = bundle.get(k)
                if isinstance(m, dict):
                    trial = {}
                    ok = True
                    for key, val in m.items():
                        if str(key) not in ACTIONS:
                            ok = False
                            break
                        try:
                            trial[int(val)] = str(key)
                        except Exception:
                            ok = False
                            break
                    if ok and trial:
                        id_to_action = trial
                        break

    # sklearn/xgboost models sometimes expose feature names.
    if feature_names is None and model is not None:
        fn = getattr(model, "feature_names_in_", None)
        if fn is not None:
            feature_names = list(fn)

    return model, id_to_action, feature_names


def evaluate_stage1_xgb(
    model_path: Path,
    kb: RecoveryKnowledgeBase,
) -> tuple[pd.DataFrame | None, str]:
    if not model_path.exists():
        return None, f"Stage 1 model not found: {model_path}"

    try:
        bundle = joblib.load(model_path)
    except Exception as exc:
        return None, f"Could not load Stage 1 model: {type(exc).__name__}: {exc}"

    model, id_to_action, feature_names = unwrap_stage1_model(bundle)
    if model is None:
        return None, "Loaded Stage 1 bundle, but no predict-capable model was found."

    features = feature_names or FEATURES

    if not all(f in FEATURES for f in features):
        return None, (
            "Stage 1 model expects features that Experiment 01 cannot safely "
            f"reconstruct: {features}"
        )

    rows = []
    df = kb.validated_cases().reset_index(drop=True)

    for _, row in df.iterrows():
        state = kb.decode_state(row)
        x = pd.DataFrame([{f: float(state[f]) for f in features}])

        try:
            raw = model.predict(x)[0]
        except Exception:
            # Some XGB models trained on raw arrays reject DataFrame feature names.
            raw = model.predict(x.to_numpy())[0]

        if isinstance(raw, str):
            pred = raw if raw in ACTIONS else None
        else:
            try:
                pred = id_to_action.get(int(raw)) if id_to_action else None
            except Exception:
                pred = None

        if pred is None:
            return None, (
                "Stage 1 model predictions are numeric/opaque and the bundle "
                "does not expose a safe action-label mapping. XGB comparison "
                "was skipped rather than guessing."
            )

        true_skill = str(row["recovery_skill"])
        rows.append(
            {
                "case_id": row["case_id"],
                "failure_family": row["failure_family"],
                "true_skill": true_skill,
                "stage1_xgb_predicted_skill": pred,
                "stage1_xgb_correct": int(pred == true_skill),
            }
        )

    return pd.DataFrame(rows), "OK"


def main() -> None:
    args = parse_args()

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    args.output_kb.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 120)
    print("STAGE 2 — EXPERIMENT 01: EXPLICIT KB RETRIEVAL BASELINE")
    print("=" * 120)
    print(f"Stage 1 KB:     {args.stage1_kb}")
    print(f"Stage 1 model:  {args.stage1_model}")
    print(f"Stage 2 KB:     {args.output_kb}")
    print(f"Top-k vote:     {args.top_k}")
    print(f"Perturb/case:   {args.perturbations_per_case}")
    print(f"Seed:           {args.seed}")
    print()

    kb, audit = build_stage2_kb(
        args.stage1_kb,
        args.output_kb,
    )

    audit_path = results_dir / "experiment01_kb_source_audit.csv"
    audit.to_csv(audit_path, index=False)

    print("Imported validated Stage 1 memory")
    print("-" * 120)
    report = kb.integrity_report()
    print(json.dumps(report, indent=2))

    counts = (
        kb.validated_cases()["recovery_skill"]
        .value_counts()
        .rename_axis("recovery_skill")
        .reset_index(name="n")
    )
    print()
    print(counts.to_string(index=False))

    # ---------------- LOO ----------------
    loo = leave_one_out_evaluation(
        kb,
        results_dir,
        top_k=args.top_k,
        exact_tolerance=args.exact_tolerance,
    )

    loo_path = results_dir / "experiment01_leave_one_out_predictions.csv"
    loo.to_csv(loo_path, index=False)

    loo_summary = summarize_predictions(
        loo,
        "leave_one_out_validated_cases",
    )
    loo_summary_path = results_dir / "experiment01_leave_one_out_summary.csv"
    loo_summary.to_csv(loo_summary_path, index=False)

    print()
    print("=" * 120)
    print("LEAVE-ONE-OUT RETRIEVAL")
    print("=" * 120)
    print(loo_summary.to_string(index=False))

    # ---------------- nuisance robustness ----------------
    pert = perturbation_evaluation(
        kb,
        n_per_case=args.perturbations_per_case,
        top_k=args.top_k,
        seed=args.seed,
    )

    pert_path = results_dir / "experiment01_perturbation_predictions.csv"
    pert.to_csv(pert_path, index=False)

    pert_summary = summarize_predictions(
        pert,
        "nuisance_perturbation",
    )
    pert_summary_path = results_dir / "experiment01_perturbation_summary.csv"
    pert_summary.to_csv(pert_summary_path, index=False)

    print()
    print("=" * 120)
    print("NUISANCE-PERTURBATION RETRIEVAL")
    print("=" * 120)
    print(pert_summary.to_string(index=False))

    # ---------------- optional frozen XGB ----------------
    xgb_status = "SKIPPED_BY_FLAG"
    xgb_accuracy = np.nan

    if not args.skip_stage1_xgb:
        xgb, xgb_status = evaluate_stage1_xgb(
            args.stage1_model,
            kb,
        )

        if xgb is not None:
            xgb_path = results_dir / "experiment01_stage1_xgb_predictions.csv"
            xgb.to_csv(xgb_path, index=False)

            xgb_summary = (
                xgb.groupby("true_skill", dropna=False)["stage1_xgb_correct"]
                .agg(["count", "mean"])
                .reset_index()
                .rename(
                    columns={
                        "count": "n",
                        "mean": "accuracy",
                    }
                )
            )

            overall = pd.DataFrame(
                [
                    {
                        "true_skill": "OVERALL",
                        "n": len(xgb),
                        "accuracy": float(xgb["stage1_xgb_correct"].mean()),
                    }
                ]
            )

            xgb_summary = pd.concat(
                [overall, xgb_summary],
                ignore_index=True,
            )

            xgb_summary_path = results_dir / "experiment01_stage1_xgb_summary.csv"
            xgb_summary.to_csv(xgb_summary_path, index=False)
            xgb_accuracy = float(xgb["stage1_xgb_correct"].mean())

            print()
            print("=" * 120)
            print("FROZEN STAGE 1 XGB ON VALIDATED KB CASES")
            print("=" * 120)
            print(xgb_summary.to_string(index=False))
        else:
            print()
            print("Stage 1 XGB comparison skipped safely:")
            print(f"  {xgb_status}")

    # ---------------- final ----------------
    loo_overall = loo_summary.loc[
        loo_summary["scope"].eq("OVERALL")
    ].iloc[0]

    pert_overall = pert_summary.loc[
        pert_summary["scope"].eq("OVERALL")
    ].iloc[0]

    final = pd.DataFrame(
        [
            {
                "stage1_validated_kb_rows": len(kb.validated_cases()),
                "stage1_validated_kb_skills": kb.validated_cases()["recovery_skill"].nunique(),
                "loo_exact_coverage": loo_overall.get("exact_coverage", np.nan),
                "loo_exact_accuracy_when_covered": loo_overall.get(
                    "exact_accuracy_when_covered",
                    np.nan,
                ),
                "loo_nn1_accuracy": loo_overall.get("nn1_accuracy", np.nan),
                "loo_weighted_topk_accuracy": loo_overall.get(
                    "weighted_topk_accuracy",
                    np.nan,
                ),
                "perturbation_n": len(pert),
                "perturbation_nn1_accuracy": pert_overall.get(
                    "nn1_accuracy",
                    np.nan,
                ),
                "perturbation_weighted_topk_accuracy": pert_overall.get(
                    "weighted_topk_accuracy",
                    np.nan,
                ),
                "stage1_xgb_accuracy_on_kb": xgb_accuracy,
                "stage1_xgb_status": xgb_status,
            }
        ]
    )

    final_path = results_dir / "experiment01_final_summary.csv"
    final.to_csv(final_path, index=False)

    print()
    print("=" * 120)
    print("EXPERIMENT 01 FINAL SUMMARY")
    print("=" * 120)
    print(final.to_string(index=False))

    print()
    print("Saved:")
    for p in [
        args.output_kb,
        audit_path,
        loo_path,
        loo_summary_path,
        pert_path,
        pert_summary_path,
        final_path,
    ]:
        print(f"  {p}")

    print()
    print("Interpretation:")
    print(
        "  Experiment 01 measures whether explicit validated memory can select "
        "the correct recovery action. It does NOT yet measure execution-level "
        "task recovery. Experiment 02 should execute retrieved actions in the "
        "same held-out failure generators used by Stage 1."
    )


if __name__ == "__main__":
    main()
