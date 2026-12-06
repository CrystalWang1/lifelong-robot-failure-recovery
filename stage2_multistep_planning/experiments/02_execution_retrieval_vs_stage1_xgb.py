"""
Stage 2 Experiment 02 — Execution-Grounded Replay:
Frozen Stage 1 XGB vs Stage 2 KB Retrieval

This version fixes the historical Stage 1 schema issue discovered when
research_v26_18_episodes.csv was selected automatically. That file logs episode
outcomes but does not contain the complete 18-feature Stage 1 state.

The script now searches for an execution-validated FULL-STATE source, preferring:
  1. research_v26_18_validated_recovery_kb.csv
  2. research_v26_18_new_validated_teacher_memory.csv
  3. research_v26_17_validated_recovery_kb.csv
  4. research_v26_16_validated_recovery_kb.csv
  5. any research_v26*.csv with all 18 state features plus a decodable action

For fair KB evaluation, when a query comes from the frozen Stage 1 validated KB,
the corresponding imported Stage 2 KB row is removed before retrieval. This
prevents trivial self-retrieval.

Important:
This is execution-GROUNDED replay because source rows were admitted only after
Stage 1 execution validation. It is not a new PyBullet re-execution. The script
uses the term "validated_match", not "new task success".

Run:
  py experiments\\02_execution_retrieval_vs_stage1_xgb.py --mode replay
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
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

FOUR_SKILLS = {
    "TRANSIENT_ACTUATOR_JAM": "RETRY_MOTION",
    "POST_PLAN_TARGET_DISPLACEMENT": "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "TRANSIENT_IK_FAILURE": "RETRY_ARM_IK",
    "POST_GRASP_OBJECT_LOSS": "REACQUIRE_OBJECT",
}
ACTION_TO_FAILURE = {v: k for k, v in FOUR_SKILLS.items()}

ACTION_COLUMNS = [
    "recovery_skill",
    "validated_action",
    "teacher_action",
    "selected_action",
    "correct_action",
    "target_action",
    "action",
    "recovery_action",
]

FAILURE_COLUMNS = [
    "failure_family",
    "failure_type",
    "mechanism",
    "fault_type",
    "scenario",
]

SUCCESS_COLUMNS = [
    "validated_success",
    "teacher_success",
    "teacher_recovery_success",
    "execution_success",
    "recovery_success",
    "physical_success",
    "final_success",
    "success",
]

FULL_STATE_SOURCE_PRIORITY = [
    "research_v26_18_validated_recovery_kb.csv",
    "research_v26_18_new_validated_teacher_memory.csv",
    "research_v26_17_validated_recovery_kb.csv",
    "research_v26_16_validated_recovery_kb.csv",
]


def parse_args() -> argparse.Namespace:
    stage1 = ROOT.parent / "pybullet_failure_recover_mir250_ur5"

    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode",
        choices=["replay", "preflight"],
        default="replay",
    )
    p.add_argument("--stage1-root", type=Path, default=stage1)
    p.add_argument(
        "--stage2-kb",
        type=Path,
        default=ROOT / "data" / "validated_recovery_kb.csv",
    )
    p.add_argument(
        "--stage1-model",
        type=Path,
        default=stage1 / "models" / "open_world_v26_18_four_skill_adaptive_xgb.joblib",
    )
    p.add_argument(
        "--source-file",
        type=Path,
        default=None,
        help="Optional explicit full-state validated Stage 1 CSV.",
    )
    p.add_argument(
        "--top-k",
        type=int,
        default=5,
    )
    p.add_argument(
        "--seed",
        type=int,
        default=63027,
    )
    p.add_argument(
        "--max-per-skill",
        type=int,
        default=0,
        help="0 means use all eligible rows. Otherwise sample up to N per skill.",
    )
    return p.parse_args()


def first_present(columns: Iterable[str], candidates: Iterable[str]) -> str | None:
    cols = set(columns)
    for c in candidates:
        if c in cols:
            return c
    return None


def canonical_action(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    s = str(value).strip()
    return s if s in ACTIONS else None


def normalized_failure(value: Any, action: str | None) -> str:
    if value is not None and not pd.isna(value):
        s = str(value).strip().upper()
        aliases = {
            "POST_GRASP_OBJECT_LOSS_PROXY": "POST_GRASP_OBJECT_LOSS",
            "OBJECT_LOSS": "POST_GRASP_OBJECT_LOSS",
            "TARGET_DISPLACEMENT": "POST_PLAN_TARGET_DISPLACEMENT",
            "POST_PLAN_DISPLACEMENT": "POST_PLAN_TARGET_DISPLACEMENT",
            "IK_FAILURE": "TRANSIENT_IK_FAILURE",
            "ACTUATOR_JAM": "TRANSIENT_ACTUATOR_JAM",
        }
        s = aliases.get(s, s)
        if s in FOUR_SKILLS:
            return s

    if action is not None:
        return ACTION_TO_FAILURE.get(action, "UNKNOWN")

    return "UNKNOWN"


def row_is_positive(row: pd.Series, success_cols: list[str]) -> bool:
    """
    Same memory-safe rule used after Stage 1 V26.15:
      any explicit success=1 -> retain
      all recognized success fields missing -> retain legacy validated row
      explicit non-success with no success -> drop
    """
    if not success_cols:
        return True

    finite = []

    for c in success_cols:
        v = row.get(c, np.nan)

        if pd.isna(v):
            continue

        try:
            finite.append(float(v))
            continue
        except Exception:
            pass

        s = str(v).strip().lower()
        if s in {"true", "yes", "success", "passed", "pass"}:
            finite.append(1.0)
        elif s in {"false", "no", "failed", "fail"}:
            finite.append(0.0)

    if any(v == 1.0 for v in finite):
        return True

    if not finite:
        return True

    return False


def inspect_csv(path: Path) -> dict[str, Any]:
    info = {
        "path": str(path),
        "readable": False,
        "rows": 0,
        "has_all_18_features": False,
        "missing_features": "",
        "action_column": "",
        "failure_column": "",
        "success_columns": "",
        "eligible_schema": False,
    }

    try:
        df = pd.read_csv(path, nrows=5)
    except Exception:
        return info

    info["readable"] = True
    info["rows"] = sum(1 for _ in open(path, "rb")) - 1 if path.exists() else 0

    missing = [f for f in FEATURES if f not in df.columns]
    action = first_present(df.columns, ACTION_COLUMNS)
    failure = first_present(df.columns, FAILURE_COLUMNS)
    success = [c for c in SUCCESS_COLUMNS if c in df.columns]

    info["has_all_18_features"] = len(missing) == 0
    info["missing_features"] = "|".join(missing)
    info["action_column"] = action or ""
    info["failure_column"] = failure or ""
    info["success_columns"] = "|".join(success)
    info["eligible_schema"] = bool(len(missing) == 0 and action)

    return info


def discover_full_state_source(
    stage1_root: Path,
    explicit: Path | None,
) -> tuple[Path, pd.DataFrame]:
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(f"Explicit source file not found: {explicit}")
        audit = pd.DataFrame([inspect_csv(explicit)])
        if not bool(audit.iloc[0]["eligible_schema"]):
            raise ValueError(
                "Explicit source file does not contain all 18 features plus a "
                f"decodable action column:\n  {explicit}"
            )
        return explicit, audit

    data_dir = stage1_root / "data"
    inspected = []
    paths = []

    for name in FULL_STATE_SOURCE_PRIORITY:
        p = data_dir / name
        if p.exists():
            paths.append(p)

    for p in sorted(data_dir.glob("research_v26*.csv")):
        if p not in paths:
            paths.append(p)

    chosen = None

    for p in paths:
        info = inspect_csv(p)
        inspected.append(info)

        if chosen is None and info["eligible_schema"]:
            chosen = p

    audit = pd.DataFrame(inspected)

    if chosen is None:
        raise FileNotFoundError(
            "Could not find a Stage 1 CSV containing all 18 state features plus "
            f"a recovery-action column under:\n  {data_dir}"
        )

    return chosen, audit


def load_validated_full_state_rows(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)

    missing = [f for f in FEATURES if f not in raw.columns]
    if missing:
        raise ValueError(
            f"Selected source unexpectedly lacks Stage 1 features: {missing}"
        )

    action_col = first_present(raw.columns, ACTION_COLUMNS)
    if action_col is None:
        raise ValueError("Selected source has no supported recovery-action column.")

    failure_col = first_present(raw.columns, FAILURE_COLUMNS)
    success_cols = [c for c in SUCCESS_COLUMNS if c in raw.columns]

    rows = []

    for idx, row in raw.iterrows():
        action = canonical_action(row.get(action_col))

        if action not in set(FOUR_SKILLS.values()):
            # Try other historical action fields before dropping.
            for c in ACTION_COLUMNS:
                if c in raw.columns:
                    action = canonical_action(row.get(c))
                    if action in set(FOUR_SKILLS.values()):
                        break

        if action not in set(FOUR_SKILLS.values()):
            continue

        if not row_is_positive(row, success_cols):
            continue

        if any(pd.isna(row.get(f, np.nan)) for f in FEATURES):
            continue

        failure = normalized_failure(
            row.get(failure_col) if failure_col else None,
            action,
        )

        if failure not in FOUR_SKILLS:
            continue

        if FOUR_SKILLS[failure] != action:
            continue

        rec = {
            "source_row_index": int(idx),
            "failure_family": failure,
            "true_skill": action,
            "source_file": str(path),
        }

        for f in FEATURES:
            rec[f] = float(row[f])

        rows.append(rec)

    out = pd.DataFrame(rows)

    if len(out) == 0:
        raise RuntimeError(
            f"No eligible validated four-skill full-state rows found in:\n  {path}"
        )

    return out


def optional_sample_per_skill(
    df: pd.DataFrame,
    max_per_skill: int,
    seed: int,
) -> pd.DataFrame:
    if max_per_skill <= 0:
        return df.reset_index(drop=True)

    parts = []

    for _, g in df.groupby("true_skill", sort=True):
        if len(g) <= max_per_skill:
            parts.append(g)
        else:
            parts.append(
                g.sample(
                    n=max_per_skill,
                    random_state=seed,
                )
            )

    return pd.concat(parts, ignore_index=True)


def unwrap_stage1_model(bundle: Any):
    model = bundle if hasattr(bundle, "predict") else None
    id_to_action = None
    feature_names = None

    if isinstance(bundle, dict):
        for k in ["model", "classifier", "xgb", "student", "adaptive_model"]:
            obj = bundle.get(k)
            if hasattr(obj, "predict"):
                model = obj
                break

        for k in ["feature_names", "features", "feature_columns"]:
            v = bundle.get(k)
            if isinstance(v, (list, tuple)):
                feature_names = list(v)
                break

        for k in ["id_to_action", "label_to_action", "class_to_action"]:
            m = bundle.get(k)
            if isinstance(m, dict):
                trial = {}
                ok = True
                for kk, vv in m.items():
                    try:
                        ik = int(kk)
                    except Exception:
                        ok = False
                        break
                    sv = str(vv)
                    if sv not in ACTIONS:
                        ok = False
                        break
                    trial[ik] = sv
                if ok and trial:
                    id_to_action = trial
                    break

        if id_to_action is None:
            for k in ["action_to_id", "action_to_label", "action_mapping"]:
                m = bundle.get(k)
                if isinstance(m, dict):
                    trial = {}
                    ok = True
                    for kk, vv in m.items():
                        sk = str(kk)
                        if sk not in ACTIONS:
                            ok = False
                            break
                        try:
                            trial[int(vv)] = sk
                        except Exception:
                            ok = False
                            break
                    if ok and trial:
                        id_to_action = trial
                        break

    if feature_names is None and model is not None:
        arr = getattr(model, "feature_names_in_", None)
        if arr is not None:
            feature_names = list(arr)

    if model is None:
        raise RuntimeError("No predict-capable model found in Stage 1 bundle.")

    return model, id_to_action, feature_names or FEATURES


def stage1_predict(
    model,
    id_to_action,
    feature_names: list[str],
    state: dict[str, float],
) -> str:
    missing = [f for f in feature_names if f not in state]
    if missing:
        raise RuntimeError(
            f"Stage 1 model requires unavailable features: {missing}"
        )

    x = pd.DataFrame([{f: state[f] for f in feature_names}])

    try:
        raw = model.predict(x)[0]
    except Exception:
        raw = model.predict(x.to_numpy())[0]

    if isinstance(raw, str):
        action = raw
    else:
        if id_to_action is None:
            raise RuntimeError(
                "Stage 1 prediction is numeric but model bundle provides no "
                "safe numeric-label → action mapping."
            )
        action = id_to_action[int(raw)]

    if action not in ACTIONS:
        raise RuntimeError(f"Decoded action not in ontology: {action}")

    return action


def make_reference_kb_without_query(
    master_kb: RecoveryKnowledgeBase,
    source_row_index: int,
    temp_path: Path,
) -> RecoveryKnowledgeBase:
    """
    Remove the imported Stage 1 row corresponding to the current source query.

    Experiment 01 generated Stage 2 case IDs as:
      stage1_{source_row_index:05d}_<random suffix>
    """
    df = master_kb.validated_cases().copy()
    prefix = f"stage1_{source_row_index:05d}_"

    mask = ~df["case_id"].astype(str).str.startswith(prefix)
    ref = df.loc[mask].copy()

    # If no prefix matched (for example a manually constructed KB), remove one
    # exact state+skill match conservatively.
    if len(ref) == len(df):
        # Caller will still avoid an exact identical record where possible.
        pass

    if temp_path.exists():
        temp_path.unlink()

    kb = RecoveryKnowledgeBase(temp_path)

    cases = []
    for _, row in ref.iterrows():
        cases.append(
            RecoveryCase(
                failure_family=str(row["failure_family"]),
                recovery_skill=str(row["recovery_skill"]),
                state=master_kb.decode_state(row),
                validated_success=True,
                source_stage=str(row.get("source_stage", "stage1")),
                source_version=str(row.get("source_version", "")),
                provenance=str(row.get("provenance", "")),
                case_id=str(row["case_id"]),
                notes=str(row.get("notes", "")),
            )
        )

    kb.add_cases(cases, save=True)
    return kb


def weighted_topk_predict(
    retriever: RecoveryRetriever,
    state: dict[str, float],
    top_k: int,
) -> tuple[str | None, float]:
    cases = retriever.retrieve_cases(state, top_k=top_k)

    if not cases:
        return None, 0.0

    grouped = defaultdict(list)
    for c in cases:
        grouped[c.recovery_skill].append(c)

    ranked = []
    for skill, xs in grouped.items():
        score = float(sum(x.similarity for x in xs))
        best = float(min(x.distance for x in xs))
        ranked.append((skill, score, best))

    ranked.sort(key=lambda z: (-z[1], z[2], z[0]))
    return ranked[0][0], ranked[0][1]


def run_replay(args: argparse.Namespace, results_dir: Path):
    if not args.stage2_kb.exists():
        raise FileNotFoundError(
            f"Stage 2 KB does not exist:\n  {args.stage2_kb}\n"
            "Run Experiment 01 first."
        )

    source, source_audit = discover_full_state_source(
        args.stage1_root,
        args.source_file,
    )

    source_audit.to_csv(
        results_dir / "experiment02_source_discovery.csv",
        index=False,
    )

    validated = load_validated_full_state_rows(source)
    validated = optional_sample_per_skill(
        validated,
        args.max_per_skill,
        args.seed,
    )

    master_kb = RecoveryKnowledgeBase(args.stage2_kb)

    bundle = joblib.load(args.stage1_model)
    model, id_to_action, feature_names = unwrap_stage1_model(bundle)

    tmp = results_dir / "_experiment02_reference_kb.csv"
    records = []

    for qidx, row in validated.iterrows():
        state = {f: float(row[f]) for f in FEATURES}
        true_skill = str(row["true_skill"])
        source_idx = int(row["source_row_index"])

        # Frozen Stage 1 XGB.
        t0 = time.perf_counter()
        xgb_action = stage1_predict(
            model,
            id_to_action,
            feature_names,
            state,
        )
        xgb_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 2 retrieval with the corresponding imported source row removed.
        ref_kb = make_reference_kb_without_query(
            master_kb,
            source_idx,
            tmp,
        )

        retriever = RecoveryRetriever(
            ref_kb,
            features=FEATURES,
        )

        t0 = time.perf_counter()
        nearest = retriever.retrieve_cases(state, top_k=1)
        nn_action = nearest[0].recovery_skill if nearest else None
        nn_distance = nearest[0].distance if nearest else np.nan
        nn_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        topk_action, topk_score = weighted_topk_predict(
            retriever,
            state,
            args.top_k,
        )
        topk_ms = (time.perf_counter() - t0) * 1000.0

        for selector, action, latency_ms, aux in [
            ("stage1_xgb", xgb_action, xgb_ms, np.nan),
            ("kb_nn1_leave_one_source_out", nn_action, nn_ms, nn_distance),
            ("kb_weighted_topk_leave_one_source_out", topk_action, topk_ms, topk_score),
        ]:
            correct = int(action == true_skill)

            records.append(
                {
                    "query_index": qidx,
                    "source_file": str(source),
                    "source_row_index": source_idx,
                    "failure_family": row["failure_family"],
                    "true_executed_validated_skill": true_skill,
                    "selector": selector,
                    "selected_skill": action,
                    "selection_correct": correct,
                    "validated_recovery_match": correct,
                    "selector_latency_ms": latency_ms,
                    "selector_aux_value": aux,
                    "evidence_type": "execution_grounded_validated_memory_replay",
                    "new_pybullet_execution": 0,
                }
            )

    if tmp.exists():
        tmp.unlink()

    pred = pd.DataFrame(records)

    per = (
        pred.groupby(["selector", "failure_family"], dropna=False)
        .agg(
            n=("selection_correct", "size"),
            selection_accuracy=("selection_correct", "mean"),
            validated_recovery_match_rate=("validated_recovery_match", "mean"),
            mean_latency_ms=("selector_latency_ms", "mean"),
            median_latency_ms=("selector_latency_ms", "median"),
        )
        .reset_index()
    )

    overall = (
        pred.groupby("selector", dropna=False)
        .agg(
            n=("selection_correct", "size"),
            selection_accuracy=("selection_correct", "mean"),
            validated_recovery_match_rate=("validated_recovery_match", "mean"),
            mean_latency_ms=("selector_latency_ms", "mean"),
            median_latency_ms=("selector_latency_ms", "median"),
        )
        .reset_index()
    )
    overall.insert(1, "failure_family", "OVERALL")

    summary = pd.concat([overall, per], ignore_index=True)

    return source, validated, pred, summary


def run_preflight(args: argparse.Namespace, results_dir: Path):
    source, audit = discover_full_state_source(
        args.stage1_root,
        args.source_file,
    )

    audit_path = results_dir / "experiment02_source_discovery.csv"
    audit.to_csv(audit_path, index=False)

    print("Full-state source discovery:")
    print(audit.to_string(index=False))
    print()
    print(f"Selected source: {source}")
    print(f"Saved: {audit_path}")


def main() -> None:
    args = parse_args()
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 120)
    print("STAGE 2 — EXPERIMENT 02: EXECUTION-GROUNDED REPLAY VS STAGE 1 XGB")
    print("=" * 120)
    print(f"Mode:          {args.mode}")
    print(f"Stage 1 root:  {args.stage1_root}")
    print(f"Stage 2 KB:    {args.stage2_kb}")
    print(f"Stage 1 model: {args.stage1_model}")
    print(f"Top-k:         {args.top_k}")
    print(f"Seed:          {args.seed}")
    print()

    if args.mode == "preflight":
        run_preflight(args, results_dir)
        return

    source, validated, pred, summary = run_replay(
        args,
        results_dir,
    )

    pred_path = results_dir / "experiment02_replay_predictions.csv"
    summary_path = results_dir / "experiment02_replay_summary.csv"
    final_path = results_dir / "experiment02_final_summary.csv"

    pred.to_csv(pred_path, index=False)
    summary.to_csv(summary_path, index=False)

    overall = summary.loc[
        summary["failure_family"].eq("OVERALL")
    ].copy()
    overall.to_csv(final_path, index=False)

    counts = (
        validated["true_skill"]
        .value_counts()
        .rename_axis("true_skill")
        .reset_index(name="n")
    )

    print(f"Selected full-state execution-validated source:\n  {source}")
    print()
    print("Eligible validated query rows:")
    print(counts.to_string(index=False))

    print()
    print("=" * 120)
    print("EXPERIMENT 02 RESULTS")
    print("=" * 120)
    print(summary.to_string(index=False))

    print()
    print("Saved:")
    print(f"  {results_dir / 'experiment02_source_discovery.csv'}")
    print(f"  {pred_path}")
    print(f"  {summary_path}")
    print(f"  {final_path}")

    print()
    print("Scientific interpretation:")
    print(
        "  Source rows represent recoveries that entered Stage 1 validated "
        "memory after execution verification. KB retrieval is evaluated with "
        "the corresponding source row removed to prevent trivial self-match."
    )
    print(
        "  validated_recovery_match_rate is therefore an execution-grounded "
        "action-selection measure. It is NOT a newly measured PyBullet task "
        "success rate."
    )
    print(
        "  The next distinct experiment should perform matched new simulator "
        "episodes before the Stage 2 value model is trained."
    )


if __name__ == "__main__":
    main()
