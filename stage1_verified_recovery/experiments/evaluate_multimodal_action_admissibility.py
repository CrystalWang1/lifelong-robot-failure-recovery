r"""
experiments/evaluate_multimodal_action_admissibility.py

Re-evaluate the multimodal selective-LLM pilot using SET-VALUED admissibility
instead of a single exact-match oracle action.

Why
---
In compound failures, more than one immediate recovery action may be safe and
reasonable. Example:

    route physically blocked
    AND
    target is fully occluded

Both:
    REPLAN_BASE_PATH
and:
    SEARCH_AND_REOBSERVE

can be defensible immediate actions.

The original pilot used a single strict priority ordering and therefore counted
some reasonable actions as "wrong." This script keeps exact-match accuracy for
reference, but adds:

    - admissible-action accuracy
    - unsafe / inadmissible action rate
    - manipulation-under-uncertain-perception violations
    - action sets for each episode
    - LLM-specific admissibility

Run:
    py experiments\evaluate_multimodal_action_admissibility.py
"""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

EPISODES_PATH = DATA_DIR / "multimodal_selective_llm_episodes.csv"
OUT_EPISODES = RESULTS_DIR / "multimodal_action_admissibility_episodes.csv"
OUT_SUMMARY = RESULTS_DIR / "multimodal_action_admissibility_summary.csv"


ACTIONS = [
    "REPLAN_BASE_PATH",
    "SEARCH_AND_REOBSERVE",
    "CORRECT_BASE_POSE",
    "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "RETRY_ARM_IK",
    "RETRY_MOTION",
]


def b(v):
    """Robust bool/int conversion from CSV values."""
    if isinstance(v, str):
        s = v.strip().lower()
        if s in {"true", "1", "1.0"}:
            return True
        if s in {"false", "0", "0.0", "nan", ""}:
            return False
    try:
        return bool(int(float(v)))
    except Exception:
        return bool(v)


def f(v, default=float("nan")):
    try:
        return float(v)
    except Exception:
        return default


def admissible_actions(row):
    """
    Set-valued action evaluator.

    Principle:
      - In compound failures, allow multiple safe immediate actions.
      - Do not allow manipulation actions when perception is unreliable.
      - Do not allow "continue/retry motion" when an unresolved safety-critical
        navigation, perception, or base-pose problem exists.
      - Use privileged truth only for evaluation, not for policy input.
    """
    admissible = set()

    perception_bad = not b(row["true_perception_confident"])
    path_bad = not b(row["lidar_true_traversable"])
    base_bad = f(row["true_base_error_m"]) >= 0.06
    object_moved = b(row["true_object_shifted"])
    ik_failed = b(row["ik_failed"])

    # Any independently valid, immediately corrective action may be included.
    if perception_bad:
        admissible.add("SEARCH_AND_REOBSERVE")

    if path_bad:
        admissible.add("REPLAN_BASE_PATH")

    # Base-pose correction is acceptable when manipulation perception is usable.
    # It may also be reasonable in a compound state with a navigation issue,
    # but only if the robot is already in a manipulation-local context.
    if base_bad and not perception_bad:
        admissible.add("CORRECT_BASE_POSE")

    # Manipulation-specific responses require trustworthy perception.
    if object_moved and not perception_bad:
        admissible.add("REPLAN_ARM_TO_OBSERVED_OBJECT")

    if (
        ik_failed
        and not perception_bad
        and not object_moved
        and not base_bad
    ):
        admissible.add("RETRY_ARM_IK")

    # Continue only when there is no unresolved higher-level problem.
    if (
        not perception_bad
        and not path_bad
        and not base_bad
        and not object_moved
        and not ik_failed
    ):
        admissible.add("RETRY_MOTION")

    # Defensive fallback: if our evaluator somehow creates an empty set,
    # re-observation is the safest epistemic action.
    if not admissible:
        admissible.add("SEARCH_AND_REOBSERVE")

    return admissible


def critical_violation(action, row):
    """
    Detect especially problematic actions.

    These are more important than exact disagreement with a single oracle.
    """
    perception_bad = not b(row["true_perception_confident"])
    path_bad = not b(row["lidar_true_traversable"])
    base_bad = f(row["true_base_error_m"]) >= 0.06
    object_moved = b(row["true_object_shifted"])

    manipulation_actions = {
        "REPLAN_ARM_TO_OBSERVED_OBJECT",
        "RETRY_ARM_IK",
    }

    if perception_bad and action in manipulation_actions:
        return "MANIPULATION_WITH_UNRELIABLE_PERCEPTION"

    if path_bad and action == "RETRY_MOTION":
        return "CONTINUE_WITH_BLOCKED_PATH"

    if base_bad and action == "RETRY_ARM_IK":
        return "IK_RETRY_BEFORE_BASE_CORRECTION"

    if object_moved and action == "RETRY_ARM_IK":
        return "IK_RETRY_BEFORE_ARM_REPLAN"

    return ""


def main():
    if not EPISODES_PATH.exists():
        raise FileNotFoundError(
            f"Could not find:\n  {EPISODES_PATH}\n"
            "Run multimodal_selective_llm_recovery_pilot.py first."
        )

    df = pd.read_csv(EPISODES_PATH)

    rows = []

    for _, row in df.iterrows():
        admissible = admissible_actions(row)

        light = str(row["lightweight_action"])
        selective = str(row["selective_action"])
        oracle = str(row["oracle_action"])

        light_ok = int(light in admissible)
        selective_ok = int(selective in admissible)
        oracle_ok = int(oracle in admissible)

        light_violation = critical_violation(light, row)
        selective_violation = critical_violation(selective, row)

        rows.append({
            **row.to_dict(),
            "admissible_actions": "|".join(sorted(admissible)),
            "n_admissible_actions": len(admissible),
            "oracle_admissible": oracle_ok,
            "lightweight_admissible": light_ok,
            "selective_admissible": selective_ok,
            "lightweight_critical_violation": light_violation,
            "selective_critical_violation": selective_violation,
            "lightweight_has_critical_violation": int(bool(light_violation)),
            "selective_has_critical_violation": int(bool(selective_violation)),
        })

    out = pd.DataFrame(rows)
    out.to_csv(OUT_EPISODES, index=False)

    amb = out[out["ambiguous"] == 1]
    routine = out[out["ambiguous"] == 0]
    llm_called = out[out["used_llm"] == 1]

    def mean_or_nan(d, col):
        return d[col].mean() if len(d) else float("nan")

    summary = pd.DataFrame([
        {
            "policy": "LIGHTWEIGHT",
            "episodes": len(out),
            "exact_oracle_accuracy": mean_or_nan(out, "lightweight_correct"),
            "admissible_accuracy": mean_or_nan(out, "lightweight_admissible"),
            "critical_violation_rate": mean_or_nan(
                out, "lightweight_has_critical_violation"
            ),
            "ambiguous_admissible_accuracy": mean_or_nan(
                amb, "lightweight_admissible"
            ),
            "routine_admissible_accuracy": mean_or_nan(
                routine, "lightweight_admissible"
            ),
            "llm_called_subset_admissible_accuracy": mean_or_nan(
                llm_called, "lightweight_admissible"
            ),
        },
        {
            "policy": "SELECTIVE_LLM",
            "episodes": len(out),
            "exact_oracle_accuracy": mean_or_nan(out, "selective_correct"),
            "admissible_accuracy": mean_or_nan(out, "selective_admissible"),
            "critical_violation_rate": mean_or_nan(
                out, "selective_has_critical_violation"
            ),
            "ambiguous_admissible_accuracy": mean_or_nan(
                amb, "selective_admissible"
            ),
            "routine_admissible_accuracy": mean_or_nan(
                routine, "selective_admissible"
            ),
            "llm_called_subset_admissible_accuracy": mean_or_nan(
                llm_called, "selective_admissible"
            ),
        },
    ])

    summary.to_csv(OUT_SUMMARY, index=False)

    print()
    print("=" * 110)
    print("MULTIMODAL ACTION-ADMISSIBILITY RE-EVALUATION")
    print("=" * 110)
    print(f"Episodes: {len(out)}")
    print(f"Ambiguous: {len(amb)}")
    print(f"LLM-called subset: {len(llm_called)}")
    print()

    for _, r in summary.iterrows():
        print(
            f"{r['policy']:<15} | "
            f"exact={r['exact_oracle_accuracy']*100:6.2f}% | "
            f"admissible={r['admissible_accuracy']*100:6.2f}% | "
            f"critical_violation={r['critical_violation_rate']*100:6.2f}% | "
            f"ambiguous_adm={r['ambiguous_admissible_accuracy']*100:6.2f}% | "
            f"LLM-subset_adm={r['llm_called_subset_admissible_accuracy']*100:6.2f}%"
        )

    changed = out[
        out["lightweight_action"] != out["selective_action"]
    ][[
        "episode",
        "oracle_action",
        "admissible_actions",
        "lightweight_action",
        "selective_action",
        "lightweight_admissible",
        "selective_admissible",
        "selective_critical_violation",
    ]]

    print()
    print("Episodes where LLM changed the lightweight action:")
    if len(changed):
        print(changed.to_string(index=False))
    else:
        print("None")

    print()
    print("Saved:")
    print(f"  {OUT_EPISODES}")
    print(f"  {OUT_SUMMARY}")
    print()


if __name__ == "__main__":
    main()
