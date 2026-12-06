from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

STAGE6 = Path(r"C:\robot_research\robot_recovery_stage6_open_world_transfer")

FREEZE6A = STAGE6 / "config" / "STAGE6A_COMPLETE_FREEZE.json"
DEV_EP = STAGE6 / "results" / "experiment6A03_transfer_replay_episodes.csv"

OUT_COMPS = STAGE6 / "results" / "experiment6B01_composition_support_audit.csv"
OUT_SELECTED = STAGE6 / "config" / "experiment6B01_selected_composition_stress.json"
OUT_SUMMARY = STAGE6 / "results" / "experiment6B01_composition_support_summary.json"

# Stage 6 development-only seed family remains separate from reserved final seeds.
DEV_SEEDS = [8030027, 8130027, 8230027]

# Qualification criteria for a useful 6B stress composition:
# - enough observations to be interpretable
# - oracle still high enough to indicate recoverability
# - meaningful Stage4-to-oracle headroom
MIN_N = 10
MIN_ORACLE = 0.90
MIN_HEADROOM_PP = 8.0


def main():
    if not FREEZE6A.exists():
        raise FileNotFoundError(FREEZE6A)
    if not DEV_EP.exists():
        raise FileNotFoundError(DEV_EP)

    freeze = json.loads(FREEZE6A.read_text(encoding="utf-8"))
    if freeze.get("status") != "STAGE6A_COMPLETE_QUALIFIED_NEGATIVE_TRANSFER":
        raise RuntimeError("Stage6A is not frozen in the expected state.")

    df = pd.read_csv(DEV_EP)

    # Use cold-start policy rows because 6A established cold start as the
    # preferred initialization and no transfer rule was selected.
    df = df[df["policy"] == "COLD_START"].copy()

    if set(df["seed_base"].astype(int).unique()) != set(DEV_SEEDS):
        raise RuntimeError("Unexpected development seed set.")

    df["composition"] = (
        df["failure1"].astype(str)
        + " -> "
        + df["failure2"].astype(str)
        + " -> "
        + df["failure3"].astype(str)
    )

    rows = []

    for comp, g in df.groupby("composition"):
        n = len(g)
        stage4 = float(g["stage4_success"].mean())
        cold = float(g["success"].mean())
        oracle = float(g["oracle_success"].mean())
        headroom_pp = 100.0 * (oracle - stage4)

        rows.append({
            "composition": comp,
            "n": n,
            "stage4_success": stage4,
            "cold_start_stage5_success": cold,
            "oracle_success": oracle,
            "stage4_to_oracle_headroom_pp": headroom_pp,
            "cold_to_oracle_gap_pp": 100.0 * (oracle - cold),
            "cold_gain_vs_stage4_pp": 100.0 * (cold - stage4),
            "qualifies": bool(
                n >= MIN_N
                and oracle >= MIN_ORACLE
                and headroom_pp >= MIN_HEADROOM_PP
            ),
        })

    audit = pd.DataFrame(rows).sort_values(
        ["qualifies", "stage4_to_oracle_headroom_pp", "n"],
        ascending=[False, False, True],
    )

    qualifying = audit[audit["qualifies"]].copy()

    selected = None
    if not qualifying.empty:
        # Predeclared selection:
        # largest Stage4-to-oracle headroom,
        # then largest cold-start-to-oracle gap,
        # then smallest n (rarer composition preferred),
        # then alphabetical composition.
        qualifying = qualifying.sort_values(
            [
                "stage4_to_oracle_headroom_pp",
                "cold_to_oracle_gap_pp",
                "n",
                "composition",
            ],
            ascending=[False, False, True, True],
        )
        best = qualifying.iloc[0]

        selected = {
            "composition": str(best["composition"]),
            "n": int(best["n"]),
            "stage4_success": float(best["stage4_success"]),
            "cold_start_stage5_success": float(best["cold_start_stage5_success"]),
            "oracle_success": float(best["oracle_success"]),
            "stage4_to_oracle_headroom_pp": float(
                best["stage4_to_oracle_headroom_pp"]
            ),
            "cold_to_oracle_gap_pp": float(best["cold_to_oracle_gap_pp"]),
            "selection_rule": (
                "Among qualifying compositions: maximize Stage4-to-oracle "
                "headroom, then cold-start-to-oracle gap, then prefer smaller "
                "support, then alphabetical composition."
            ),
        }

    summary = {
        "experiment": "Stage6 6B-01 novel composition support audit",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "development_only": True,
        "final_stage6_seeds_used": False,
        "stage6A_frozen": True,
        "preferred_initialization": "COLD_START_NO_PRIOR_DEPLOYMENT_MEMORY",
        "qualification": {
            "minimum_n": MIN_N,
            "minimum_oracle_success": MIN_ORACLE,
            "minimum_stage4_to_oracle_headroom_pp": MIN_HEADROOM_PP,
        },
        "n_unique_compositions_observed": int(audit.shape[0]),
        "selected_composition_stress": selected,
        "status": (
            "SELECTED_STAGE6B_COMPOSITION_STRESS"
            if selected is not None
            else "NO_STAGE6B_COMPOSITION_STRESS_QUALIFIED"
        ),
    }

    OUT_COMPS.parent.mkdir(parents=True, exist_ok=True)
    OUT_SELECTED.parent.mkdir(parents=True, exist_ok=True)

    audit.to_csv(OUT_COMPS, index=False)
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    OUT_SELECTED.write_text(
        json.dumps(
            {
                "experiment": "Stage6 6B-01 selected composition stress",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "status": summary["status"],
                "selected": selected,
                "final_stage6_seeds_used": False,
                "no_stage5_or_stage6A_retuning": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("=" * 126)
    print("STAGE 6B-01: NOVEL COMPOSITION SUPPORT AUDIT")
    print("=" * 126)
    print("Stage6A frozen:               YES")
    print("Development only:             YES")
    print("Final Stage6 seeds touched:   NO")
    print("Initialization:               COLD_START_NO_PRIOR_DEPLOYMENT_MEMORY")
    print()
    print("COMPOSITION RESULTS")
    print("-" * 126)
    print(audit.to_string(index=False))
    print()

    if selected is None:
        print("STATUS: NO_STAGE6B_COMPOSITION_STRESS_QUALIFIED")
        print(
            "Next: define a stronger development-only composition generator "
            "without touching final Stage6 seeds."
        )
    else:
        print("SELECTED 6B COMPOSITION STRESS")
        print(f"  composition:   {selected['composition']}")
        print(f"  n:             {selected['n']}")
        print(f"  Stage4:        {selected['stage4_success']:.3%}")
        print(f"  Cold Stage5:   {selected['cold_start_stage5_success']:.3%}")
        print(f"  Oracle:        {selected['oracle_success']:.3%}")
        print(
            f"  headroom:      {selected['stage4_to_oracle_headroom_pp']:.2f} pp"
        )
        print(
            f"  cold gap:      {selected['cold_to_oracle_gap_pp']:.2f} pp"
        )
        print()
        print(
            "Next: Stage 6B-02 will create a development-only stress stream "
            "centered on this composition and test whether cold-start continual "
            "adaptation generalizes to it."
        )

    print()
    print("Saved:", OUT_COMPS)
    print("Saved:", OUT_SELECTED)
    print("Saved:", OUT_SUMMARY)


if __name__ == "__main__":
    main()
