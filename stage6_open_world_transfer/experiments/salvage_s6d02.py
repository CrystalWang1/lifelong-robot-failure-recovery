from pathlib import Path
import pandas as pd

ROOT = Path(r"C:\robot_research\robot_recovery_stage6_open_world_transfer")
FLAT = ROOT / "data" / "experiment6D02_final_decision_points.csv"
OUTCOMES = ROOT / "_experiment6D02_final_clone" / "results" / "experiment15L_multiseed_paired_episodes.csv"
MERGED = ROOT / "data" / "experiment6D02_final_paired.csv"

REQ_FLAT = [
    "local.seed",
    "local.triple[0]",
    "local.triple[1]",
    "local.triple[2]",
    "local.best3.p",
    "local.s2.last_action_changed_state",
    "local.s2.state_change_magnitude",
    "local.s2.ik_failed",
    "local.s2.estimated_shift_m_filled",
]

def main():
    if not FLAT.exists():
        raise FileNotFoundError(FLAT)
    if not OUTCOMES.exists():
        raise FileNotFoundError(OUTCOMES)

    snap = pd.read_csv(FLAT)
    out = pd.read_csv(OUTCOMES)

    if len(snap) != 600:
        raise RuntimeError(f"Expected 600 snapshot rows, got {len(snap)}")
    if len(out) != 600:
        raise RuntimeError(f"Expected 600 outcome rows, got {len(out)}")

    missing = [c for c in REQ_FLAT if c not in snap.columns]
    if missing:
        raise RuntimeError(f"Missing snapshot columns: {missing}")

    s = pd.DataFrame({
        "seed": pd.to_numeric(snap["local.seed"], errors="raise").astype("int64"),
        "failure1": snap["local.triple[0]"].astype(str),
        "failure2": snap["local.triple[1]"].astype(str),
        "failure3": snap["local.triple[2]"].astype(str),
        "dp_local_best3_p": pd.to_numeric(snap["local.best3.p"], errors="raise"),
        "dp_local_s2_last_action_changed_state": pd.to_numeric(
            snap["local.s2.last_action_changed_state"], errors="raise"
        ),
        "dp_local_s2_state_change_magnitude": pd.to_numeric(
            snap["local.s2.state_change_magnitude"], errors="raise"
        ),
        "dp_local_s2_ik_failed": pd.to_numeric(
            snap["local.s2.ik_failed"], errors="raise"
        ),
        "dp_local_s2_estimated_shift_m_filled": pd.to_numeric(
            snap["local.s2.estimated_shift_m_filled"], errors="raise"
        ),
    })

    key = ["seed", "failure1", "failure2", "failure3"]

    if s.duplicated(key).any():
        d = s[s.duplicated(key, keep=False)][key]
        raise RuntimeError(
            "Snapshot natural key is not unique. First duplicates:\n"
            + d.head(20).to_string(index=False)
        )

    if out.duplicated(key).any():
        d = out[out.duplicated(key, keep=False)][key]
        raise RuntimeError(
            "Outcome natural key is not unique. First duplicates:\n"
            + d.head(20).to_string(index=False)
        )

    merged = out.merge(
        s,
        on=key,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    counts = merged["_merge"].value_counts(dropna=False).to_dict()
    print("Merge indicator counts:", counts)

    bad = merged[merged["_merge"] != "both"]
    if len(bad):
        print("\nUNMATCHED ROWS")
        print(bad[key + ["_merge"]].head(30).to_string(index=False))
        raise RuntimeError(
            f"Could not salvage exact 600/600 merge; unmatched rows={len(bad)}"
        )

    merged = merged.drop(columns=["_merge"])

    if len(merged) != 600:
        raise RuntimeError(f"Salvaged merge has {len(merged)} rows, expected 600")

    merged = merged.sort_values(
        ["seed_set", "trial", "seed"]
    ).reset_index(drop=True)

    required = [
        "seed_set","seed_base","seed","trial",
        "failure1","failure2","failure3",
        "15J_success","15K_v2_success",
        "dp_local_best3_p",
        "dp_local_s2_last_action_changed_state",
        "dp_local_s2_state_change_magnitude",
        "dp_local_s2_ik_failed",
        "dp_local_s2_estimated_shift_m_filled",
    ]
    if merged[required].isna().any().any():
        cols = merged[required].columns[merged[required].isna().any()].tolist()
        raise RuntimeError(f"Missing values in required merged columns: {cols}")

    MERGED.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(MERGED, index=False)

    print("=" * 120)
    print("STAGE 6D-02 FINAL-RUN SALVAGE")
    print("=" * 120)
    print("Snapshot rows:                  600")
    print("Outcome rows:                   600")
    print("Exact one-to-one matches:       600")
    print("Duplicate natural keys:         0")
    print("Required-field missing values:  0")
    print("Saved:", MERGED)
    print()
    print("STATUS: PASS_STAGE6D02_FINAL_RUN_SALVAGE")

if __name__ == "__main__":
    main()
