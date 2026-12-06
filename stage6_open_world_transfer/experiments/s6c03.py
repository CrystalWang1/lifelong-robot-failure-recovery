from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")
STAGE6 = Path(r"C:\robot_research\robot_recovery_stage6_open_world_transfer")

PAIR_CFG = STAGE6 / "config" / "experiment6C01_selected_source_target_pair.json"
PAIRED = STAGE6 / "data" / "experiment6B02_fresh_dev_paired.csv"
STAGE4_MODEL = STAGE4 / "models" / "experiment09_frozen_observable_knn5.joblib"

OUT_DETAIL = STAGE6 / "results" / "experiment6C03_transfer_visibility_target_detail.csv"
OUT_SUM = STAGE6 / "results" / "experiment6C03_transfer_visibility_summary.json"

BEST3_OFFSET = -0.20
LOCAL_RADIUS = 0.50

FEATURES = [
    "best3_p",
    "last_action_changed_state",
    "state_change_magnitude",
    "ik_failed",
    "estimated_shift_m_filled",
]

DP_FEATURES = {
    "best3_p": "dp_local_best3_p",
    "last_action_changed_state": "dp_local_s2_last_action_changed_state",
    "state_change_magnitude": "dp_local_s2_state_change_magnitude",
    "ik_failed": "dp_local_s2_ik_failed",
    "estimated_shift_m_filled": "dp_local_s2_estimated_shift_m_filled",
}


def comp_string(df):
    return (
        df["failure1"].astype(str)
        + " -> "
        + df["failure2"].astype(str)
        + " -> "
        + df["failure3"].astype(str)
    )


def main():
    for p in [PAIR_CFG, PAIRED, STAGE4_MODEL]:
        if not p.exists():
            raise FileNotFoundError(p)

    cfg = json.loads(PAIR_CFG.read_text(encoding="utf-8"))
    if cfg.get("status") != "SELECTED_STAGE6C_SOURCE_TARGET_PAIR":
        raise RuntimeError("6C01 source-target pair not selected.")

    pair = cfg["selected_pair"]
    source_name = str(pair["source_composition"])
    target_name = str(pair["target_composition"])

    df = pd.read_csv(PAIRED)
    df["composition"] = comp_string(df)

    Xraw = np.column_stack([
        pd.to_numeric(df[DP_FEATURES[f]], errors="raise").astype(float).to_numpy()
        for f in FEATURES
    ])
    Xraw[:, 0] = np.clip(Xraw[:, 0] + BEST3_OFFSET, 0.0, 1.0)

    for j, f in enumerate(FEATURES):
        df[f] = Xraw[:, j]

    source = df[df["composition"] == source_name].copy().reset_index(drop=True)
    target = df[df["composition"] == target_name].copy().reset_index(drop=True)

    if source.empty or target.empty:
        raise RuntimeError(
            f"Missing source/target rows: source={len(source)}, target={len(target)}"
        )

    model = joblib.load(STAGE4_MODEL)
    scaler = model["scaler"]

    Xs = source[FEATURES].to_numpy(dtype=float)
    Xt = target[FEATURES].to_numpy(dtype=float)

    Zs = scaler.transform(Xs)
    Zt = scaler.transform(Xt)

    detail = []
    source_neighbor_counts = []
    source_min_distances = []
    source_mean3_distances = []
    source_mean5_distances = []

    for i, q in enumerate(Zt):
        d = np.sqrt(((Zs - q) ** 2).sum(axis=1))
        ds = np.sort(d)

        n_local = int((d <= LOCAL_RADIUS).sum())
        min_d = float(ds[0])
        mean3 = float(ds[: min(3, len(ds))].mean())
        mean5 = float(ds[: min(5, len(ds))].mean())

        source_neighbor_counts.append(n_local)
        source_min_distances.append(min_d)
        source_mean3_distances.append(mean3)
        source_mean5_distances.append(mean5)

        r = target.iloc[i]
        detail.append({
            "target_row": i + 1,
            "seed_set": int(r["seed_set"]),
            "seed_base": int(r["seed_base"]),
            "trial": int(r["trial"]),
            "source_neighbors_within_radius_0_50": n_local,
            "nearest_source_distance": min_d,
            "mean_3_nearest_source_distance": mean3,
            "mean_5_nearest_source_distance": mean5,
        })

    detail_df = pd.DataFrame(detail)

    # Source-source geometry for reference, excluding self.
    source_self_nn = []
    source_self_n_radius = []
    for i, q in enumerate(Zs):
        d = np.sqrt(((Zs - q) ** 2).sum(axis=1))
        d[i] = np.inf
        source_self_nn.append(float(np.min(d)))
        source_self_n_radius.append(int((d <= LOCAL_RADIUS).sum()))

    # Target-target geometry for reference, excluding self.
    target_self_nn = []
    target_self_n_radius = []
    for i, q in enumerate(Zt):
        d = np.sqrt(((Zt - q) ** 2).sum(axis=1))
        d[i] = np.inf
        target_self_nn.append(float(np.min(d)))
        target_self_n_radius.append(int((d <= LOCAL_RADIUS).sum()))

    visible_rows = int((detail_df["source_neighbors_within_radius_0_50"] > 0).sum())
    target_n = len(target)

    summary = {
        "experiment": "Stage6 6C-03 transfer visibility diagnostic",
        "development_only": True,
        "final_stage6_seeds_used": False,
        "source_composition": source_name,
        "target_composition": target_name,
        "frozen_local_radius": LOCAL_RADIUS,
        "source_rows": int(len(source)),
        "target_rows": int(target_n),
        "target_rows_with_any_source_memory_within_radius": visible_rows,
        "target_visibility_rate": float(visible_rows / target_n),
        "source_neighbors_within_radius": {
            "mean": float(np.mean(source_neighbor_counts)),
            "median": float(np.median(source_neighbor_counts)),
            "min": int(np.min(source_neighbor_counts)),
            "max": int(np.max(source_neighbor_counts)),
        },
        "nearest_source_distance": {
            "mean": float(np.mean(source_min_distances)),
            "median": float(np.median(source_min_distances)),
            "min": float(np.min(source_min_distances)),
            "max": float(np.max(source_min_distances)),
        },
        "mean_3_nearest_source_distance": float(np.mean(source_mean3_distances)),
        "mean_5_nearest_source_distance": float(np.mean(source_mean5_distances)),
        "source_source_geometry": {
            "nearest_neighbor_mean": float(np.mean(source_self_nn)),
            "nearest_neighbor_median": float(np.median(source_self_nn)),
            "neighbors_within_radius_mean": float(np.mean(source_self_n_radius)),
        },
        "target_target_geometry": {
            "nearest_neighbor_mean": float(np.mean(target_self_nn)),
            "nearest_neighbor_median": float(np.median(target_self_nn)),
            "neighbors_within_radius_mean": float(np.mean(target_self_n_radius)),
        },
        "interpretation": (
            "If target visibility is near zero, 6C02's null transfer is explained "
            "by lack of local source-memory support under the frozen Stage5 geometry. "
            "If visibility is substantial, source memory was available but behaviorally "
            "neutral under the frozen override rule."
        ),
        "status": "PASS_STAGE6C03_TRANSFER_VISIBILITY_DIAGNOSTIC",
    }

    OUT_DETAIL.parent.mkdir(parents=True, exist_ok=True)
    detail_df.to_csv(OUT_DETAIL, index=False)
    OUT_SUM.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 126)
    print("STAGE 6C-03: TRANSFER VISIBILITY DIAGNOSTIC")
    print("=" * 126)
    print("Development only:             YES")
    print("Final Stage6 seeds touched:   NO")
    print()
    print("SOURCE")
    print(" ", source_name)
    print("TARGET")
    print(" ", target_name)
    print()
    print(f"Frozen local radius:                    {LOCAL_RADIUS:.2f}")
    print(f"Source rows:                            {len(source)}")
    print(f"Target rows:                            {target_n}")
    print(f"Target rows with source support:        {visible_rows}/{target_n} ({visible_rows/target_n:.1%})")
    print(f"Mean source neighbors within radius:    {np.mean(source_neighbor_counts):.3f}")
    print(f"Median source neighbors within radius:  {np.median(source_neighbor_counts):.3f}")
    print(f"Max source neighbors within radius:     {np.max(source_neighbor_counts)}")
    print()
    print("TARGET -> SOURCE DISTANCE")
    print("-" * 126)
    print(f"Nearest source distance mean:           {np.mean(source_min_distances):.4f}")
    print(f"Nearest source distance median:         {np.median(source_min_distances):.4f}")
    print(f"Nearest source distance min:            {np.min(source_min_distances):.4f}")
    print(f"Nearest source distance max:            {np.max(source_min_distances):.4f}")
    print()
    print("WITHIN-COMPOSITION REFERENCE")
    print("-" * 126)
    print(f"Source-source nearest neighbor mean:    {np.mean(source_self_nn):.4f}")
    print(f"Source-source local neighbors mean:     {np.mean(source_self_n_radius):.3f}")
    print(f"Target-target nearest neighbor mean:    {np.mean(target_self_nn):.4f}")
    print(f"Target-target local neighbors mean:     {np.mean(target_self_n_radius):.3f}")
    print()

    if visible_rows == 0:
        print("INTERPRETATION: Source memory is completely invisible to target states at the frozen Stage5 radius.")
        print("6C02 therefore represents NO OPERATIONAL TRANSFER, not positive or negative transfer.")
    elif visible_rows / target_n < 0.20:
        print("INTERPRETATION: Source memory has only sparse visibility in target states.")
        print("6C02's null effect is primarily a representation/local-support limitation.")
    else:
        print("INTERPRETATION: Source memory is substantially visible to target states.")
        print("6C02's null effect is behavioral neutrality under the frozen override rule.")

    print()
    print("Saved:", OUT_DETAIL)
    print("Saved:", OUT_SUM)
    print()
    print("STATUS: PASS_STAGE6C03_TRANSFER_VISIBILITY_DIAGNOSTIC")


if __name__ == "__main__":
    main()
