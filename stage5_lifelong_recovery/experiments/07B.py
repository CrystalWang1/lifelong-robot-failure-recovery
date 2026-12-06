from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

STAGE3 = Path(r"C:\robot_research\robot_recovery_stage3_selective_replanning")
STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")
STAGE5 = Path(r"C:\robot_research\robot_recovery_stage5_lifelong_recovery")

MEMORY_CSV = STAGE4 / "data" / "episodic_memory.csv"
MEM_MODEL = STAGE4 / "models" / "experiment09_frozen_observable_knn5.joblib"
DEV_DETAIL = STAGE5 / "results" / "experiment5A06_confidence_shift_episode_detail.csv"
SELECTED_SHIFT = STAGE5 / "config" / "experiment5A06_selected_confidence_shift.json"

OUT_EP = STAGE5 / "results" / "experiment5A07_factual_online_replay_episodes.csv"
OUT_CURVE = STAGE5 / "results" / "experiment5A07_factual_online_learning_curve.csv"
OUT_SUMMARY = STAGE5 / "results" / "experiment5A07_factual_online_replay_summary.json"
OUT_FREEZE = STAGE5 / "config" / "experiment5A07_factual_update_rule_freeze.json"

FEATURES = [
    "best3_p",
    "last_action_changed_state",
    "state_change_magnitude",
    "ik_failed",
    "estimated_shift_m_filled",
]

K = 5
CHECKPOINTS = [0, 10, 25, 50, 100, 150, 180]

# Candidate column names are only schema compatibility aliases, not tuning.
KEEP_SUCCESS_CANDIDATES = [
    "keep_success", "always_keep_success", "15J_success",
    "outcome_keep_success", "oracle_keep_success", "keep_success_if_paired"
]
REPLAN_SUCCESS_CANDIDATES = [
    "replan_success", "always_replan_success", "15K_v2_success",
    "outcome_replan_success", "oracle_replan_success", "replan_success_if_paired"
]


def resolve_col(df, candidates, label):
    for c in candidates:
        if c in df.columns:
            return c
    raise RuntimeError(
        f"Could not resolve {label} column. "
        f"Tried {candidates}. Available columns:\n{list(df.columns)}"
    )


def weighted_action_value(query_z, X, y, known_mask, k=5):
    idx_all = np.flatnonzero(known_mask)
    if len(idx_all) == 0:
        return np.nan, np.nan

    d = np.sqrt(((X[idx_all] - query_z) ** 2).sum(axis=1))
    take_local = np.argsort(d)[:min(k, len(d))]
    idx = idx_all[take_local]
    dd = d[take_local]

    w = 1.0 / np.maximum(dd, 1e-9)
    value = float(np.sum(w * y[idx]) / np.sum(w))
    return value, float(dd[0])


def choose_from_values(q_keep, q_replan, fallback):
    if np.isnan(q_keep) and np.isnan(q_replan):
        return fallback
    if np.isnan(q_keep):
        return "REPLAN"
    if np.isnan(q_replan):
        return "KEEP"
    if np.isclose(q_keep, q_replan):
        return fallback
    return "KEEP" if q_keep > q_replan else "REPLAN"


def main():
    for p in [MEMORY_CSV, MEM_MODEL, DEV_DETAIL, SELECTED_SHIFT]:
        if not p.exists():
            raise FileNotFoundError(p)

    freeze = json.loads(SELECTED_SHIFT.read_text(encoding="utf-8"))
    selected_offset = freeze.get("selected_offset")
    if selected_offset is None or abs(float(selected_offset) - (-0.20)) > 1e-12:
        raise RuntimeError(
            f"Expected frozen selected best3_p offset -0.20; got {selected_offset}"
        )

    mem_model = joblib.load(MEM_MODEL)
    scaler = mem_model["scaler"]

    hist = pd.read_csv(MEMORY_CSV).copy()
    dev = pd.read_csv(DEV_DETAIL).copy()

    # Use only decision-critical historical rows, matching Stage 4 frozen memory.
    if "oracle_meta_decision" in hist.columns:
        hist = hist[hist["oracle_meta_decision"].isin(["KEEP", "REPLAN"])].copy()

    if len(hist) != 112:
        print(
            f"NOTE: historical decision-critical row count is {len(hist)}, "
            "expected 112 from Stage 4. Continuing only if required fields are present."
        )

    keep_col = resolve_col(hist, KEEP_SUCCESS_CANDIDATES, "historical KEEP success")
    replan_col = resolve_col(hist, REPLAN_SUCCESS_CANDIDATES, "historical REPLAN success")

    missing_hist = [f for f in FEATURES if f not in hist.columns]
    if missing_hist:
        raise RuntimeError(
            f"Historical memory missing features: {missing_hist}\n"
            f"Available columns:\n{list(hist.columns)}"
        )

    # 5A-06 detail has shifted best3_p but not all other raw feature values.
    # Recover the unshifted decision state from the saved strong decision-point table.
    strong_dp_path = STAGE5 / "data" / "experiment5A03_strong_decision_points.csv"
    if not strong_dp_path.exists():
        raise FileNotFoundError(strong_dp_path)
    dp = pd.read_csv(strong_dp_path).copy()

    dp["__seed"] = dp["local.seed"].astype(str)
    dp["__f1"] = dp["local.triple[0]"].astype(str)
    dp["__f2"] = dp["local.triple[1]"].astype(str)
    dp["__f3"] = dp["local.triple[2]"].astype(str)

    dev = dev[np.isclose(dev["best3_p_offset"].astype(float), -0.20)].copy()
    dev["__seed"] = dev["seed"].astype(str)
    dev["__f1"] = dev["failure1"].astype(str)
    dev["__f2"] = dev["failure2"].astype(str)
    dev["__f3"] = dev["failure3"].astype(str)

    keys = ["__seed", "__f1", "__f2", "__f3"]

    if len(dev) != 180:
        raise RuntimeError(f"Expected 180 selected-shift development rows; got {len(dev)}.")

    if dp.duplicated(keys).any() or dev.duplicated(keys).any():
        raise RuntimeError("Development merge keys are not one-to-one.")

    raw_map = {
        "best3_p": "local.best3.p",
        "last_action_changed_state": "local.s2.last_action_changed_state",
        "state_change_magnitude": "local.s2.state_change_magnitude",
        "ik_failed": "local.s2.ik_failed",
        "estimated_shift_m_filled": "local.s2.estimated_shift_m_filled",
    }

    need = keys + list(raw_map.values())
    joined = dev.merge(
        dp[need],
        on=keys,
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if int((joined["_merge"] == "both").sum()) != 180:
        raise RuntimeError("Could not recover all 180 strong-shift decision states.")

    # Apply the frozen selected observation shift.
    joined["best3_p"] = np.clip(
        pd.to_numeric(joined[raw_map["best3_p"]], errors="raise").astype(float) - 0.20,
        0.0,
        1.0,
    )
    for f in FEATURES[1:]:
        joined[f] = pd.to_numeric(
            joined[raw_map[f]], errors="raise"
        ).astype(float)

    # Preserve deterministic sequential deployment order from the source file.
    joined = joined.reset_index(drop=True)

    X_hist_raw = hist[FEATURES].astype(float).to_numpy()
    X_hist = scaler.transform(X_hist_raw)

    keep_hist = pd.to_numeric(hist[keep_col], errors="raise").astype(int).to_numpy()
    replan_hist = pd.to_numeric(hist[replan_col], errors="raise").astype(int).to_numpy()

    # Action-outcome memory representation:
    # every historical simulation row contains factual outcomes for both actions.
    X_static = np.vstack([X_hist, X_hist])
    action_static = np.array(
        ["KEEP"] * len(X_hist) + ["REPLAN"] * len(X_hist), dtype=object
    )
    reward_static = np.concatenate([keep_hist, replan_hist]).astype(float)

    # Online learner starts from exactly the same bootstrap.
    X_online = X_static.copy()
    action_online = action_static.copy()
    reward_online = reward_static.copy()

    episode_rows = []

    cumulative = {
        "stage4": 0,
        "static_factual": 0,
        "online_factual": 0,
        "oracle": 0,
    }

    curve_rows = [{
        "episodes_seen": 0,
        "stage4_cumulative_success": np.nan,
        "static_factual_cumulative_success": np.nan,
        "online_factual_cumulative_success": np.nan,
        "oracle_cumulative_success": np.nan,
        "online_memory_entries": int(len(X_online)),
        "new_factual_entries": 0,
    }]

    for t, r in joined.iterrows():
        x_raw = np.array([float(r[f]) for f in FEATURES], dtype=float).reshape(1, -1)
        qz = scaler.transform(x_raw)[0]

        keep_success = int(r["keep_success"])
        replan_success = int(r["replan_success"])
        oracle_success = int(r["oracle_success"])

        stage4_choice = str(r["stage4_choice"])
        stage4_success = int(r["stage4_success"])

        # Static factual action-value kNN.
        static_keep_mask = action_static == "KEEP"
        static_replan_mask = action_static == "REPLAN"

        qk_static, dk_static = weighted_action_value(
            qz, X_static, reward_static, static_keep_mask, K
        )
        qr_static, dr_static = weighted_action_value(
            qz, X_static, reward_static, static_replan_mask, K
        )
        static_choice = choose_from_values(
            qk_static, qr_static, fallback=stage4_choice
        )
        static_success = (
            keep_success if static_choice == "KEEP" else replan_success
        )

        # Online factual action-value kNN, using only previous deployment facts.
        online_keep_mask = action_online == "KEEP"
        online_replan_mask = action_online == "REPLAN"

        qk_online, dk_online = weighted_action_value(
            qz, X_online, reward_online, online_keep_mask, K
        )
        qr_online, dr_online = weighted_action_value(
            qz, X_online, reward_online, online_replan_mask, K
        )
        online_choice = choose_from_values(
            qk_online, qr_online, fallback=stage4_choice
        )
        online_success = (
            keep_success if online_choice == "KEEP" else replan_success
        )

        # CRITICAL: update only AFTER decision + execution + verification.
        # Append only the executed action's factual observed outcome.
        X_online = np.vstack([X_online, qz.reshape(1, -1)])
        action_online = np.append(action_online, online_choice)
        reward_online = np.append(reward_online, float(online_success))

        cumulative["stage4"] += stage4_success
        cumulative["static_factual"] += static_success
        cumulative["online_factual"] += online_success
        cumulative["oracle"] += oracle_success

        episode_rows.append({
            "episode_index": int(t + 1),
            "seed": r["seed"],
            "failure1": r["failure1"],
            "failure2": r["failure2"],
            "failure3": r["failure3"],
            "best3_p_shifted": float(r["best3_p"]),
            "stage4_choice": stage4_choice,
            "stage4_success": stage4_success,
            "static_factual_choice": static_choice,
            "static_factual_success": int(static_success),
            "online_factual_choice": online_choice,
            "online_factual_success": int(online_success),
            "oracle_success": oracle_success,
            "online_q_keep": qk_online,
            "online_q_replan": qr_online,
            "online_nearest_keep_distance": dk_online,
            "online_nearest_replan_distance": dr_online,
            "online_memory_entries_after_update": int(len(X_online)),
        })

        n_seen = t + 1
        if n_seen in CHECKPOINTS:
            curve_rows.append({
                "episodes_seen": int(n_seen),
                "stage4_cumulative_success": cumulative["stage4"] / n_seen,
                "static_factual_cumulative_success": cumulative["static_factual"] / n_seen,
                "online_factual_cumulative_success": cumulative["online_factual"] / n_seen,
                "oracle_cumulative_success": cumulative["oracle"] / n_seen,
                "online_memory_entries": int(len(X_online)),
                "new_factual_entries": int(n_seen),
            })

    ep = pd.DataFrame(episode_rows)
    curve = pd.DataFrame(curve_rows)

    stage4_rate = float(ep["stage4_success"].mean())
    static_rate = float(ep["static_factual_success"].mean())
    online_rate = float(ep["online_factual_success"].mean())
    oracle_rate = float(ep["oracle_success"].mean())

    # Learning-specific paired counts: same algorithm with vs without updates.
    online_only = int(
        ((ep["online_factual_success"] == 1) &
         (ep["static_factual_success"] == 0)).sum()
    )
    static_only = int(
        ((ep["online_factual_success"] == 0) &
         (ep["static_factual_success"] == 1)).sum()
    )

    OUT_EP.parent.mkdir(parents=True, exist_ok=True)
    OUT_FREEZE.parent.mkdir(parents=True, exist_ok=True)

    ep.to_csv(OUT_EP, index=False)
    curve.to_csv(OUT_CURVE, index=False)

    freeze_manifest = {
        "experiment": "Stage5 5A-07 factual-only continual memory development replay",
        "status": "DEVELOPMENT_RULE_EVALUATED_NOT_FINAL_TEST",
        "selected_deployment_shift": {
            "feature": "best3_p",
            "offset": -0.20,
            "base_physical_slip_m": [0.17, 0.21],
        },
        "development_seed_bases": [5030027, 5130027, 5230027],
        "final_stage5_seeds_used": False,
        "features": FEATURES,
        "scaler": "frozen Stage4 Experiment09 scaler",
        "k": K,
        "bootstrap": {
            "source": "Stage4 decision-critical episodic memory",
            "rows": int(len(hist)),
            "action_outcome_entries": int(len(X_static)),
            "note": (
                "Bootstrap simulation memory contains outcomes for KEEP and REPLAN. "
                "Deployment updates are factual-only."
            ),
        },
        "deployment_update_rule": (
            "Before episode t: estimate KEEP and REPLAN success from k=5 inverse-distance "
            "nearest factual state-action memories. Execute higher-valued action; tie falls "
            "back to frozen Stage4 choice. After verification, append only executed action "
            "and its observed binary success. Never append the unexecuted counterfactual."
        ),
        "development_results": {
            "stage4_static_success": stage4_rate,
            "same_factual_policy_no_updates_success": static_rate,
            "factual_policy_online_updates_success": online_rate,
            "oracle_success": oracle_rate,
            "online_minus_static_pp": 100 * (online_rate - static_rate),
            "online_minus_stage4_pp": 100 * (online_rate - stage4_rate),
            "gap_online_to_oracle_pp": 100 * (oracle_rate - online_rate),
            "online_only_successes_vs_static": online_only,
            "static_only_successes_vs_online": static_only,
        },
    }

    OUT_SUMMARY.write_text(
        json.dumps(freeze_manifest, indent=2), encoding="utf-8"
    )
    OUT_FREEZE.write_text(
        json.dumps(freeze_manifest, indent=2), encoding="utf-8"
    )

    print("=" * 120)
    print("STAGE 5A-07: FACTUAL-ONLY CONTINUAL MEMORY — DEVELOPMENT REPLAY")
    print("=" * 120)
    print("Selected shift: best3_p -0.20")
    print("Final Stage 5 seeds used: NO")
    print("Online update uses only executed action + verified factual outcome.")
    print()
    print("FINAL DEVELOPMENT RESULTS")
    print("-" * 120)
    print(f"Frozen Stage4:                  {stage4_rate:.3%}")
    print(f"Static factual action-value:    {static_rate:.3%}")
    print(f"Online factual action-value:    {online_rate:.3%}")
    print(f"Oracle ceiling:                 {oracle_rate:.3%}")
    print(f"Online - static:                {100*(online_rate-static_rate):+.2f} pp")
    print(f"Online - Stage4:                {100*(online_rate-stage4_rate):+.2f} pp")
    print(f"Gap online to oracle:           {100*(oracle_rate-online_rate):.2f} pp")
    print(f"Online-only wins vs static:     {online_only}")
    print(f"Static-only wins vs online:     {static_only}")
    print()
    print("LEARNING CURVE")
    print("-" * 120)
    print(curve.to_string(index=False))
    print()
    print("Saved:", OUT_EP)
    print("Saved:", OUT_CURVE)
    print("Saved:", OUT_SUMMARY)
    print("Saved:", OUT_FREEZE)
    print()
    print("STATUS: DEVELOPMENT_FACTUAL_UPDATE_RULE_EVALUATED")
    print("Do not use final Stage 5 seeds until this result is reviewed and the rule is frozen.")

if __name__ == "__main__":
    main()
