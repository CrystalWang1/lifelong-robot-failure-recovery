from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")
STAGE5 = Path(r"C:\robot_research\robot_recovery_stage5_lifelong_recovery")

MEMORY_CSV = STAGE4 / "data" / "episodic_memory.csv"
MEM_MODEL = STAGE4 / "models" / "experiment09_frozen_observable_knn5.joblib"
DEV_DETAIL = STAGE5 / "results" / "experiment5A06_confidence_shift_episode_detail.csv"
SELECTED_SHIFT = STAGE5 / "config" / "experiment5A06_selected_confidence_shift.json"
STRONG_DP = STAGE5 / "data" / "experiment5A03_strong_decision_points.csv"

OUT_CSV = STAGE5 / "results" / "experiment5A09_deployment_weight_calibration.csv"
OUT_EP = STAGE5 / "results" / "experiment5A09_deployment_weight_episode_detail.csv"
OUT_JSON = STAGE5 / "config" / "experiment5A09_selected_deployment_weight.json"

FEATURES = [
    "best3_p",
    "last_action_changed_state",
    "state_change_magnitude",
    "ik_failed",
    "estimated_shift_m_filled",
]

K = 5
DEPLOYMENT_WEIGHT_CANDIDATES = [2.0, 5.0, 10.0]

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
    raise RuntimeError(f"Could not resolve {label}. Available columns: {list(df.columns)}")

def weighted_action_value(query_z, X, y, action, source_weight, which_action, k=5):
    mask = action == which_action
    idx_all = np.flatnonzero(mask)
    if len(idx_all) == 0:
        return np.nan, np.nan

    d = np.sqrt(((X[idx_all] - query_z) ** 2).sum(axis=1))
    take = np.argsort(d)[:min(k, len(d))]
    idx = idx_all[take]
    dd = d[take]

    w = source_weight[idx] / np.maximum(dd, 1e-9)
    value = float(np.sum(w * y[idx]) / np.sum(w))
    return value, float(dd[0])

def choose(qk, qr, fallback):
    if np.isnan(qk) and np.isnan(qr):
        return fallback
    if np.isnan(qk):
        return "REPLAN"
    if np.isnan(qr):
        return "KEEP"
    if np.isclose(qk, qr):
        return fallback
    return "KEEP" if qk > qr else "REPLAN"

def run_policy(joined, scaler, X_hist, keep_hist, replan_hist, deployment_weight):
    X = np.vstack([X_hist, X_hist])
    action = np.array(["KEEP"] * len(X_hist) + ["REPLAN"] * len(X_hist), dtype=object)
    reward = np.concatenate([keep_hist, replan_hist]).astype(float)
    source_weight = np.ones(len(X), dtype=float)

    rows = []

    for t, r in joined.iterrows():
        q = scaler.transform(
            np.array([[float(r[f]) for f in FEATURES]], dtype=float)
        )[0]

        fallback = str(r["stage4_choice"])

        qk, dk = weighted_action_value(
            q, X, reward, action, source_weight, "KEEP", K
        )
        qr, dr = weighted_action_value(
            q, X, reward, action, source_weight, "REPLAN", K
        )

        c = choose(qk, qr, fallback)

        keep_success = int(r["keep_success"])
        replan_success = int(r["replan_success"])
        factual_success = keep_success if c == "KEEP" else replan_success

        # Append only after execution and verification.
        X = np.vstack([X, q.reshape(1, -1)])
        action = np.append(action, c)
        reward = np.append(reward, float(factual_success))
        source_weight = np.append(source_weight, float(deployment_weight))

        rows.append({
            "deployment_weight": deployment_weight,
            "episode_index": int(t + 1),
            "seed": r["seed"],
            "failure1": r["failure1"],
            "failure2": r["failure2"],
            "failure3": r["failure3"],
            "choice": c,
            "factual_success": int(factual_success),
            "oracle_success": int(r["oracle_success"]),
            "stage4_success": int(r["stage4_success"]),
            "q_keep": qk,
            "q_replan": qr,
            "nearest_keep_distance": dk,
            "nearest_replan_distance": dr,
            "memory_entries_after_update": int(len(X)),
        })

    return pd.DataFrame(rows)

def main():
    for p in [MEMORY_CSV, MEM_MODEL, DEV_DETAIL, SELECTED_SHIFT, STRONG_DP]:
        if not p.exists():
            raise FileNotFoundError(p)

    shift_manifest = json.loads(SELECTED_SHIFT.read_text(encoding="utf-8"))
    if abs(float(shift_manifest.get("selected_offset")) - (-0.20)) > 1e-12:
        raise RuntimeError("Expected selected best3_p offset -0.20.")

    mem_model = joblib.load(MEM_MODEL)
    scaler = mem_model["scaler"]

    hist = pd.read_csv(MEMORY_CSV).copy()
    if "oracle_meta_decision" in hist.columns:
        hist = hist[hist["oracle_meta_decision"].isin(["KEEP", "REPLAN"])].copy()

    keep_col = resolve_col(hist, KEEP_SUCCESS_CANDIDATES, "KEEP success")
    replan_col = resolve_col(hist, REPLAN_SUCCESS_CANDIDATES, "REPLAN success")

    X_hist = scaler.transform(hist[FEATURES].astype(float).to_numpy())
    keep_hist = pd.to_numeric(hist[keep_col], errors="raise").astype(int).to_numpy()
    replan_hist = pd.to_numeric(hist[replan_col], errors="raise").astype(int).to_numpy()

    dev = pd.read_csv(DEV_DETAIL).copy()
    dev = dev[np.isclose(dev["best3_p_offset"].astype(float), -0.20)].copy()

    dp = pd.read_csv(STRONG_DP).copy()

    dev["__seed"] = dev["seed"].astype(str)
    dev["__f1"] = dev["failure1"].astype(str)
    dev["__f2"] = dev["failure2"].astype(str)
    dev["__f3"] = dev["failure3"].astype(str)

    dp["__seed"] = dp["local.seed"].astype(str)
    dp["__f1"] = dp["local.triple[0]"].astype(str)
    dp["__f2"] = dp["local.triple[1]"].astype(str)
    dp["__f3"] = dp["local.triple[2]"].astype(str)

    keys = ["__seed", "__f1", "__f2", "__f3"]

    raw_map = {
        "best3_p": "local.best3.p",
        "last_action_changed_state": "local.s2.last_action_changed_state",
        "state_change_magnitude": "local.s2.state_change_magnitude",
        "ik_failed": "local.s2.ik_failed",
        "estimated_shift_m_filled": "local.s2.estimated_shift_m_filled",
    }

    joined = dev.merge(
        dp[keys + list(raw_map.values())],
        on=keys,
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if len(joined) != 180 or int((joined["_merge"] == "both").sum()) != 180:
        raise RuntimeError("Could not reconstruct all 180 development episodes.")

    joined["best3_p"] = np.clip(
        pd.to_numeric(joined[raw_map["best3_p"]], errors="raise").astype(float) - 0.20,
        0.0, 1.0,
    )

    for f in FEATURES[1:]:
        joined[f] = pd.to_numeric(
            joined[raw_map[f]], errors="raise"
        ).astype(float)

    joined = joined.reset_index(drop=True)

    print("=" * 120)
    print("STAGE 5A-09: DEPLOYMENT-EVIDENCE WEIGHT CALIBRATION")
    print("=" * 120)
    print("Development-only.")
    print("Selected shift: best3_p -0.20")
    print("Historical bootstrap source weight: 1.0")
    print("Deployment evidence candidates:", DEPLOYMENT_WEIGHT_CANDIDATES)
    print("Final Stage 5 seeds used: NO")
    print()

    all_eps = []
    summaries = []

    stage4_rate = float(joined["stage4_success"].mean())
    oracle_rate = float(joined["oracle_success"].mean())

    for w in DEPLOYMENT_WEIGHT_CANDIDATES:
        ep = run_policy(
            joined, scaler, X_hist, keep_hist, replan_hist, w
        )
        all_eps.append(ep)

        rate = float(ep["factual_success"].mean())
        online_only = int(
            ((ep["factual_success"] == 1) &
             (joined["stage4_success"].to_numpy() == 0)).sum()
        )
        stage4_only = int(
            ((ep["factual_success"] == 0) &
             (joined["stage4_success"].to_numpy() == 1)).sum()
        )

        summaries.append({
            "deployment_weight": w,
            "success_rate": rate,
            "stage4_success_rate": stage4_rate,
            "oracle_success_rate": oracle_rate,
            "gain_vs_stage4_pp": 100 * (rate - stage4_rate),
            "gap_to_oracle_pp": 100 * (oracle_rate - rate),
            "online_only_wins_vs_stage4": online_only,
            "stage4_only_wins_vs_online": stage4_only,
            "qualifies": bool(
                rate > stage4_rate and
                online_only > stage4_only
            ),
        })

    summary = pd.DataFrame(summaries)
    detail = pd.concat(all_eps, ignore_index=True)

    qualifying = summary[summary["qualifies"]].sort_values("deployment_weight")
    selected = None if qualifying.empty else float(qualifying.iloc[0]["deployment_weight"])

    manifest = {
        "experiment": "Stage5 5A-09 deployment-evidence weight calibration",
        "development_only": True,
        "final_stage5_seeds_used": False,
        "selected_shift": {"feature": "best3_p", "offset": -0.20},
        "historical_bootstrap_weight": 1.0,
        "deployment_weight_candidates_frozen_before_evaluation": DEPLOYMENT_WEIGHT_CANDIDATES,
        "k": K,
        "update_rule": (
            "Append only executed action and verified binary outcome after each episode. "
            "Deployment memories receive source multiplier alpha; historical bootstrap "
            "memories retain source weight 1. Distance weighting remains inverse-distance."
        ),
        "selection_rule": (
            "Choose mildest alpha with success > frozen Stage4 and more helpful than harmful paired changes."
        ),
        "selected_deployment_weight": selected,
        "results": summary.to_dict(orient="records"),
        "status": (
            "SELECTED_DEPLOYMENT_WEIGHT"
            if selected is not None
            else "NO_WEIGHT_CANDIDATE_IMPROVED"
        ),
    }

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    summary.to_csv(OUT_CSV, index=False)
    detail.to_csv(OUT_EP, index=False)
    OUT_JSON.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("CALIBRATION RESULTS")
    print("-" * 120)
    print(summary.to_string(index=False))
    print()

    if selected is None:
        print("STATUS: NO_WEIGHT_CANDIDATE_IMPROVED")
        print("Next: use an explicit local failure-count / override rule rather than source weighting.")
    else:
        print(f"SELECTED DEPLOYMENT EVIDENCE WEIGHT: {selected:.1f}x")
        print("Next: freeze the factual learning rule, then run a fresh prospective final Stage 5 stream.")

    print()
    print("Saved:", OUT_CSV)
    print("Saved:", OUT_EP)
    print("Saved:", OUT_JSON)

if __name__ == "__main__":
    main()
