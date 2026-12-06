from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")
STAGE5 = Path(r"C:\robot_research\robot_recovery_stage5_lifelong_recovery")

MEM_MODEL = STAGE4 / "models" / "experiment09_frozen_observable_knn5.joblib"
DEV_DETAIL = STAGE5 / "results" / "experiment5A06_confidence_shift_episode_detail.csv"
STRONG_DP = STAGE5 / "data" / "experiment5A03_strong_decision_points.csv"
SELECTED_SHIFT = STAGE5 / "config" / "experiment5A06_selected_confidence_shift.json"

OUT_CSV = STAGE5 / "results" / "experiment5A10_failure_override_calibration.csv"
OUT_EP = STAGE5 / "results" / "experiment5A10_failure_override_episode_detail.csv"
OUT_JSON = STAGE5 / "config" / "experiment5A10_selected_failure_override_rule.json"

FEATURES = [
    "best3_p",
    "last_action_changed_state",
    "state_change_magnitude",
    "ik_failed",
    "estimated_shift_m_filled",
]

MIN_FAILURE_CANDIDATES = [3, 2, 1]
MAX_LOCAL_DISTANCE = 0.50


def opposite(action: str) -> str:
    return "REPLAN" if action == "KEEP" else "KEEP"


def local_failure_evidence(qz, X, actions, rewards, target_action, max_dist):
    mask = actions == target_action
    idx = np.flatnonzero(mask)

    if len(idx) == 0:
        return {"n_local": 0, "n_fail": 0, "n_success": 0, "nearest_distance": np.nan}

    d = np.sqrt(((X[idx] - qz) ** 2).sum(axis=1))
    local = d <= max_dist

    if not np.any(local):
        return {
            "n_local": 0,
            "n_fail": 0,
            "n_success": 0,
            "nearest_distance": float(np.min(d)),
        }

    local_rewards = rewards[idx][local]
    return {
        "n_local": int(len(local_rewards)),
        "n_fail": int(np.sum(local_rewards == 0)),
        "n_success": int(np.sum(local_rewards == 1)),
        "nearest_distance": float(np.min(d)),
    }


def run_rule(joined, scaler, min_failures):
    X = np.empty((0, len(FEATURES)), dtype=float)
    actions = np.array([], dtype=object)
    rewards = np.array([], dtype=int)
    rows = []

    for t, r in joined.iterrows():
        q_raw = np.array([[float(r[f]) for f in FEATURES]], dtype=float)
        qz = scaler.transform(q_raw)[0]

        baseline = str(r["stage4_choice"])
        alt = opposite(baseline)

        base_ev = local_failure_evidence(
            qz, X, actions, rewards, baseline, MAX_LOCAL_DISTANCE
        )
        alt_ev = local_failure_evidence(
            qz, X, actions, rewards, alt, MAX_LOCAL_DISTANCE
        )

        override = (
            base_ev["n_fail"] >= min_failures
            and base_ev["n_success"] == 0
            and alt_ev["n_fail"] < min_failures
        )

        choice = alt if override else baseline

        keep_success = int(r["keep_success"])
        replan_success = int(r["replan_success"])
        factual_success = keep_success if choice == "KEEP" else replan_success

        X = np.vstack([X, qz.reshape(1, -1)])
        actions = np.append(actions, choice)
        rewards = np.append(rewards, factual_success)

        rows.append({
            "min_failures": min_failures,
            "episode_index": int(t + 1),
            "seed": r["seed"],
            "failure1": r["failure1"],
            "failure2": r["failure2"],
            "failure3": r["failure3"],
            "baseline_stage4_choice": baseline,
            "executed_choice": choice,
            "override": bool(override),
            "baseline_local_n": base_ev["n_local"],
            "baseline_local_failures": base_ev["n_fail"],
            "baseline_local_successes": base_ev["n_success"],
            "alternate_local_n": alt_ev["n_local"],
            "alternate_local_failures": alt_ev["n_fail"],
            "alternate_local_successes": alt_ev["n_success"],
            "baseline_nearest_distance": base_ev["nearest_distance"],
            "alternate_nearest_distance": alt_ev["nearest_distance"],
            "factual_success": factual_success,
            "stage4_success": int(r["stage4_success"]),
            "oracle_success": int(r["oracle_success"]),
            "deployment_memory_rows_after_update": int(len(X)),
        })

    return pd.DataFrame(rows)


def main():
    for p in [MEM_MODEL, DEV_DETAIL, STRONG_DP, SELECTED_SHIFT]:
        if not p.exists():
            raise FileNotFoundError(p)

    shift = json.loads(SELECTED_SHIFT.read_text(encoding="utf-8"))
    if abs(float(shift.get("selected_offset")) - (-0.20)) > 1e-12:
        raise RuntimeError("Expected selected best3_p offset -0.20.")

    mem_model = joblib.load(MEM_MODEL)
    scaler = mem_model["scaler"]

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
        0.0,
        1.0,
    )
    for f in FEATURES[1:]:
        joined[f] = pd.to_numeric(joined[raw_map[f]], errors="raise").astype(float)

    joined = joined.reset_index(drop=True)

    stage4_rate = float(joined["stage4_success"].mean())
    oracle_rate = float(joined["oracle_success"].mean())

    print("=" * 122)
    print("STAGE 5A-10: LOCAL VERIFIED-FAILURE OVERRIDE CALIBRATION")
    print("=" * 122)
    print("Development-only.")
    print("Selected shift: best3_p -0.20")
    print(f"Local radius: {MAX_LOCAL_DISTANCE:.2f} standardized units")
    print("Candidate minimum verified failures:", MIN_FAILURE_CANDIDATES)
    print("Policy uses ONLY prior observable deployment states + executed factual outcomes.")
    print("Full failure sequence is NOT used for decision-making.")
    print("Final Stage 5 seeds used: NO")
    print()

    all_ep = []
    summaries = []

    for nfail in MIN_FAILURE_CANDIDATES:
        ep = run_rule(joined, scaler, nfail)
        all_ep.append(ep)

        success = float(ep["factual_success"].mean())
        helpful = int(
            ((ep["factual_success"] == 1) & (ep["stage4_success"] == 0)).sum()
        )
        harmful = int(
            ((ep["factual_success"] == 0) & (ep["stage4_success"] == 1)).sum()
        )

        summaries.append({
            "min_verified_failures": nfail,
            "local_radius_standardized": MAX_LOCAL_DISTANCE,
            "success_rate": success,
            "stage4_success_rate": stage4_rate,
            "oracle_success_rate": oracle_rate,
            "gain_vs_stage4_pp": 100 * (success - stage4_rate),
            "gap_to_oracle_pp": 100 * (oracle_rate - success),
            "n_overrides": int(ep["override"].sum()),
            "helpful_overrides": helpful,
            "harmful_overrides": harmful,
            "qualifies": bool(success > stage4_rate and helpful > harmful),
        })

    summary = pd.DataFrame(summaries)
    detail = pd.concat(all_ep, ignore_index=True)

    qualifying = summary[summary["qualifies"]].sort_values(
        "min_verified_failures", ascending=False
    )
    selected = (
        None if qualifying.empty
        else int(qualifying.iloc[0]["min_verified_failures"])
    )

    manifest = {
        "experiment": "Stage5 5A-10 local verified-failure override calibration",
        "development_only": True,
        "final_stage5_seeds_used": False,
        "selected_shift": {"feature": "best3_p", "offset": -0.20},
        "decision_inputs": FEATURES,
        "prohibited_decision_input": "full ordered failure sequence",
        "local_radius_standardized": MAX_LOCAL_DISTANCE,
        "candidate_min_verified_failures": MIN_FAILURE_CANDIDATES,
        "update_rule": (
            "Append only executed action and verified binary outcome after each episode."
        ),
        "override_rule": (
            "Start from frozen Stage4 choice. Switch only when baseline action has at "
            "least N prior local verified failures within radius 0.50, zero local "
            "verified successes, and alternate action has fewer than N local failures."
        ),
        "selection_rule": (
            "Choose the most conservative qualifying rule, i.e. largest N."
        ),
        "selected_min_verified_failures": selected,
        "results": summary.to_dict(orient="records"),
        "status": (
            "SELECTED_FAILURE_OVERRIDE_RULE"
            if selected is not None
            else "NO_FAILURE_OVERRIDE_RULE_QUALIFIED"
        ),
    }

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    summary.to_csv(OUT_CSV, index=False)
    detail.to_csv(OUT_EP, index=False)
    OUT_JSON.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("CALIBRATION RESULTS")
    print("-" * 122)
    print(summary.to_string(index=False))
    print()

    if selected is None:
        print("STATUS: NO_FAILURE_OVERRIDE_RULE_QUALIFIED")
        print("Next: diagnose local-radius coverage before changing the rule.")
    else:
        print(f"SELECTED RULE: override after {selected} local verified failures")
        print(f"with radius <= {MAX_LOCAL_DISTANCE:.2f} standardized units.")
        print("Next: freeze this rule before touching final Stage 5 seeds.")

    print()
    print("Saved:", OUT_CSV)
    print("Saved:", OUT_EP)
    print("Saved:", OUT_JSON)


if __name__ == "__main__":
    main()
