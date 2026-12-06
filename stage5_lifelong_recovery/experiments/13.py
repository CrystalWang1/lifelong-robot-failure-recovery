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
RULE_FREEZE = STAGE5 / "config" / "experiment5A11_final_rule_freeze.json"

OUT_SUMMARY_CSV = STAGE5 / "results" / "experiment5B01_bounded_memory_calibration.csv"
OUT_EPISODES = STAGE5 / "results" / "experiment5B01_bounded_memory_episode_detail.csv"
OUT_JSON = STAGE5 / "config" / "experiment5B01_selected_memory_rule.json"

FEATURES = [
    "best3_p",
    "last_action_changed_state",
    "state_change_magnitude",
    "ik_failed",
    "estimated_shift_m_filled",
]

BEST3_OFFSET = -0.20
LOCAL_RADIUS = 0.50
MIN_FAILURES = 3

MEMORY_BUDGETS = [25, 50, 100]
STRATEGIES = ["FIFO", "STRATIFIED_ACTION_OUTCOME"]
MAX_LOSS_VS_UNBOUNDED_PP = 1.0


def opposite(action: str) -> str:
    if action == "KEEP":
        return "REPLAN"
    if action == "REPLAN":
        return "KEEP"
    raise ValueError(action)


def local_evidence(q, X, actions, rewards, action):
    idx = np.flatnonzero(actions == action)
    if len(idx) == 0:
        return 0, 0, 0
    d = np.sqrt(((X[idx] - q) ** 2).sum(axis=1))
    local = d <= LOCAL_RADIUS
    if not np.any(local):
        return 0, 0, 0
    rr = rewards[idx][local]
    return int(len(rr)), int(np.sum(rr == 0)), int(np.sum(rr == 1))


def consolidate_fifo(X, actions, rewards, timestamps, budget):
    if len(X) <= budget:
        return X, actions, rewards, timestamps, 0
    n_remove = len(X) - budget
    order = np.argsort(timestamps)
    remove = set(order[:n_remove].tolist())
    keep = np.array([i not in remove for i in range(len(X))], dtype=bool)
    return X[keep], actions[keep], rewards[keep], timestamps[keep], n_remove


def consolidate_stratified(X, actions, rewards, timestamps, budget):
    removed = 0
    while len(X) > budget:
        strata = [
            ("KEEP", 0),
            ("KEEP", 1),
            ("REPLAN", 0),
            ("REPLAN", 1),
        ]
        counts = {
            s: int(np.sum((actions == s[0]) & (rewards == s[1])))
            for s in strata
        }
        max_count = max(counts.values())
        largest = [s for s, c in counts.items() if c == max_count]

        candidates = []
        for a, r in largest:
            idx = np.flatnonzero((actions == a) & (rewards == r))
            if len(idx):
                candidates.append(idx[np.argmin(timestamps[idx])])

        if not candidates:
            raise RuntimeError("No eviction candidate found.")

        evict = min(candidates, key=lambda i: timestamps[i])
        keep = np.ones(len(X), dtype=bool)
        keep[evict] = False
        X = X[keep]
        actions = actions[keep]
        rewards = rewards[keep]
        timestamps = timestamps[keep]
        removed += 1

    return X, actions, rewards, timestamps, removed


def consolidate(X, actions, rewards, timestamps, budget, strategy):
    if budget is None:
        return X, actions, rewards, timestamps, 0
    if strategy == "FIFO":
        return consolidate_fifo(X, actions, rewards, timestamps, budget)
    if strategy == "STRATIFIED_ACTION_OUTCOME":
        return consolidate_stratified(X, actions, rewards, timestamps, budget)
    raise ValueError(strategy)


def run_policy(joined, scaler, budget=None, strategy="UNBOUNDED"):
    X = np.empty((0, len(FEATURES)), dtype=float)
    actions = np.array([], dtype=object)
    rewards = np.array([], dtype=int)
    timestamps = np.array([], dtype=int)

    rows = []
    total_evictions = 0

    for t, r in joined.iterrows():
        q_raw = np.array([[float(r[f]) for f in FEATURES]], dtype=float)
        q = scaler.transform(q_raw)[0]

        baseline = str(r["stage4_choice"])
        alt = opposite(baseline)

        _, base_fail, base_success = local_evidence(q, X, actions, rewards, baseline)
        _, alt_fail, _ = local_evidence(q, X, actions, rewards, alt)

        override = (
            base_fail >= MIN_FAILURES
            and base_success == 0
            and alt_fail < MIN_FAILURES
        )

        choice = alt if override else baseline

        keep_success = int(r["keep_success"])
        replan_success = int(r["replan_success"])
        factual_success = keep_success if choice == "KEEP" else replan_success

        X = np.vstack([X, q.reshape(1, -1)])
        actions = np.append(actions, choice)
        rewards = np.append(rewards, factual_success)
        timestamps = np.append(timestamps, t + 1)

        evicted = 0
        if budget is not None:
            X, actions, rewards, timestamps, evicted = consolidate(
                X, actions, rewards, timestamps, budget, strategy
            )
            total_evictions += evicted

        rows.append({
            "strategy": strategy,
            "memory_budget": "UNBOUNDED" if budget is None else int(budget),
            "episode_index": int(t + 1),
            "seed": r["seed"],
            "failure1": r["failure1"],
            "failure2": r["failure2"],
            "failure3": r["failure3"],
            "stage4_choice": baseline,
            "stage4_success": int(r["stage4_success"]),
            "executed_choice": choice,
            "factual_success": int(factual_success),
            "oracle_success": int(r["oracle_success"]),
            "override": bool(override),
            "prior_local_baseline_failures": base_fail,
            "prior_local_baseline_successes": base_success,
            "prior_local_alternate_failures": alt_fail,
            "memory_rows_after_consolidation": int(len(X)),
            "evictions_this_episode": int(evicted),
            "total_evictions_so_far": int(total_evictions),
            "memory_keep_success": int(np.sum((actions == "KEEP") & (rewards == 1))),
            "memory_keep_failure": int(np.sum((actions == "KEEP") & (rewards == 0))),
            "memory_replan_success": int(np.sum((actions == "REPLAN") & (rewards == 1))),
            "memory_replan_failure": int(np.sum((actions == "REPLAN") & (rewards == 0))),
        })

    return pd.DataFrame(rows)


def main():
    for p in [MEM_MODEL, DEV_DETAIL, STRONG_DP, RULE_FREEZE]:
        if not p.exists():
            raise FileNotFoundError(p)

    freeze = json.loads(RULE_FREEZE.read_text(encoding="utf-8"))
    fr = freeze["frozen_rule"]

    if abs(float(fr["selected_observation_shift"]["offset"]) - BEST3_OFFSET) > 1e-12:
        raise RuntimeError("Stage5A frozen best3_p shift mismatch.")
    if abs(float(fr["continual_override"]["local_radius"]) - LOCAL_RADIUS) > 1e-12:
        raise RuntimeError("Stage5A frozen local radius mismatch.")
    if int(fr["continual_override"]["minimum_prior_verified_failures"]) != MIN_FAILURES:
        raise RuntimeError("Stage5A frozen failure threshold mismatch.")

    mem_model = joblib.load(MEM_MODEL)
    scaler = mem_model["scaler"]

    dev = pd.read_csv(DEV_DETAIL).copy()
    dev = dev[np.isclose(dev["best3_p_offset"].astype(float), BEST3_OFFSET)].copy()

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
        raise RuntimeError("Expected 180 matched Stage5 development episodes.")

    joined["best3_p"] = np.clip(
        pd.to_numeric(joined[raw_map["best3_p"]], errors="raise").astype(float)
        + BEST3_OFFSET,
        0.0,
        1.0,
    )

    for f in FEATURES[1:]:
        joined[f] = pd.to_numeric(joined[raw_map[f]], errors="raise").astype(float)

    joined = joined.reset_index(drop=True)

    print("=" * 124)
    print("STAGE 5B-01: BOUNDED MEMORY CONSOLIDATION — DEVELOPMENT CALIBRATION")
    print("=" * 124)
    print("Stage5A decision rule: FROZEN and unchanged")
    print(f"  best3_p shift:             {BEST3_OFFSET:+.2f}")
    print(f"  local radius:              {LOCAL_RADIUS:.2f}")
    print(f"  verified failures trigger: {MIN_FAILURES}")
    print()
    print("Memory budgets:", MEMORY_BUDGETS)
    print("Strategies:", STRATEGIES)
    print("Development episodes: 180")
    print("Final/new prospective seeds used: NO")
    print()

    all_runs = []

    unbounded = run_policy(joined, scaler, budget=None, strategy="UNBOUNDED")
    all_runs.append(unbounded)

    unbounded_rate = float(unbounded["factual_success"].mean())
    stage4_rate = float(unbounded["stage4_success"].mean())
    oracle_rate = float(unbounded["oracle_success"].mean())

    summary_rows = [{
        "strategy": "UNBOUNDED",
        "memory_budget": np.nan,
        "success_rate": unbounded_rate,
        "stage4_success_rate": stage4_rate,
        "oracle_success_rate": oracle_rate,
        "loss_vs_unbounded_pp": 0.0,
        "gain_vs_stage4_pp": 100 * (unbounded_rate - stage4_rate),
        "n_overrides": int(unbounded["override"].sum()),
        "helpful_vs_stage4": int(
            ((unbounded["factual_success"] == 1) &
             (unbounded["stage4_success"] == 0)).sum()
        ),
        "harmful_vs_stage4": int(
            ((unbounded["factual_success"] == 0) &
             (unbounded["stage4_success"] == 1)).sum()
        ),
        "final_memory_rows": int(unbounded["memory_rows_after_consolidation"].iloc[-1]),
        "total_evictions": 0,
        "qualifies": True,
    }]

    for strategy in STRATEGIES:
        for budget in MEMORY_BUDGETS:
            ep = run_policy(joined, scaler, budget=budget, strategy=strategy)
            all_runs.append(ep)

            rate = float(ep["factual_success"].mean())
            helpful = int(
                ((ep["factual_success"] == 1) &
                 (ep["stage4_success"] == 0)).sum()
            )
            harmful = int(
                ((ep["factual_success"] == 0) &
                 (ep["stage4_success"] == 1)).sum()
            )

            loss_pp = 100 * (unbounded_rate - rate)
            qualifies = bool(
                loss_pp <= MAX_LOSS_VS_UNBOUNDED_PP
                and harmful == 0
                and rate > stage4_rate
            )

            summary_rows.append({
                "strategy": strategy,
                "memory_budget": budget,
                "success_rate": rate,
                "stage4_success_rate": stage4_rate,
                "oracle_success_rate": oracle_rate,
                "loss_vs_unbounded_pp": loss_pp,
                "gain_vs_stage4_pp": 100 * (rate - stage4_rate),
                "n_overrides": int(ep["override"].sum()),
                "helpful_vs_stage4": helpful,
                "harmful_vs_stage4": harmful,
                "final_memory_rows": int(ep["memory_rows_after_consolidation"].iloc[-1]),
                "total_evictions": int(ep["total_evictions_so_far"].iloc[-1]),
                "qualifies": qualifies,
            })

    summary = pd.DataFrame(summary_rows)
    detail = pd.concat(all_runs, ignore_index=True)

    candidates = summary[
        (summary["strategy"] != "UNBOUNDED") &
        (summary["qualifies"] == True)
    ].copy()

    selected = None
    if not candidates.empty:
        candidates["strategy_priority"] = candidates["strategy"].map({
            "STRATIFIED_ACTION_OUTCOME": 0,
            "FIFO": 1,
        })
        candidates = candidates.sort_values(
            ["memory_budget", "success_rate", "strategy_priority"],
            ascending=[True, False, True],
        )
        row = candidates.iloc[0]
        selected = {
            "strategy": str(row["strategy"]),
            "memory_budget": int(row["memory_budget"]),
            "success_rate": float(row["success_rate"]),
            "loss_vs_unbounded_pp": float(row["loss_vs_unbounded_pp"]),
            "gain_vs_stage4_pp": float(row["gain_vs_stage4_pp"]),
            "helpful_vs_stage4": int(row["helpful_vs_stage4"]),
            "harmful_vs_stage4": int(row["harmful_vs_stage4"]),
        }

    manifest = {
        "experiment": "Stage5 5B-01 bounded memory consolidation calibration",
        "status": (
            "SELECTED_BOUNDED_MEMORY_RULE"
            if selected is not None
            else "NO_BOUNDED_MEMORY_RULE_QUALIFIED"
        ),
        "development_only": True,
        "final_or_new_prospective_seeds_used": False,
        "stage5A_rule_changed": False,
        "stage5A_frozen_rule": {
            "best3_p_offset": BEST3_OFFSET,
            "local_radius": LOCAL_RADIUS,
            "minimum_verified_failures": MIN_FAILURES,
        },
        "memory_budget_candidates_frozen_before_evaluation": MEMORY_BUDGETS,
        "strategies_frozen_before_evaluation": STRATEGIES,
        "strategy_definitions": {
            "FIFO": "After verified append, evict oldest records until within budget.",
            "STRATIFIED_ACTION_OUTCOME": (
                "After verified append, while over budget, evict the oldest record "
                "from the currently most represented factual action-outcome stratum "
                "among KEEP-success, KEEP-failure, REPLAN-success, REPLAN-failure."
            ),
        },
        "selection_rule": {
            "max_loss_vs_unbounded_pp": MAX_LOSS_VS_UNBOUNDED_PP,
            "must_have_zero_harmful_changes_vs_stage4": True,
            "must_outperform_stage4": True,
            "choose": (
                "smallest qualifying budget; then highest success; then "
                "STRATIFIED_ACTION_OUTCOME over FIFO"
            ),
        },
        "development_reference": {
            "unbounded_success": unbounded_rate,
            "stage4_success": stage4_rate,
            "oracle_success": oracle_rate,
        },
        "selected_rule": selected,
        "results": summary.to_dict(orient="records"),
        "next_step": (
            "Freeze the selected 5B memory rule and preregister a fresh prospective "
            "5B stream before generating any new test outcomes."
            if selected is not None
            else
            "Do not use prospective seeds. Diagnose why bounded memory loses Stage5A gains."
        ),
    }

    OUT_SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    summary.to_csv(OUT_SUMMARY_CSV, index=False)
    detail.to_csv(OUT_EPISODES, index=False)
    OUT_JSON.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("DEVELOPMENT RESULTS")
    print("-" * 124)
    print(summary.to_string(index=False))
    print()

    if selected is None:
        print("STATUS: NO_BOUNDED_MEMORY_RULE_QUALIFIED")
        print("Do not touch any prospective 5B seeds.")
    else:
        print("SELECTED 5B MEMORY RULE")
        print(f"  strategy:               {selected['strategy']}")
        print(f"  memory budget:          {selected['memory_budget']}")
        print(f"  success:                {selected['success_rate']:.3%}")
        print(f"  loss vs unbounded:      {selected['loss_vs_unbounded_pp']:.2f} pp")
        print(f"  gain vs Stage4:         {selected['gain_vs_stage4_pp']:+.2f} pp")
        print(f"  helpful vs Stage4:      {selected['helpful_vs_stage4']}")
        print(f"  harmful vs Stage4:      {selected['harmful_vs_stage4']}")
        print()
        print("Next: freeze this 5B rule and preregister fresh prospective seeds.")

    print()
    print("Saved:", OUT_SUMMARY_CSV)
    print("Saved:", OUT_EPISODES)
    print("Saved:", OUT_JSON)


if __name__ == "__main__":
    main()
