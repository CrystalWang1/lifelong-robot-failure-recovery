from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

STAGE3 = Path(r"C:\robot_research\robot_recovery_stage3_selective_replanning")
STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")
STAGE6 = Path(r"C:\robot_research\robot_recovery_stage6_open_world_transfer")

DEV_PAIRED = STAGE6 / "data" / "experiment6A02_dev_paired_with_stage3_gate.csv"
TRANSFER_MEM = STAGE6 / "data" / "experiment6A03_transferred_stage5_memory100.csv"
SELECTED = STAGE6 / "config" / "experiment6A02_selected_context_shift.json"

STAGE4_MODEL = STAGE4 / "models" / "experiment09_frozen_observable_knn5.joblib"
GATE_MODEL = STAGE3 / "models" / "experiment10A_frozen_compact_gate.joblib"

OUT_EP = STAGE6 / "results" / "experiment6A06_executable_safe_transfer_episodes.csv"
OUT_SUM = STAGE6 / "results" / "experiment6A06_executable_safe_transfer_summary.json"
OUT_FREEZE = STAGE6 / "config" / "experiment6A06_safe_transfer_rule_freeze.json"

DEV_SEEDS = [8030027, 8130027, 8230027]
EXPECTED_CONTEXT = "JAM_FIRST_X3"
SHUFFLE_OFFSET = 610300

BEST3_OFFSET = -0.20
LOCAL_RADIUS = 0.50
MIN_VERIFIED_FAILURES = 3
MEMORY_BUDGET = 100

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


def consolidate(memory):
    while len(memory) > MEMORY_BUDGET:
        strata = {
            ("KEEP", 1): [],
            ("KEEP", 0): [],
            ("REPLAN", 1): [],
            ("REPLAN", 0): [],
        }

        for i, r in enumerate(memory):
            key = (str(r["decision"]), int(r["outcome"]))
            if key not in strata:
                raise RuntimeError(f"Unexpected stratum: {key}")
            strata[key].append(i)

        max_n = max(len(v) for v in strata.values())
        tied = [k for k, v in strata.items() if len(v) == max_n]

        candidates = []
        for k in tied:
            for idx in strata[k]:
                candidates.append((int(memory[idx]["age"]), idx))

        _, evict_idx = min(candidates, key=lambda x: (x[0], x[1]))
        memory.pop(evict_idx)

    return memory


def load_prior_memory():
    df = pd.read_csv(TRANSFER_MEM)
    rows = []

    for _, r in df.iterrows():
        x = np.array([float(r[f]) for f in FEATURES], dtype=float)
        rows.append({
            "age": int(r["age"]),
            "x": x,
            "decision": str(r["decision"]),
            "outcome": int(r["outcome"]),
            "source": "PRIOR_STAGE5",
        })

    if len(rows) != MEMORY_BUDGET:
        raise RuntimeError(
            f"Expected {MEMORY_BUDGET} prior records, got {len(rows)}"
        )

    return rows


def stage4_predict(model, Xraw, fallback):
    scaler = model["scaler"]
    Xmem = np.asarray(model["X_memory"], dtype=float)
    ymem = np.asarray(model["y_memory"])
    k = int(model["k"])

    Z = scaler.transform(Xraw)
    pred = []

    for i, q in enumerate(Z):
        d = np.sqrt(((Xmem - q) ** 2).sum(axis=1))
        idx = np.argsort(d)[:min(k, len(d))]
        w = 1.0 / np.maximum(d[idx], 1e-9)

        keep_w = float(w[ymem[idx] == "KEEP"].sum())
        replan_w = float(w[ymem[idx] == "REPLAN"].sum())

        if np.isclose(keep_w, replan_w):
            pred.append(str(fallback[i]))
        else:
            pred.append("KEEP" if keep_w > replan_w else "REPLAN")

    return np.asarray(pred, dtype=object)


def make_base():
    df = pd.read_csv(DEV_PAIRED)

    Xraw = np.column_stack([
        pd.to_numeric(df[DP_FEATURES[f]], errors="raise").astype(float).to_numpy()
        for f in FEATURES
    ])
    Xraw[:, 0] = np.clip(Xraw[:, 0] + BEST3_OFFSET, 0.0, 1.0)

    keep = pd.to_numeric(df["15J_success"], errors="raise").astype(int).to_numpy()
    replan = pd.to_numeric(df["15K_v2_success"], errors="raise").astype(int).to_numpy()

    gate = joblib.load(GATE_MODEL)
    gate_df = pd.DataFrame({
        "dp_local_best3_p": Xraw[:, 0],
        "dp_local_s2_last_action_changed_state": Xraw[:, 1],
        "dp_local_s2_state_change_magnitude": Xraw[:, 2],
        "dp_local_s2_ik_failed": Xraw[:, 3],
        "dp_local_s2_estimated_shift_m_filled": Xraw[:, 4],
    })[list(gate["features"])]

    prob = gate["pipeline"].predict_proba(gate_df)[:, 1]
    stage3_choice = np.where(
        prob >= float(gate["decision_threshold"]),
        "REPLAN",
        "KEEP",
    )

    stage4_model = joblib.load(STAGE4_MODEL)
    stage4_choice = stage4_predict(stage4_model, Xraw, stage3_choice)

    out = df[
        ["seed_set", "seed_base", "seed", "trial", "failure1", "failure2", "failure3"]
    ].copy()

    for j, f in enumerate(FEATURES):
        out[f] = Xraw[:, j]

    out["keep_success"] = keep
    out["replan_success"] = replan
    out["stage4_choice"] = stage4_choice
    out["stage4_success"] = np.where(stage4_choice == "REPLAN", replan, keep)
    out["oracle_success"] = np.maximum(keep, replan)

    return out, stage4_model["scaler"]


def expand_stream(df):
    streams = []

    for seed_base in DEV_SEEDS:
        g = df[df["seed_base"].astype(int) == seed_base].copy()
        rows = []

        for _, r in g.iterrows():
            reps = 3 if str(r["failure1"]) == "TRANSIENT_ACTUATOR_JAM" else 1
            for rep in range(reps):
                rr = r.copy()
                rr["context_rep"] = rep + 1
                rows.append(rr)

        s = pd.DataFrame(rows).reset_index(drop=True)
        rng = np.random.default_rng(int(seed_base) + SHUFFLE_OFFSET)
        s = s.iloc[rng.permutation(len(s))].reset_index(drop=True)
        s["stream_episode"] = np.arange(1, len(s) + 1)
        streams.append(s)

    return pd.concat(streams, ignore_index=True)


def local_stats(memory, q_raw, scaler, action):
    rows = [r for r in memory if r["decision"] == action]

    if not rows:
        return {
            "all_failures": 0,
            "current_failures": 0,
            "prior_failures": 0,
            "all_successes": 0,
            "current_successes": 0,
            "prior_successes": 0,
            "local_n": 0,
        }

    X = np.vstack([r["x"] for r in rows])
    Z = scaler.transform(X)
    qz = scaler.transform(q_raw.reshape(1, -1))[0]
    d = np.sqrt(((Z - qz) ** 2).sum(axis=1))
    within = d <= LOCAL_RADIUS

    vals = {
        "all_failures": 0,
        "current_failures": 0,
        "prior_failures": 0,
        "all_successes": 0,
        "current_successes": 0,
        "prior_successes": 0,
        "local_n": int(within.sum()),
    }

    for keep, r in zip(within, rows):
        if not keep:
            continue

        prior = r["source"] == "PRIOR_STAGE5"
        outcome = int(r["outcome"])

        if outcome == 0:
            vals["all_failures"] += 1
            if prior:
                vals["prior_failures"] += 1
            else:
                vals["current_failures"] += 1
        else:
            vals["all_successes"] += 1
            if prior:
                vals["prior_successes"] += 1
            else:
                vals["current_successes"] += 1

    return vals


def run_policy(stream, scaler, prior_memory, mode):
    memory = []

    if mode in ("DIRECT_TRANSFER", "SAFE_TRANSFER"):
        memory = [
            {
                "age": int(r["age"]),
                "x": r["x"].copy(),
                "decision": r["decision"],
                "outcome": int(r["outcome"]),
                "source": r["source"],
            }
            for r in prior_memory
        ]

    next_age = max([r["age"] for r in memory], default=0) + 1
    out = []

    for _, r in stream.sort_values(["seed_base", "stream_episode"]).iterrows():
        q = np.array([float(r[f]) for f in FEATURES], dtype=float)

        baseline = str(r["stage4_choice"])
        alt = "REPLAN" if baseline == "KEEP" else "KEEP"

        b = local_stats(memory, q, scaler, baseline)
        a = local_stats(memory, q, scaler, alt)

        if mode == "SAFE_TRANSFER":
            # Stage6 source-gating rule:
            # transferred failures cannot satisfy the >=3 trigger.
            baseline_failures_for_trigger = b["current_failures"]
            alternate_failures_for_trigger = a["current_failures"]

            # Prior successes remain usable because they can only suppress
            # an override, not create one.
            baseline_successes_for_trigger = b["all_successes"]
        else:
            baseline_failures_for_trigger = b["all_failures"]
            alternate_failures_for_trigger = a["all_failures"]
            baseline_successes_for_trigger = b["all_successes"]

        override = (
            baseline_failures_for_trigger >= MIN_VERIFIED_FAILURES
            and baseline_successes_for_trigger == 0
            and alternate_failures_for_trigger < MIN_VERIFIED_FAILURES
        )

        choice = alt if override else baseline

        success = int(
            r["replan_success"] if choice == "REPLAN" else r["keep_success"]
        )

        memory.append({
            "age": next_age,
            "x": q.copy(),
            "decision": choice,
            "outcome": success,
            "source": "CURRENT_STAGE6",
        })
        next_age += 1
        consolidate(memory)

        out.append({
            "policy": mode,
            "seed_base": int(r["seed_base"]),
            "stream_episode": int(r["stream_episode"]),
            "failure1": r["failure1"],
            "failure2": r["failure2"],
            "failure3": r["failure3"],
            "stage4_choice": baseline,
            "stage4_success": int(r["stage4_success"]),
            "executed_choice": choice,
            "success": success,
            "oracle_success": int(r["oracle_success"]),
            "override": bool(override),
            "baseline_failures_for_trigger": int(baseline_failures_for_trigger),
            "baseline_all_failures": int(b["all_failures"]),
            "baseline_current_failures": int(b["current_failures"]),
            "baseline_prior_failures": int(b["prior_failures"]),
            "baseline_all_successes": int(b["all_successes"]),
            "alternate_failures_for_trigger": int(alternate_failures_for_trigger),
            "alternate_all_failures": int(a["all_failures"]),
            "alternate_current_failures": int(a["current_failures"]),
            "alternate_prior_failures": int(a["prior_failures"]),
            "memory_rows_after_update": len(memory),
        })

    return pd.DataFrame(out)


def paired_stats(a, b):
    key = ["seed_base", "stream_episode"]
    aa = a.sort_values(key).reset_index(drop=True)
    bb = b.sort_values(key).reset_index(drop=True)

    if not aa[key].equals(bb[key]):
        raise RuntimeError("Paired alignment failed.")

    b_only = int(((bb["success"] == 1) & (aa["success"] == 0)).sum())
    a_only = int(((aa["success"] == 1) & (bb["success"] == 0)).sum())

    n = a_only + b_only
    if n == 0:
        p = 1.0
    else:
        k = min(a_only, b_only)
        p = min(
            1.0,
            2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
        )

    return {
        "a_only_success": a_only,
        "b_only_success": b_only,
        "discordant_pairs": n,
        "mcnemar_exact_two_sided_p": p,
    }


def main():
    for p in [DEV_PAIRED, TRANSFER_MEM, SELECTED, STAGE4_MODEL, GATE_MODEL]:
        if not p.exists():
            raise FileNotFoundError(p)

    selected = json.loads(SELECTED.read_text(encoding="utf-8"))
    chosen = selected.get("selected_context") or {}

    if chosen.get("context") != EXPECTED_CONTEXT:
        raise RuntimeError(
            f"Expected {EXPECTED_CONTEXT}, got {chosen.get('context')}"
        )

    base, scaler = make_base()
    stream = expand_stream(base)
    prior = load_prior_memory()

    cold = run_policy(stream, scaler, prior, "COLD_START")
    direct = run_policy(stream, scaler, prior, "DIRECT_TRANSFER")
    safe = run_policy(stream, scaler, prior, "SAFE_TRANSFER")

    all_ep = pd.concat([cold, direct, safe], ignore_index=True)

    rows = []
    for policy, g in all_ep.groupby("policy"):
        rows.append({
            "policy": policy,
            "n": len(g),
            "success_rate": float(g["success"].mean()),
            "stage4_success_rate": float(g["stage4_success"].mean()),
            "oracle_success_rate": float(g["oracle_success"].mean()),
            "overrides": int(g["override"].sum()),
        })

    results = pd.DataFrame(rows)

    cold_rate = float(cold["success"].mean())
    direct_rate = float(direct["success"].mean())
    safe_rate = float(safe["success"].mean())

    pair_safe_cold = paired_stats(cold, safe)
    pair_direct_cold = paired_stats(cold, direct)

    safe_harms = pair_safe_cold["a_only_success"]
    safe_wins = pair_safe_cold["b_only_success"]

    qualifies = bool(
        safe_rate >= cold_rate
        and safe_harms == 0
    )

    summary = {
        "experiment": "Stage6 6A-06 executable source-aware safe transfer",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "development_only": True,
        "final_stage6_seeds_used": False,
        "selected_context": EXPECTED_CONTEXT,
        "status": (
            "PASS_STAGE6A06_SAFE_TRANSFER_RULE_FREEZE"
            if qualifies
            else "SAFE_TRANSFER_RULE_DID_NOT_QUALIFY"
        ),
        "frozen_stage5_parameters_unchanged": {
            "best3_p_offset": BEST3_OFFSET,
            "local_radius_standardized": LOCAL_RADIUS,
            "minimum_verified_failures": MIN_VERIFIED_FAILURES,
            "memory_budget": MEMORY_BUDGET,
        },
        "new_stage6_transfer_rule": {
            "name": "SOURCE_GATED_PRIOR_FAILURES",
            "rule": (
                "Prior Stage5 failures remain stored but do not count toward "
                "the >=3 local verified-failure override trigger. Only verified "
                "failures observed in the current Stage6 context count toward "
                "that trigger. Prior successes remain usable as conservative "
                "evidence that suppresses unsupported overrides."
            ),
        },
        "results": results.to_dict(orient="records"),
        "paired_safe_vs_cold": pair_safe_cold,
        "paired_direct_vs_cold": pair_direct_cold,
        "selection_criterion": (
            "Safe transfer must have success >= cold start and zero harmful "
            "paired outcomes versus cold start."
        ),
        "safe_transfer_qualifies": qualifies,
    }

    freeze = {
        "experiment": "Stage6 6A-06 transfer rule freeze",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": (
            "STAGE6_SAFE_TRANSFER_RULE_FROZEN"
            if qualifies
            else "NO_STAGE6_SAFE_TRANSFER_RULE_FROZEN"
        ),
        "selected_context": EXPECTED_CONTEXT,
        "selected_rule": (
            "SOURCE_GATED_PRIOR_FAILURES"
            if qualifies
            else "COLD_START_NO_PRIOR_MEMORY"
        ),
        "rule_definition": summary["new_stage6_transfer_rule"]["rule"],
        "stage5_parameters_retuned": False,
        "final_stage6_seeds_used": False,
        "no_more_development_tuning_after_freeze": bool(qualifies),
    }

    OUT_EP.parent.mkdir(parents=True, exist_ok=True)
    OUT_FREEZE.parent.mkdir(parents=True, exist_ok=True)

    all_ep.to_csv(OUT_EP, index=False)
    OUT_SUM.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    OUT_FREEZE.write_text(json.dumps(freeze, indent=2), encoding="utf-8")

    print("=" * 126)
    print("STAGE 6A-06: EXECUTABLE SOURCE-AWARE SAFE TRANSFER")
    print("=" * 126)
    print("Development only:             YES")
    print("Final Stage6 seeds touched:   NO")
    print("Stage5 parameters retuned:    NO")
    print(f"Frozen context:               {EXPECTED_CONTEXT}")
    print()
    print(results.to_string(index=False))
    print()

    print("PAIRED SAFE TRANSFER VS COLD START")
    print("-" * 126)
    print(f"Safe-only successes:          {safe_wins}")
    print(f"Cold-only successes:          {safe_harms}")
    print(f"Discordant pairs:             {pair_safe_cold['discordant_pairs']}")
    print(f"McNemar exact p:              {pair_safe_cold['mcnemar_exact_two_sided_p']:.6g}")
    print()

    print("PAIRED DIRECT TRANSFER VS COLD START")
    print("-" * 126)
    print(f"Direct-only successes:        {pair_direct_cold['b_only_success']}")
    print(f"Cold-only successes:          {pair_direct_cold['a_only_success']}")
    print()

    print(f"SAFE TRANSFER QUALIFIES:      {qualifies}")
    print(
        "FROZEN RULE:                 "
        + ("SOURCE_GATED_PRIOR_FAILURES" if qualifies else "NONE")
    )
    print()
    print("Saved:", OUT_EP)
    print("Saved:", OUT_SUM)
    print("Saved:", OUT_FREEZE)
    print()
    print(
        "STATUS: "
        + (
            "PASS_STAGE6A06_SAFE_TRANSFER_RULE_FREEZE"
            if qualifies
            else "SAFE_TRANSFER_RULE_DID_NOT_QUALIFY"
        )
    )


if __name__ == "__main__":
    main()
