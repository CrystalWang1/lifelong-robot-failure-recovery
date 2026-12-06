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
STAGE5 = Path(r"C:\robot_research\robot_recovery_stage5_lifelong_recovery")
STAGE6 = Path(r"C:\robot_research\robot_recovery_stage6_open_world_transfer")

SELECTED_CONTEXT = STAGE6 / "config" / "experiment6A02_selected_context_shift.json"
DEV_PAIRED = STAGE6 / "data" / "experiment6A02_dev_paired_with_stage3_gate.csv"

STAGE5_FINAL_EPISODES = STAGE5 / "results" / "experiment5A12_final_continual_episodes.csv"
STAGE5_FINAL_PAIRED = STAGE5 / "data" / "experiment5A12_final_paired_with_stage3_gate.csv"

STAGE4_MODEL = STAGE4 / "models" / "experiment09_frozen_observable_knn5.joblib"
GATE_MODEL = STAGE3 / "models" / "experiment10A_frozen_compact_gate.joblib"

OUT_EPISODES = STAGE6 / "results" / "experiment6A03_transfer_replay_episodes.csv"
OUT_PER_STREAM = STAGE6 / "results" / "experiment6A03_transfer_replay_per_stream.csv"
OUT_CURVE = STAGE6 / "results" / "experiment6A03_transfer_learning_curve.csv"
OUT_TRANSFER_MEMORY = STAGE6 / "data" / "experiment6A03_transferred_stage5_memory100.csv"
OUT_SUMMARY = STAGE6 / "results" / "experiment6A03_transfer_replay_summary.json"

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

BEST3_OFFSET = -0.20
LOCAL_RADIUS = 0.50
MIN_VERIFIED_FAILURES = 3
MEMORY_BUDGET = 100
DEV_SEEDS = [8030027, 8130027, 8230027]

# Frozen selected context from 6A-02.
EXPECTED_CONTEXT = "JAM_FIRST_X3"

# Development-only deterministic stream shuffle offset.
SHUFFLE_OFFSET = 610300

CHECKPOINTS = [10, 25, 50, 75, 100]


def boolish(v) -> bool:
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if pd.isna(v):
        return False
    if isinstance(v, (int, np.integer, float, np.floating)):
        return bool(int(v))
    return str(v).strip().lower() in {"1", "true", "yes", "y"}


def consolidate(memory):
    """Frozen Stage5B STRATIFIED_ACTION_OUTCOME consolidation."""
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
                raise RuntimeError(f"Unexpected memory stratum: {key}")
            strata[key].append(i)

        max_n = max(len(v) for v in strata.values())
        tied = [k for k, v in strata.items() if len(v) == max_n]

        # Among tied largest strata, evict globally oldest record.
        candidates = []
        for k in tied:
            for idx in strata[k]:
                candidates.append((int(memory[idx]["age"]), idx))

        _, evict_idx = min(candidates, key=lambda x: (x[0], x[1]))
        memory.pop(evict_idx)

    return memory


def reconstruct_stage5_transfer_memory():
    ep = pd.read_csv(STAGE5_FINAL_EPISODES)
    paired = pd.read_csv(STAGE5_FINAL_PAIRED)

    required_ep = {
        "episode_index", "seed_set", "seed_base", "seed",
        "stage5_choice", "stage5_success"
    }
    required_pair = {
        "seed_set", "seed_base", "seed",
        *DP_FEATURES.values()
    }

    if not required_ep.issubset(ep.columns):
        raise RuntimeError(
            "Stage5 final episode file missing columns: "
            + str(sorted(required_ep - set(ep.columns)))
        )
    if not required_pair.issubset(paired.columns):
        raise RuntimeError(
            "Stage5 paired file missing columns: "
            + str(sorted(required_pair - set(paired.columns)))
        )

    key = ["seed_set", "seed_base", "seed"]
    pair_small = paired[key + list(DP_FEATURES.values())].drop_duplicates(key)

    m = ep.merge(pair_small, on=key, how="left", validate="one_to_one")
    if len(m) != len(ep):
        raise RuntimeError("Stage5 transfer-memory merge changed row count.")
    if m[list(DP_FEATURES.values())].isna().any().any():
        raise RuntimeError("Missing Stage5 decision features after merge.")

    memory = []
    age = 0

    for _, row in m.sort_values("episode_index").iterrows():
        age += 1
        x = np.array(
            [
                float(row[DP_FEATURES["best3_p"]]),
                float(row[DP_FEATURES["last_action_changed_state"]]),
                float(row[DP_FEATURES["state_change_magnitude"]]),
                float(row[DP_FEATURES["ik_failed"]]),
                float(row[DP_FEATURES["estimated_shift_m_filled"]]),
            ],
            dtype=float,
        )
        x[0] = np.clip(x[0] + BEST3_OFFSET, 0.0, 1.0)

        memory.append(
            {
                "age": age,
                "x": x,
                "decision": str(row["stage5_choice"]),
                "outcome": int(row["stage5_success"]),
                "source": "Stage5A12_FINAL_VERIFIED",
                "source_episode_index": int(row["episode_index"]),
                "source_seed_base": int(row["seed_base"]),
                "source_seed": int(row["seed"]),
            }
        )
        consolidate(memory)

    if len(memory) != MEMORY_BUDGET:
        raise RuntimeError(
            f"Expected transferred bounded memory of {MEMORY_BUDGET}, "
            f"got {len(memory)}"
        )

    return memory


def stage4_predict(model, Xraw, fallback):
    scaler = model["scaler"]
    Xmem = np.asarray(model["X_memory"], dtype=float)
    ymem = np.asarray(model["y_memory"])
    k = int(model["k"])

    Z = scaler.transform(Xraw)
    pred = []

    for i, q in enumerate(Z):
        d = np.sqrt(((Xmem - q) ** 2).sum(axis=1))
        idx = np.argsort(d)[: min(k, len(d))]
        w = 1.0 / np.maximum(d[idx], 1e-9)

        keep_w = float(w[ymem[idx] == "KEEP"].sum())
        replan_w = float(w[ymem[idx] == "REPLAN"].sum())

        if np.isclose(keep_w, replan_w):
            pred.append(str(fallback[i]))
        else:
            pred.append("KEEP" if keep_w > replan_w else "REPLAN")

    return np.asarray(pred, dtype=object)


def local_counts(memory, q_raw, scaler, action):
    if not memory:
        return {
            "n": 0,
            "failures": 0,
            "successes": 0,
            "nearest_distance": math.inf,
        }

    qz = scaler.transform(np.asarray(q_raw, dtype=float).reshape(1, -1))[0]

    rows = [r for r in memory if r["decision"] == action]
    if not rows:
        return {
            "n": 0,
            "failures": 0,
            "successes": 0,
            "nearest_distance": math.inf,
        }

    X = np.vstack([r["x"] for r in rows])
    Z = scaler.transform(X)
    d = np.sqrt(((Z - qz) ** 2).sum(axis=1))

    within = d <= LOCAL_RADIUS
    outcomes = np.asarray([int(r["outcome"]) for r in rows], dtype=int)

    return {
        "n": int(within.sum()),
        "failures": int(((outcomes == 0) & within).sum()),
        "successes": int(((outcomes == 1) & within).sum()),
        "nearest_distance": float(d.min()),
    }


def choose_stage5(memory, q_raw, baseline_choice, scaler):
    alt = "REPLAN" if baseline_choice == "KEEP" else "KEEP"

    b = local_counts(memory, q_raw, scaler, baseline_choice)
    a = local_counts(memory, q_raw, scaler, alt)

    override = (
        b["failures"] >= MIN_VERIFIED_FAILURES
        and b["successes"] == 0
        and a["failures"] < MIN_VERIFIED_FAILURES
    )

    choice = alt if override else baseline_choice
    return choice, override, b, a


def make_shifted_dev_table():
    df = pd.read_csv(DEV_PAIRED)

    if set(df["seed_base"].astype(int).unique()) != set(DEV_SEEDS):
        raise RuntimeError("Unexpected Stage6 development seeds.")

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
    out["stage3_choice"] = stage3_choice
    out["stage4_choice"] = stage4_choice
    out["stage4_success"] = np.where(stage4_choice == "REPLAN", replan, keep)
    out["oracle_success"] = np.maximum(keep, replan)

    return out, stage4_model


def expand_context_stream(df):
    """Deterministically realize JAM_FIRST_X3 as a development replay stream."""
    streams = []

    for seed_base in DEV_SEEDS:
        g = df[df["seed_base"].astype(int) == seed_base].copy()
        expanded = []

        for _, row in g.iterrows():
            reps = 3 if str(row["failure1"]) == "TRANSIENT_ACTUATOR_JAM" else 1
            for rep in range(reps):
                r = row.copy()
                r["context_rep"] = rep + 1
                expanded.append(r)

        s = pd.DataFrame(expanded).reset_index(drop=True)

        rng = np.random.default_rng(int(seed_base) + SHUFFLE_OFFSET)
        order = rng.permutation(len(s))
        s = s.iloc[order].reset_index(drop=True)
        s["stream_episode"] = np.arange(1, len(s) + 1)
        streams.append(s)

    return pd.concat(streams, ignore_index=True)


def copy_memory(memory):
    return [
        {
            **r,
            "x": np.asarray(r["x"], dtype=float).copy(),
        }
        for r in memory
    ]


def run_policy_stream(stream, initial_memory, scaler, policy_name):
    memory = copy_memory(initial_memory)
    next_age = max([int(r["age"]) for r in memory], default=0) + 1

    rows = []

    for _, row in stream.sort_values(["seed_base", "stream_episode"]).iterrows():
        q = np.array([float(row[f]) for f in FEATURES], dtype=float)
        baseline = str(row["stage4_choice"])

        choice, override, b, a = choose_stage5(memory, q, baseline, scaler)

        outcome = (
            int(row["replan_success"])
            if choice == "REPLAN"
            else int(row["keep_success"])
        )

        memory.append({
            "age": next_age,
            "x": q.copy(),
            "decision": choice,
            "outcome": outcome,
            "source": "Stage6A03_VERIFIED",
            "source_episode_index": int(row["stream_episode"]),
            "source_seed_base": int(row["seed_base"]),
            "source_seed": int(row["seed"]),
        })
        next_age += 1
        consolidate(memory)

        rows.append({
            "policy": policy_name,
            "seed_base": int(row["seed_base"]),
            "stream_episode": int(row["stream_episode"]),
            "source_seed": int(row["seed"]),
            "source_trial": int(row["trial"]),
            "context_rep": int(row["context_rep"]),
            "failure1": row["failure1"],
            "failure2": row["failure2"],
            "failure3": row["failure3"],
            "stage4_choice": baseline,
            "stage4_success": int(row["stage4_success"]),
            "executed_choice": choice,
            "success": outcome,
            "oracle_success": int(row["oracle_success"]),
            "override": bool(override),
            "baseline_local_n": b["n"],
            "baseline_local_failures": b["failures"],
            "baseline_local_successes": b["successes"],
            "alternate_local_n": a["n"],
            "alternate_local_failures": a["failures"],
            "alternate_local_successes": a["successes"],
            "memory_rows_after_update": len(memory),
        })

    return pd.DataFrame(rows)


def cumulative_curve(ep):
    rows = []
    for policy in ep["policy"].unique():
        p = ep[ep["policy"] == policy]
        for seed_base in DEV_SEEDS:
            g = p[p["seed_base"] == seed_base].sort_values("stream_episode")
            n = len(g)
            cps = sorted(set([c for c in CHECKPOINTS if c <= n] + [n]))
            for c in cps:
                h = g.head(c)
                rows.append({
                    "policy": policy,
                    "seed_base": seed_base,
                    "episodes_seen": c,
                    "cumulative_success": float(h["success"].mean()),
                    "cumulative_stage4_success": float(h["stage4_success"].mean()),
                    "cumulative_oracle_success": float(h["oracle_success"].mean()),
                    "overrides": int(h["override"].sum()),
                })
    return pd.DataFrame(rows)


def main():
    for p in [
        SELECTED_CONTEXT, DEV_PAIRED, STAGE5_FINAL_EPISODES,
        STAGE5_FINAL_PAIRED, STAGE4_MODEL, GATE_MODEL
    ]:
        if not p.exists():
            raise FileNotFoundError(p)

    selected = json.loads(SELECTED_CONTEXT.read_text(encoding="utf-8"))
    chosen = selected.get("selected_context") or {}

    if chosen.get("context") != EXPECTED_CONTEXT:
        raise RuntimeError(
            f"Expected frozen context {EXPECTED_CONTEXT}; got {chosen.get('context')}"
        )

    transfer_memory = reconstruct_stage5_transfer_memory()

    # Save the exact 100-record prior memory used for transfer.
    mem_rows = []
    for r in transfer_memory:
        mem_rows.append({
            "age": r["age"],
            "best3_p": r["x"][0],
            "last_action_changed_state": r["x"][1],
            "state_change_magnitude": r["x"][2],
            "ik_failed": r["x"][3],
            "estimated_shift_m_filled": r["x"][4],
            "decision": r["decision"],
            "outcome": r["outcome"],
            "source": r["source"],
            "source_episode_index": r["source_episode_index"],
            "source_seed_base": r["source_seed_base"],
            "source_seed": r["source_seed"],
        })
    pd.DataFrame(mem_rows).to_csv(OUT_TRANSFER_MEMORY, index=False)

    base, stage4_model = make_shifted_dev_table()
    stream = expand_context_stream(base)

    scaler = stage4_model["scaler"]

    cold = run_policy_stream(
        stream,
        initial_memory=[],
        scaler=scaler,
        policy_name="COLD_START",
    )

    transfer = run_policy_stream(
        stream,
        initial_memory=transfer_memory,
        scaler=scaler,
        policy_name="TRANSFER_STAGE5_MEMORY100",
    )

    ep = pd.concat([cold, transfer], ignore_index=True)

    per_stream = (
        ep.groupby(["policy", "seed_base"], as_index=False)
        .agg(
            n=("success", "size"),
            success_rate=("success", "mean"),
            stage4_success_rate=("stage4_success", "mean"),
            oracle_success_rate=("oracle_success", "mean"),
            overrides=("override", "sum"),
        )
    )

    curve = cumulative_curve(ep)

    policy_summary = (
        ep.groupby("policy")
        .agg(
            n=("success", "size"),
            success_rate=("success", "mean"),
            stage4_success_rate=("stage4_success", "mean"),
            oracle_success_rate=("oracle_success", "mean"),
            overrides=("override", "sum"),
        )
        .reset_index()
    )

    cold_s = float(
        policy_summary.loc[
            policy_summary["policy"] == "COLD_START", "success_rate"
        ].iloc[0]
    )
    transfer_s = float(
        policy_summary.loc[
            policy_summary["policy"] == "TRANSFER_STAGE5_MEMORY100", "success_rate"
        ].iloc[0]
    )
    stage4_s = float(ep[ep["policy"] == "COLD_START"]["stage4_success"].mean())
    oracle_s = float(ep[ep["policy"] == "COLD_START"]["oracle_success"].mean())

    # Pair on identical replay episodes.
    c = cold.sort_values(["seed_base", "stream_episode"]).reset_index(drop=True)
    t = transfer.sort_values(["seed_base", "stream_episode"]).reset_index(drop=True)

    if not (
        c[["seed_base", "stream_episode"]].equals(
            t[["seed_base", "stream_episode"]]
        )
    ):
        raise RuntimeError("Cold/transfer replay alignment failed.")

    transfer_only = int(((t["success"] == 1) & (c["success"] == 0)).sum())
    cold_only = int(((c["success"] == 1) & (t["success"] == 0)).sum())

    # Exact two-sided binomial McNemar.
    n_disc = transfer_only + cold_only
    if n_disc == 0:
        p_exact = 1.0
    else:
        k = min(transfer_only, cold_only)
        prob = sum(
            math.comb(n_disc, i) for i in range(k + 1)
        ) / (2 ** n_disc)
        p_exact = min(1.0, 2.0 * prob)

    early_rows = []
    for cutoff in [10, 25, 50]:
        for policy in ["COLD_START", "TRANSFER_STAGE5_MEMORY100"]:
            vals = []
            for seed_base in DEV_SEEDS:
                g = ep[
                    (ep["policy"] == policy)
                    & (ep["seed_base"] == seed_base)
                ].sort_values("stream_episode").head(cutoff)
                vals.extend(g["success"].tolist())
            early_rows.append({
                "episodes_per_stream": cutoff,
                "policy": policy,
                "success_rate": float(np.mean(vals)),
                "n": len(vals),
            })

    summary = {
        "experiment": "Stage6 6A-03 prior-memory transfer development replay",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS_STAGE6A03_DEVELOPMENT_TRANSFER_REPLAY",
        "development_only": True,
        "final_stage6_seeds_used": False,
        "selected_context": EXPECTED_CONTEXT,
        "context_realization": (
            "Within each Stage6 development seed-set, JAM-first episodes are "
            "replicated 3x, other episodes 1x, then deterministically shuffled. "
            "This is a development replay diagnostic, not prospective evidence."
        ),
        "frozen_stage5_rule": {
            "best3_p_offset": BEST3_OFFSET,
            "local_radius_standardized": LOCAL_RADIUS,
            "minimum_verified_failures": MIN_VERIFIED_FAILURES,
            "baseline_local_successes_required": 0,
            "alternate_failures_must_be_less_than": MIN_VERIFIED_FAILURES,
            "memory_budget": MEMORY_BUDGET,
            "memory_strategy": "STRATIFIED_ACTION_OUTCOME",
        },
        "transfer_memory": {
            "source": "Stage5A12 final prospective verified executed outcomes",
            "source_episode_file": str(STAGE5_FINAL_EPISODES),
            "source_feature_file": str(STAGE5_FINAL_PAIRED),
            "reconstructed_bounded_memory_rows": len(transfer_memory),
        },
        "results": {
            "stage4_replay_success": stage4_s,
            "cold_start_success": cold_s,
            "transfer_success": transfer_s,
            "oracle_replay_success": oracle_s,
            "transfer_gain_vs_cold_pp": 100.0 * (transfer_s - cold_s),
            "cold_gain_vs_stage4_pp": 100.0 * (cold_s - stage4_s),
            "transfer_gain_vs_stage4_pp": 100.0 * (transfer_s - stage4_s),
            "transfer_gap_to_oracle_pp": 100.0 * (oracle_s - transfer_s),
        },
        "paired_transfer_vs_cold": {
            "transfer_only_success": transfer_only,
            "cold_only_success": cold_only,
            "discordant_pairs": n_disc,
            "mcnemar_exact_two_sided_p": p_exact,
        },
        "early_adaptation": early_rows,
        "interpretation_rule": (
            "Positive transfer requires transferred prior memory to outperform "
            "cold start overall without increasing harmful paired outcomes. "
            "Because 6A-03 is development replay, any transfer mechanism selected "
            "from it must be frozen before prospective Stage6 testing."
        ),
    }

    OUT_EPISODES.parent.mkdir(parents=True, exist_ok=True)
    OUT_EPISODES.write_text(ep.to_csv(index=False), encoding="utf-8")
    OUT_PER_STREAM.write_text(per_stream.to_csv(index=False), encoding="utf-8")
    OUT_CURVE.write_text(curve.to_csv(index=False), encoding="utf-8")
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 126)
    print("STAGE 6A-03: COLD START VS TRANSFERRED PRIOR MEMORY")
    print("=" * 126)
    print("Development only:             YES")
    print("Final Stage6 seeds touched:   NO")
    print(f"Frozen context:               {EXPECTED_CONTEXT}")
    print(f"Transferred prior memory:     {len(transfer_memory)} records")
    print("Stage5 parameters retuned:    NO")
    print()

    print("OVERALL DEVELOPMENT REPLAY")
    print("-" * 126)
    print(f"Frozen Stage4:                {stage4_s:.3%}")
    print(f"Cold-start Stage5:            {cold_s:.3%}")
    print(f"Transferred-memory Stage5:    {transfer_s:.3%}")
    print(f"Oracle:                       {oracle_s:.3%}")
    print(f"Transfer gain vs cold:        {100*(transfer_s-cold_s):+.2f} pp")
    print(f"Transfer gain vs Stage4:      {100*(transfer_s-stage4_s):+.2f} pp")
    print(f"Transfer gap to oracle:       {100*(oracle_s-transfer_s):.2f} pp")
    print()

    print("PAIRED TRANSFER VS COLD")
    print("-" * 126)
    print(f"Transfer-only successes:      {transfer_only}")
    print(f"Cold-only successes:          {cold_only}")
    print(f"Discordant pairs:             {n_disc}")
    print(f"McNemar exact p:              {p_exact:.6g}")
    print()

    print("PER DEVELOPMENT STREAM")
    print("-" * 126)
    print(per_stream.to_string(index=False))
    print()

    print("EARLY ADAPTATION")
    print("-" * 126)
    print(pd.DataFrame(early_rows).to_string(index=False))
    print()

    print("Saved:", OUT_EPISODES)
    print("Saved:", OUT_PER_STREAM)
    print("Saved:", OUT_CURVE)
    print("Saved:", OUT_TRANSFER_MEMORY)
    print("Saved:", OUT_SUMMARY)
    print()
    print("STATUS: PASS_STAGE6A03_DEVELOPMENT_TRANSFER_REPLAY")


if __name__ == "__main__":
    main()
