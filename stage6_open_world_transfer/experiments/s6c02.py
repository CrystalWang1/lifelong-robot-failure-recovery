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

SELECTED = STAGE6 / "config" / "experiment6C01_selected_source_target_pair.json"
PAIRED = STAGE6 / "data" / "experiment6B02_fresh_dev_paired.csv"
STAGE4_MODEL = STAGE4 / "models" / "experiment09_frozen_observable_knn5.joblib"
GATE_MODEL = STAGE3 / "models" / "experiment10A_frozen_compact_gate.joblib"

OUT_SOURCE = STAGE6 / "results" / "experiment6C02_source_learning_episodes.csv"
OUT_TARGET = STAGE6 / "results" / "experiment6C02_target_transfer_episodes.csv"
OUT_CURVE = STAGE6 / "results" / "experiment6C02_target_adaptation_curve.csv"
OUT_SUM = STAGE6 / "results" / "experiment6C02_cross_composition_transfer_summary.json"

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

CHECKPOINTS = [1, 3, 5, 10, 20, 30, 40, 50]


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
                raise RuntimeError(f"Unexpected memory stratum: {key}")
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


def copy_memory(memory):
    return [
        {
            "age": int(r["age"]),
            "x": np.asarray(r["x"], dtype=float).copy(),
            "decision": str(r["decision"]),
            "outcome": int(r["outcome"]),
            "source": str(r["source"]),
        }
        for r in memory
    ]


def local_counts(memory, q_raw, scaler, action):
    rows = [r for r in memory if r["decision"] == action]

    if not rows:
        return {
            "n": 0,
            "failures": 0,
            "successes": 0,
            "source_failures": 0,
            "target_failures": 0,
            "source_successes": 0,
            "target_successes": 0,
        }

    X = np.vstack([r["x"] for r in rows])
    Z = scaler.transform(X)
    qz = scaler.transform(q_raw.reshape(1, -1))[0]
    d = np.sqrt(((Z - qz) ** 2).sum(axis=1))
    within = d <= LOCAL_RADIUS

    out = {
        "n": int(within.sum()),
        "failures": 0,
        "successes": 0,
        "source_failures": 0,
        "target_failures": 0,
        "source_successes": 0,
        "target_successes": 0,
    }

    for use, r in zip(within, rows):
        if not use:
            continue

        source = r["source"]
        outcome = int(r["outcome"])

        if outcome == 0:
            out["failures"] += 1
            if source == "SOURCE_6C":
                out["source_failures"] += 1
            elif source == "TARGET_6C":
                out["target_failures"] += 1
        else:
            out["successes"] += 1
            if source == "SOURCE_6C":
                out["source_successes"] += 1
            elif source == "TARGET_6C":
                out["target_successes"] += 1

    return out


def stage5_choice(memory, q, scaler, baseline):
    alt = "REPLAN" if baseline == "KEEP" else "KEEP"

    b = local_counts(memory, q, scaler, baseline)
    a = local_counts(memory, q, scaler, alt)

    override = (
        b["failures"] >= MIN_VERIFIED_FAILURES
        and b["successes"] == 0
        and a["failures"] < MIN_VERIFIED_FAILURES
    )

    return (alt if override else baseline), override, b, a


def prepare_data():
    df = pd.read_csv(PAIRED)

    Xraw = np.column_stack([
        pd.to_numeric(df[DP_FEATURES[f]], errors="raise").astype(float).to_numpy()
        for f in FEATURES
    ])
    Xraw[:, 0] = np.clip(Xraw[:, 0] + BEST3_OFFSET, 0.0, 1.0)

    keep = pd.to_numeric(df["15J_success"], errors="raise").astype(int).to_numpy()
    replan = pd.to_numeric(df["15K_v2_success"], errors="raise").astype(int).to_numpy()

    gate = joblib.load(GATE_MODEL)
    gdf = pd.DataFrame({
        "dp_local_best3_p": Xraw[:, 0],
        "dp_local_s2_last_action_changed_state": Xraw[:, 1],
        "dp_local_s2_state_change_magnitude": Xraw[:, 2],
        "dp_local_s2_ik_failed": Xraw[:, 3],
        "dp_local_s2_estimated_shift_m_filled": Xraw[:, 4],
    })[list(gate["features"])]

    p = gate["pipeline"].predict_proba(gdf)[:, 1]
    s3 = np.where(
        p >= float(gate["decision_threshold"]),
        "REPLAN",
        "KEEP",
    )

    s4model = joblib.load(STAGE4_MODEL)
    s4 = stage4_predict(s4model, Xraw, s3)

    work = df[
        [
            "seed_set", "seed_base", "seed", "trial",
            "failure1", "failure2", "failure3"
        ]
    ].copy()

    for j, f in enumerate(FEATURES):
        work[f] = Xraw[:, j]

    work["keep_success"] = keep
    work["replan_success"] = replan
    work["stage4_choice"] = s4
    work["stage4_success"] = np.where(s4 == "REPLAN", replan, keep)
    work["oracle_success"] = np.maximum(keep, replan)
    work["composition"] = (
        work["failure1"].astype(str)
        + " -> "
        + work["failure2"].astype(str)
        + " -> "
        + work["failure3"].astype(str)
    )

    return work, s4model["scaler"]


def learn_source(source_df, scaler):
    memory = []
    age = 0
    rows = []

    # Deterministic order exactly as generated: seed_set then trial.
    source_df = source_df.sort_values(
        ["seed_set", "trial", "seed"]
    ).reset_index(drop=True)

    for i, r in source_df.iterrows():
        q = np.array([float(r[f]) for f in FEATURES], dtype=float)
        baseline = str(r["stage4_choice"])

        choice, override, b, a = stage5_choice(
            memory, q, scaler, baseline
        )

        success = int(
            r["replan_success"] if choice == "REPLAN" else r["keep_success"]
        )

        age += 1
        memory.append({
            "age": age,
            "x": q.copy(),
            "decision": choice,
            "outcome": success,
            "source": "SOURCE_6C",
        })
        consolidate(memory)

        rows.append({
            "source_exposure": i + 1,
            "seed_set": int(r["seed_set"]),
            "seed_base": int(r["seed_base"]),
            "trial": int(r["trial"]),
            "stage4_choice": baseline,
            "executed_choice": choice,
            "success": success,
            "oracle_success": int(r["oracle_success"]),
            "override": bool(override),
            "memory_rows": len(memory),
        })

    return pd.DataFrame(rows), memory


def run_target(target_df, scaler, initial_memory, policy):
    memory = copy_memory(initial_memory)
    age = max([int(r["age"]) for r in memory], default=0)
    rows = []

    target_df = target_df.sort_values(
        ["seed_set", "trial", "seed"]
    ).reset_index(drop=True)

    for i, r in target_df.iterrows():
        q = np.array([float(r[f]) for f in FEATURES], dtype=float)
        baseline = str(r["stage4_choice"])

        choice, override, b, a = stage5_choice(
            memory, q, scaler, baseline
        )

        success = int(
            r["replan_success"] if choice == "REPLAN" else r["keep_success"]
        )

        age += 1
        memory.append({
            "age": age,
            "x": q.copy(),
            "decision": choice,
            "outcome": success,
            "source": "TARGET_6C",
        })
        consolidate(memory)

        rows.append({
            "policy": policy,
            "target_exposure": i + 1,
            "seed_set": int(r["seed_set"]),
            "seed_base": int(r["seed_base"]),
            "trial": int(r["trial"]),
            "stage4_choice": baseline,
            "stage4_success": int(r["stage4_success"]),
            "executed_choice": choice,
            "success": success,
            "oracle_success": int(r["oracle_success"]),
            "override": bool(override),
            "baseline_local_n": b["n"],
            "baseline_local_failures": b["failures"],
            "baseline_local_successes": b["successes"],
            "baseline_source_failures": b["source_failures"],
            "baseline_target_failures": b["target_failures"],
            "baseline_source_successes": b["source_successes"],
            "baseline_target_successes": b["target_successes"],
            "alternate_local_failures": a["failures"],
            "alternate_local_successes": a["successes"],
            "memory_rows": len(memory),
        })

    return pd.DataFrame(rows)


def paired_exact(a, b):
    key = ["target_exposure"]
    aa = a.sort_values(key).reset_index(drop=True)
    bb = b.sort_values(key).reset_index(drop=True)

    if not aa[key].equals(bb[key]):
        raise RuntimeError("Target policies not aligned.")

    b_only = int(((bb["success"] == 1) & (aa["success"] == 0)).sum())
    a_only = int(((aa["success"] == 1) & (bb["success"] == 0)).sum())
    n = a_only + b_only

    if n == 0:
        p = 1.0
    else:
        k = min(a_only, b_only)
        p = min(
            1.0,
            2.0 * sum(math.comb(n, i) for i in range(k + 1))
            / (2 ** n)
        )

    return {
        "cold_only_success": a_only,
        "transfer_only_success": b_only,
        "discordant_pairs": n,
        "mcnemar_exact_two_sided_p": p,
    }


def curve(cold, transfer):
    rows = []

    for c in CHECKPOINTS:
        if c > len(cold):
            continue

        cg = cold.head(c)
        tg = transfer.head(c)

        rows.append({
            "target_exposures_seen": c,
            "stage4_cumulative_success": float(
                cg["stage4_success"].mean()
            ),
            "cold_cumulative_success": float(
                cg["success"].mean()
            ),
            "transfer_cumulative_success": float(
                tg["success"].mean()
            ),
            "oracle_cumulative_success": float(
                cg["oracle_success"].mean()
            ),
            "cold_overrides": int(cg["override"].sum()),
            "transfer_overrides": int(tg["override"].sum()),
            "transfer_minus_cold_pp": 100.0 * float(
                tg["success"].mean() - cg["success"].mean()
            ),
        })

    return pd.DataFrame(rows)


def main():
    for p in [SELECTED, PAIRED, STAGE4_MODEL, GATE_MODEL]:
        if not p.exists():
            raise FileNotFoundError(p)

    selected = json.loads(SELECTED.read_text(encoding="utf-8"))
    if selected.get("status") != "SELECTED_STAGE6C_SOURCE_TARGET_PAIR":
        raise RuntimeError("6C01 did not select a source-target pair.")

    pair = selected["selected_pair"]
    source_name = str(pair["source_composition"])
    target_name = str(pair["target_composition"])

    work, scaler = prepare_data()

    source_df = work[work["composition"] == source_name].copy()
    target_df = work[work["composition"] == target_name].copy()

    if len(source_df) < 30 or len(target_df) < 30:
        raise RuntimeError(
            f"Insufficient source/target support: {len(source_df)}/{len(target_df)}"
        )

    source_ep, source_memory = learn_source(source_df, scaler)

    cold = run_target(
        target_df,
        scaler,
        initial_memory=[],
        policy="COLD_START_TARGET",
    )

    transfer = run_target(
        target_df,
        scaler,
        initial_memory=source_memory,
        policy="SOURCE_MEMORY_TRANSFER",
    )

    paired = paired_exact(cold, transfer)
    lc = curve(cold, transfer)

    source_success = float(source_ep["success"].mean())
    cold_success = float(cold["success"].mean())
    transfer_success = float(transfer["success"].mean())
    stage4_success = float(cold["stage4_success"].mean())
    oracle_success = float(cold["oracle_success"].mean())

    summary = {
        "experiment": "Stage6 6C-02 cross-composition transfer and adaptation",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "development_only": True,
        "final_stage6_seeds_used": False,
        "source_composition": source_name,
        "target_composition": target_name,
        "source_target_relationship": {
            "same_failure_families": True,
            "same_first_failure": bool(pair["same_first_failure"]),
            "source_dominant_action": str(pair["source_dominant_action"]),
            "target_dominant_action": str(pair["target_dominant_action"]),
            "opposite_dominant_action": bool(
                pair["opposite_dominant_action"]
            ),
        },
        "source_learning": {
            "n": int(len(source_ep)),
            "success": source_success,
            "memory_rows_at_switch": int(len(source_memory)),
        },
        "target_results": {
            "n": int(len(target_df)),
            "stage4_success": stage4_success,
            "cold_start_success": cold_success,
            "source_memory_transfer_success": transfer_success,
            "oracle_success": oracle_success,
            "transfer_minus_cold_pp": 100.0 * (
                transfer_success - cold_success
            ),
            "cold_gain_vs_stage4_pp": 100.0 * (
                cold_success - stage4_success
            ),
            "transfer_gain_vs_stage4_pp": 100.0 * (
                transfer_success - stage4_success
            ),
        },
        "paired_transfer_vs_cold": paired,
        "adaptation_curve": lc.to_dict(orient="records"),
        "interpretation_rule": (
            "Positive transfer requires source-memory initialization to improve "
            "early and/or overall target adaptation without increasing harmful "
            "paired outcomes. Negative transfer is supported if source-memory "
            "initialization delays adaptation or reduces target success versus "
            "cold start."
        ),
        "status": "PASS_STAGE6C02_CROSS_COMPOSITION_TRANSFER_TEST",
    }

    OUT_SOURCE.parent.mkdir(parents=True, exist_ok=True)
    source_ep.to_csv(OUT_SOURCE, index=False)
    pd.concat([cold, transfer], ignore_index=True).to_csv(
        OUT_TARGET, index=False
    )
    lc.to_csv(OUT_CURVE, index=False)
    OUT_SUM.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 126)
    print("STAGE 6C-02: CROSS-COMPOSITION TRANSFER AND ADAPTATION")
    print("=" * 126)
    print("Development only:             YES")
    print("Final Stage6 seeds touched:   NO")
    print()
    print("SOURCE")
    print(" ", source_name)
    print("TARGET")
    print(" ", target_name)
    print()
    print(f"Source dominant action:       {pair['source_dominant_action']}")
    print(f"Target dominant action:       {pair['target_dominant_action']}")
    print(f"Same first failure:           {pair['same_first_failure']}")
    print(f"Opposite dominant action:     {pair['opposite_dominant_action']}")
    print()

    print("SOURCE LEARNING")
    print("-" * 126)
    print(f"Source episodes:              {len(source_ep)}")
    print(f"Source continual success:     {source_success:.3%}")
    print(f"Memory rows at switch:        {len(source_memory)}")
    print()

    print("TARGET ADAPTATION")
    print("-" * 126)
    print(f"Frozen Stage4:                {stage4_success:.3%}")
    print(f"Cold-start Stage5:            {cold_success:.3%}")
    print(f"Source-memory transfer:       {transfer_success:.3%}")
    print(f"Oracle:                       {oracle_success:.3%}")
    print(
        f"Transfer minus cold:          "
        f"{100*(transfer_success-cold_success):+.2f} pp"
    )
    print()

    print("PAIRED TRANSFER VS COLD")
    print("-" * 126)
    print(f"Cold-only successes:          {paired['cold_only_success']}")
    print(f"Transfer-only successes:      {paired['transfer_only_success']}")
    print(f"Discordant pairs:             {paired['discordant_pairs']}")
    print(
        f"McNemar exact p:              "
        f"{paired['mcnemar_exact_two_sided_p']:.6g}"
    )
    print()

    print("TARGET ADAPTATION CURVE")
    print("-" * 126)
    print(lc.to_string(index=False))
    print()

    print("Saved:", OUT_SOURCE)
    print("Saved:", OUT_TARGET)
    print("Saved:", OUT_CURVE)
    print("Saved:", OUT_SUM)
    print()
    print("STATUS: PASS_STAGE6C02_CROSS_COMPOSITION_TRANSFER_TEST")


if __name__ == "__main__":
    main()
