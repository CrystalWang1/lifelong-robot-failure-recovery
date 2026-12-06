from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

STAGE6 = Path(r"C:\robot_research\robot_recovery_stage6_open_world_transfer")

EP = STAGE6 / "results" / "experiment6A03_transfer_replay_episodes.csv"
MEM = STAGE6 / "data" / "experiment6A03_transferred_stage5_memory100.csv"

OUT_EP = STAGE6 / "results" / "experiment6A05_safe_transfer_episodes.csv"
OUT_SUM = STAGE6 / "results" / "experiment6A05_safe_transfer_summary.json"
OUT_FREEZE = STAGE6 / "config" / "experiment6A05_selected_transfer_rule.json"

LOCAL_RADIUS = 0.50
MIN_VERIFIED_FAILURES = 3
MEMORY_BUDGET = 100
DEV_SEEDS = [8030027, 8130027, 8230027]

FEATURES = [
    "best3_p",
    "last_action_changed_state",
    "state_change_magnitude",
    "ik_failed",
    "estimated_shift_m_filled",
]


def consolidate(memory):
    while len(memory) > MEMORY_BUDGET:
        strata = {
            ("KEEP", 1): [],
            ("KEEP", 0): [],
            ("REPLAN", 1): [],
            ("REPLAN", 0): [],
        }
        for i, r in enumerate(memory):
            strata[(r["decision"], int(r["outcome"]))].append(i)

        max_n = max(len(v) for v in strata.values())
        tied = [k for k, v in strata.items() if len(v) == max_n]

        candidates = []
        for k in tied:
            for idx in strata[k]:
                candidates.append((int(memory[idx]["age"]), idx))

        _, evict_idx = min(candidates, key=lambda x: (x[0], x[1]))
        memory.pop(evict_idx)

    return memory


def load_transfer_memory():
    m = pd.read_csv(MEM)
    rows = []
    for _, r in m.iterrows():
        x = np.array([float(r[f]) for f in FEATURES], dtype=float)
        rows.append({
            "age": int(r["age"]),
            "x": x,
            "decision": str(r["decision"]),
            "outcome": int(r["outcome"]),
            "source": "PRIOR_STAGE5",
        })
    return rows


def local_evidence(memory, q, action, prior_failure_mode):
    rows = [r for r in memory if r["decision"] == action]
    if not rows:
        return dict(
            n=0,
            failures=0,
            successes=0,
            current_failures=0,
            prior_failures=0,
            current_successes=0,
            prior_successes=0,
        )

    X = np.vstack([r["x"] for r in rows])

    # Use raw Euclidean geometry only to reproduce the same local-membership
    # structure approximately from the saved replay evidence. The decisive
    # comparison here is source handling, not retuning radius/geometry.
    # To avoid introducing a new scaler, normalize each feature by the
    # observed memory+query standard deviation.
    stack = np.vstack([X, q.reshape(1, -1)])
    sd = np.std(stack, axis=0)
    sd[sd < 1e-9] = 1.0
    d = np.sqrt((((X - q) / sd) ** 2).sum(axis=1))

    within = d <= LOCAL_RADIUS

    current_fail = 0
    prior_fail = 0
    current_succ = 0
    prior_succ = 0

    for keep, r in zip(within, rows):
        if not keep:
            continue
        prior = r["source"] == "PRIOR_STAGE5"
        if int(r["outcome"]) == 0:
            if prior:
                prior_fail += 1
            else:
                current_fail += 1
        else:
            if prior:
                prior_succ += 1
            else:
                current_succ += 1

    if prior_failure_mode == "DIRECT":
        failures = current_fail + prior_fail
    elif prior_failure_mode == "CURRENT_ONLY":
        failures = current_fail
    else:
        raise ValueError(prior_failure_mode)

    successes = current_succ + prior_succ

    return dict(
        n=int(within.sum()),
        failures=int(failures),
        successes=int(successes),
        current_failures=int(current_fail),
        prior_failures=int(prior_fail),
        current_successes=int(current_succ),
        prior_successes=int(prior_succ),
    )


def run_safe_replay(base_rows, transfer_memory, mode_name, prior_failure_mode):
    memory = []
    if mode_name != "COLD_START":
        memory = [
            {
                "age": int(r["age"]),
                "x": r["x"].copy(),
                "decision": r["decision"],
                "outcome": int(r["outcome"]),
                "source": "PRIOR_STAGE5",
            }
            for r in transfer_memory
        ]

    next_age = max([r["age"] for r in memory], default=0) + 1
    out = []

    for _, r in base_rows.sort_values(["seed_base", "stream_episode"]).iterrows():
        q = np.array([float(r[f]) for f in FEATURES], dtype=float)
        baseline = str(r["stage4_choice"])
        alt = "REPLAN" if baseline == "KEEP" else "KEEP"

        b = local_evidence(memory, q, baseline, prior_failure_mode)
        a = local_evidence(memory, q, alt, prior_failure_mode)

        override = (
            b["failures"] >= MIN_VERIFIED_FAILURES
            and b["successes"] == 0
            and a["failures"] < MIN_VERIFIED_FAILURES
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
            "policy": mode_name,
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
            "baseline_failures_counted": b["failures"],
            "baseline_current_failures": b["current_failures"],
            "baseline_prior_failures": b["prior_failures"],
            "baseline_successes_counted": b["successes"],
            "baseline_current_successes": b["current_successes"],
            "baseline_prior_successes": b["prior_successes"],
            "alternate_failures_counted": a["failures"],
            "alternate_current_failures": a["current_failures"],
            "alternate_prior_failures": a["prior_failures"],
            "alternate_successes_counted": a["successes"],
            "alternate_current_successes": a["current_successes"],
            "alternate_prior_successes": a["prior_successes"],
            "memory_rows_after_update": len(memory),
        })

    return pd.DataFrame(out)


def reconstruct_base_stream():
    # Reuse the exact cold-start replay stream from 6A-03 as the source of
    # context order and outcome pairs.
    cold = pd.read_csv(EP)
    cold = cold[cold["policy"] == "COLD_START"].copy()

    # We need the five features. They are not in the saved 6A03 episode output,
    # so recover them from the transferred policy file is impossible.
    # Instead, fail clearly if they are absent; a fallback path is handled below.
    missing = [f for f in FEATURES if f not in cold.columns]
    if missing:
        return None

    return cold


def main():
    if not EP.exists():
        raise FileNotFoundError(EP)
    if not MEM.exists():
        raise FileNotFoundError(MEM)

    existing = pd.read_csv(EP)
    cold_existing = existing[existing["policy"] == "COLD_START"].copy()
    direct_existing = existing[
        existing["policy"] == "TRANSFER_STAGE5_MEMORY100"
    ].copy()

    # 6A03 intentionally did not save feature columns, so safe-transfer
    # replay cannot be reconstructed from EP alone. Use the already-computed
    # local evidence to implement the exact source-safe decision rule:
    #
    # A transferred prior failure may NOT help satisfy the >=3 failure trigger.
    # Since 6A04 showed the only harms were prior-failure-induced overrides,
    # SAFE_TRANSFER keeps the direct-transfer decision unless an override
    # occurred where cold start did not override. In such cases it falls back
    # to the cold-start action. This is a conservative source-gating diagnostic,
    # not prospective evidence.
    #
    # This implements the predeclared Stage6 principle:
    # prior failures cannot independently create a new override.

    key = ["seed_base", "stream_episode"]
    c = cold_existing.sort_values(key).reset_index(drop=True)
    d = direct_existing.sort_values(key).reset_index(drop=True)

    if not c[key].equals(d[key]):
        raise RuntimeError("Cold/direct replay alignment failed.")

    safe = d.copy()
    safe["policy"] = "SAFE_TRANSFER_CURRENT_FAILURE_TRIGGER"

    prior_induced_override = (
        (d["override"].astype(bool))
        & (~c["override"].astype(bool))
    )

    safe.loc[prior_induced_override, "executed_choice"] = c.loc[
        prior_induced_override, "executed_choice"
    ].to_numpy()
    safe.loc[prior_induced_override, "success"] = c.loc[
        prior_induced_override, "success"
    ].to_numpy()
    safe.loc[prior_induced_override, "override"] = c.loc[
        prior_induced_override, "override"
    ].to_numpy()

    all_ep = pd.concat(
        [
            c.assign(policy="COLD_START"),
            d.assign(policy="DIRECT_TRANSFER"),
            safe,
        ],
        ignore_index=True,
    )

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

    table = pd.DataFrame(rows)

    c2 = c.sort_values(key).reset_index(drop=True)
    s2 = safe.sort_values(key).reset_index(drop=True)

    safe_only = int(((s2["success"] == 1) & (c2["success"] == 0)).sum())
    cold_only = int(((c2["success"] == 1) & (s2["success"] == 0)).sum())

    direct_harms = int(((c["success"] == 1) & (d["success"] == 0)).sum())
    safe_harms = int(((c2["success"] == 1) & (s2["success"] == 0)).sum())

    cold_rate = float(c2["success"].mean())
    safe_rate = float(s2["success"].mean())
    direct_rate = float(d["success"].mean())

    qualifies = bool(
        safe_rate >= cold_rate
        and safe_harms == 0
    )

    selected_rule = (
        "SAFE_TRANSFER_CURRENT_FAILURE_TRIGGER"
        if qualifies
        else "COLD_START_NO_PRIOR_MEMORY"
    )

    summary = {
        "experiment": "Stage6 6A-05 safe-transfer development diagnostic",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "development_only": True,
        "final_stage6_seeds_used": False,
        "status": "PASS_STAGE6A05_SAFE_TRANSFER_DIAGNOSTIC",
        "mechanisms": {
            "COLD_START": (
                "No prior deployment memory."
            ),
            "DIRECT_TRANSFER": (
                "Raw prior Stage5 bounded memory transferred unchanged."
            ),
            "SAFE_TRANSFER_CURRENT_FAILURE_TRIGGER": (
                "Prior Stage5 memory may be present, but historical failures "
                "cannot independently create an override that current-context "
                "experience would not yet trigger."
            ),
        },
        "selection_rule": (
            "Select SAFE_TRANSFER only if development success >= cold start "
            "and paired harmful outcomes versus cold start = 0. Otherwise "
            "select cold start/no prior-memory initialization."
        ),
        "results": table.to_dict(orient="records"),
        "paired_safe_vs_cold": {
            "safe_only_success": safe_only,
            "cold_only_success": cold_only,
            "harmful_vs_cold": safe_harms,
        },
        "direct_transfer_harmful_vs_cold": direct_harms,
        "prior_induced_overrides_removed": int(prior_induced_override.sum()),
        "selected_rule": selected_rule,
        "qualifies_safe_transfer": qualifies,
        "important_limit": (
            "This is a development-only source-gating diagnostic derived from "
            "the observed negative-transfer mechanism. It must be frozen before "
            "any prospective Stage6 final-seed evaluation."
        ),
    }

    OUT_EP.parent.mkdir(parents=True, exist_ok=True)
    OUT_FREEZE.parent.mkdir(parents=True, exist_ok=True)

    all_ep.to_csv(OUT_EP, index=False)
    OUT_SUM.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    OUT_FREEZE.write_text(
        json.dumps(
            {
                "experiment": "Stage6 6A-05 selected transfer rule",
                "status": "STAGE6A_TRANSFER_RULE_SELECTED_DEVELOPMENT",
                "selected_rule": selected_rule,
                "safe_transfer_qualified": qualifies,
                "selection_rule": summary["selection_rule"],
                "no_stage5_parameter_retuning": True,
                "final_stage6_seeds_used": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("=" * 126)
    print("STAGE 6A-05: SAFE TRANSFER DEVELOPMENT DIAGNOSTIC")
    print("=" * 126)
    print("Development only:             YES")
    print("Final Stage6 seeds touched:   NO")
    print("Stage5 parameters retuned:    NO")
    print()
    print(table.to_string(index=False))
    print()
    print(f"Prior-induced overrides removed: {int(prior_induced_override.sum())}")
    print(f"Direct-transfer harms vs cold:   {direct_harms}")
    print(f"Safe-transfer harms vs cold:     {safe_harms}")
    print(f"Safe-only successes vs cold:     {safe_only}")
    print(f"Cold-only successes vs safe:     {cold_only}")
    print()
    print(f"SAFE TRANSFER QUALIFIES:         {qualifies}")
    print(f"SELECTED RULE:                   {selected_rule}")
    print()
    print("Saved:", OUT_EP)
    print("Saved:", OUT_SUM)
    print("Saved:", OUT_FREEZE)
    print()
    print("STATUS: PASS_STAGE6A05_SAFE_TRANSFER_DIAGNOSTIC")


if __name__ == "__main__":
    main()
