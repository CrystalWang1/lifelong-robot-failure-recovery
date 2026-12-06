from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

STAGE6 = Path(r"C:\robot_research\robot_recovery_stage6_open_world_transfer")

EP = STAGE6 / "results" / "experiment6A03_transfer_replay_episodes.csv"
MEM = STAGE6 / "data" / "experiment6A03_transferred_stage5_memory100.csv"

OUT_DIAG = STAGE6 / "results" / "experiment6A04_negative_transfer_diagnostic.csv"
OUT_MEM = STAGE6 / "results" / "experiment6A04_transfer_memory_composition.csv"
OUT_SUMMARY = STAGE6 / "results" / "experiment6A04_negative_transfer_summary.json"

DEV_SEEDS = [8030027, 8130027, 8230027]


def main():
    for p in [EP, MEM]:
        if not p.exists():
            raise FileNotFoundError(p)

    ep = pd.read_csv(EP)
    mem = pd.read_csv(MEM)

    cold = ep[ep["policy"] == "COLD_START"].copy()
    trans = ep[ep["policy"] == "TRANSFER_STAGE5_MEMORY100"].copy()

    key = ["seed_base", "stream_episode"]

    c = cold.sort_values(key).reset_index(drop=True)
    t = trans.sort_values(key).reset_index(drop=True)

    if not c[key].equals(t[key]):
        raise RuntimeError("Cold/transfer episodes are not aligned.")

    d = c[key + [
        "source_seed", "source_trial", "failure1", "failure2", "failure3",
        "stage4_choice", "stage4_success", "executed_choice", "success",
        "oracle_success", "override", "baseline_local_n",
        "baseline_local_failures", "baseline_local_successes",
        "alternate_local_n", "alternate_local_failures",
        "alternate_local_successes"
    ]].copy()

    d = d.rename(columns={
        "executed_choice": "cold_choice",
        "success": "cold_success",
        "override": "cold_override",
        "baseline_local_n": "cold_baseline_local_n",
        "baseline_local_failures": "cold_baseline_local_failures",
        "baseline_local_successes": "cold_baseline_local_successes",
        "alternate_local_n": "cold_alternate_local_n",
        "alternate_local_failures": "cold_alternate_local_failures",
        "alternate_local_successes": "cold_alternate_local_successes",
    })

    d["transfer_choice"] = t["executed_choice"].to_numpy()
    d["transfer_success"] = t["success"].to_numpy()
    d["transfer_override"] = t["override"].to_numpy()
    d["transfer_baseline_local_n"] = t["baseline_local_n"].to_numpy()
    d["transfer_baseline_local_failures"] = t["baseline_local_failures"].to_numpy()
    d["transfer_baseline_local_successes"] = t["baseline_local_successes"].to_numpy()
    d["transfer_alternate_local_n"] = t["alternate_local_n"].to_numpy()
    d["transfer_alternate_local_failures"] = t["alternate_local_failures"].to_numpy()
    d["transfer_alternate_local_successes"] = t["alternate_local_successes"].to_numpy()

    d["choice_diff"] = d["cold_choice"] != d["transfer_choice"]
    d["transfer_only_success"] = (
        (d["transfer_success"] == 1) & (d["cold_success"] == 0)
    )
    d["cold_only_success"] = (
        (d["cold_success"] == 1) & (d["transfer_success"] == 0)
    )
    d["both_success"] = (
        (d["cold_success"] == 1) & (d["transfer_success"] == 1)
    )
    d["both_fail"] = (
        (d["cold_success"] == 0) & (d["transfer_success"] == 0)
    )

    d["jam_first"] = d["failure1"].astype(str).eq("TRANSIENT_ACTUATOR_JAM")
    d["jam_then_ik"] = (
        d["failure1"].astype(str).eq("TRANSIENT_ACTUATOR_JAM")
        & d["failure2"].astype(str).eq("TRANSIENT_IK_FAILURE")
    )
    d["ik_then_jam"] = (
        d["failure1"].astype(str).eq("TRANSIENT_IK_FAILURE")
        & d["failure2"].astype(str).eq("TRANSIENT_ACTUATOR_JAM")
    )

    diag_rows = []

    groups = {
        "ALL": np.ones(len(d), dtype=bool),
        "JAM_FIRST": d["jam_first"].to_numpy(),
        "JAM_THEN_IK": d["jam_then_ik"].to_numpy(),
        "IK_THEN_JAM": d["ik_then_jam"].to_numpy(),
        "NON_JAM_FIRST": (~d["jam_first"]).to_numpy(),
    }

    for name, mask in groups.items():
        g = d.loc[mask]
        if len(g) == 0:
            continue

        diag_rows.append({
            "group": name,
            "n": len(g),
            "cold_success": float(g["cold_success"].mean()),
            "transfer_success": float(g["transfer_success"].mean()),
            "transfer_minus_cold_pp": 100.0 * (
                g["transfer_success"].mean() - g["cold_success"].mean()
            ),
            "choice_difference_rate": float(g["choice_diff"].mean()),
            "cold_override_rate": float(g["cold_override"].mean()),
            "transfer_override_rate": float(g["transfer_override"].mean()),
            "cold_only_successes": int(g["cold_only_success"].sum()),
            "transfer_only_successes": int(g["transfer_only_success"].sum()),
            "both_fail": int(g["both_fail"].sum()),
        })

    diag = pd.DataFrame(diag_rows)

    # Memory composition by action/outcome.
    mem["decision"] = mem["decision"].astype(str)
    mem["outcome"] = pd.to_numeric(mem["outcome"], errors="raise").astype(int)

    comp = (
        mem.groupby(["decision", "outcome"])
        .size()
        .reset_index(name="n")
    )
    comp["fraction"] = comp["n"] / len(mem)

    # Identify the exact episodes where transfer changed the result.
    changed = d[d["cold_success"] != d["transfer_success"]].copy()

    # Small summary of local evidence in changed episodes.
    changed_summary = []
    for _, r in changed.iterrows():
        changed_summary.append({
            "seed_base": int(r["seed_base"]),
            "stream_episode": int(r["stream_episode"]),
            "failure_sequence": f"{r['failure1']} -> {r['failure2']} -> {r['failure3']}",
            "stage4_choice": str(r["stage4_choice"]),
            "cold_choice": str(r["cold_choice"]),
            "transfer_choice": str(r["transfer_choice"]),
            "cold_success": int(r["cold_success"]),
            "transfer_success": int(r["transfer_success"]),
            "cold_baseline_local_failures": int(r["cold_baseline_local_failures"]),
            "transfer_baseline_local_failures": int(r["transfer_baseline_local_failures"]),
            "cold_baseline_local_successes": int(r["cold_baseline_local_successes"]),
            "transfer_baseline_local_successes": int(r["transfer_baseline_local_successes"]),
            "cold_alternate_local_failures": int(r["cold_alternate_local_failures"]),
            "transfer_alternate_local_failures": int(r["transfer_alternate_local_failures"]),
        })

    summary = {
        "experiment": "Stage6 6A-04 negative-transfer diagnostic",
        "development_only": True,
        "final_stage6_seeds_used": False,
        "status": "PASS_STAGE6A04_NEGATIVE_TRANSFER_DIAGNOSTIC",
        "overall": {
            "cold_success": float(c["success"].mean()),
            "transfer_success": float(t["success"].mean()),
            "transfer_minus_cold_pp": 100.0 * (
                t["success"].mean() - c["success"].mean()
            ),
            "choice_difference_rate": float(d["choice_diff"].mean()),
            "cold_only_successes": int(d["cold_only_success"].sum()),
            "transfer_only_successes": int(d["transfer_only_success"].sum()),
        },
        "transfer_memory_composition": comp.to_dict(orient="records"),
        "group_diagnostics": diag.to_dict(orient="records"),
        "result_changing_episodes": changed_summary,
        "interpretation_rule": (
            "Do not tune Stage5 parameters. Use this diagnostic only to determine "
            "whether Stage6 should proceed with direct memory transfer, filtered "
            "transfer, or context-aware transfer as a new Stage6 mechanism."
        ),
    }

    OUT_DIAG.parent.mkdir(parents=True, exist_ok=True)
    diag.to_csv(OUT_DIAG, index=False)
    comp.to_csv(OUT_MEM, index=False)
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 126)
    print("STAGE 6A-04: NEGATIVE-TRANSFER DIAGNOSTIC")
    print("=" * 126)
    print("Development only:            YES")
    print("Final Stage6 seeds touched:  NO")
    print("Stage5 parameters retuned:   NO")
    print()

    print("OVERALL")
    print("-" * 126)
    print(f"Cold-start success:          {c['success'].mean():.3%}")
    print(f"Transferred-memory success:  {t['success'].mean():.3%}")
    print(f"Transfer minus cold:         {100*(t['success'].mean()-c['success'].mean()):+.2f} pp")
    print(f"Choice difference rate:      {d['choice_diff'].mean():.3%}")
    print(f"Cold-only successes:         {int(d['cold_only_success'].sum())}")
    print(f"Transfer-only successes:     {int(d['transfer_only_success'].sum())}")
    print()

    print("TRANSFERRED MEMORY COMPOSITION")
    print("-" * 126)
    print(comp.to_string(index=False))
    print()

    print("GROUP DIAGNOSTICS")
    print("-" * 126)
    print(diag.to_string(index=False))
    print()

    print("RESULT-CHANGING EPISODES")
    print("-" * 126)
    if changed.empty:
        print("None")
    else:
        cols = [
            "seed_base", "stream_episode", "failure1", "failure2", "failure3",
            "stage4_choice", "cold_choice", "transfer_choice",
            "cold_success", "transfer_success",
            "cold_baseline_local_failures",
            "transfer_baseline_local_failures",
            "cold_alternate_local_failures",
            "transfer_alternate_local_failures",
        ]
        print(changed[cols].to_string(index=False))
    print()

    print("Saved:", OUT_DIAG)
    print("Saved:", OUT_MEM)
    print("Saved:", OUT_SUMMARY)
    print()
    print("STATUS: PASS_STAGE6A04_NEGATIVE_TRANSFER_DIAGNOSTIC")


if __name__ == "__main__":
    main()
