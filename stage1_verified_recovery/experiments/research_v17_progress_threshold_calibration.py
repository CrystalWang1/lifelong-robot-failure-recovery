r"""
experiments/research_v17_progress_threshold_calibration.py

V17 RESEARCH: Calibrate outcome-novelty / no-progress escalation threshold.

Purpose
-------
V16 showed that novelty should be detected not only from state-distribution
uncertainty but also from failed recovery outcomes. With progress_patience=2:

- actuator jams were escalated appropriately much more often,
- but 10% of RGB-D occlusion episodes were also escalated.

V17 asks:
What no-progress patience value best separates genuine repeated recovery
failure from temporary lack of sensor-state change?

This experiment compares patience thresholds 2, 3, and 4 on MATCHED physical
episodes. All learned models remain frozen.

Matched design
--------------
For every:
    failure mechanism x episode index

the same deterministic random seed is used for every patience threshold.
Therefore each threshold sees the same physical fault realization.

Primary calibration quantities
------------------------------
1) Jam outcome-escalation rate
   Higher means the outcome detector catches more actuator-jam episodes.

2) Sensor false-escalation rate
   Escalation among:
   - LIDAR_CONTAMINATION
   - RGBD_PHYSICAL_OCCLUSION
   - CROSS_MODAL_DISAGREEMENT
   Lower is better because these faults are normally recoverable locally.

3) Mean steps before local resolution or escalation
   Lower is more efficient, conditional on acceptable false escalation.

A simple discrimination index is also reported:
    jam_escalation_rate - sensor_false_escalation_rate

This is not presented as a universal utility function; it is only a compact
diagnostic for threshold separation.

Run
---
py experiments\research_v17_progress_threshold_calibration.py --episodes-per-type 80 --seed 19027

Faster pilot
------------
py experiments\research_v17_progress_threshold_calibration.py --episodes-per-type 40 --seed 19027

Outputs
-------
data/research_v17_threshold_episodes.csv
data/research_v17_threshold_steps.csv
results/research_v17_threshold_summary.csv
results/research_v17_threshold_by_type.csv
results/research_v17_threshold_tradeoff.csv
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pybullet as p


ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
DATA = ROOT / "data"
RES = ROOT / "results"
MOD = ROOT / "models"

V16_PATH = EXP / "research_v16_progress_aware_escalation.py"

CORE_MODEL_PATH = MOD / "emergent_v6_transition_xgb.joblib"
ROUTER_MODEL_PATH = MOD / "open_world_v12_router_xgb.joblib"
ADAPTIVE_MODEL_PATH = MOD / "open_world_v13_history_adaptive_xgb.joblib"

EPISODES_OUT = DATA / "research_v17_threshold_episodes.csv"
STEPS_OUT = DATA / "research_v17_threshold_steps.csv"
SUMMARY_OUT = RES / "research_v17_threshold_summary.csv"
BY_TYPE_OUT = RES / "research_v17_threshold_by_type.csv"
TRADEOFF_OUT = RES / "research_v17_threshold_tradeoff.csv"

SENSOR_FAULTS = [
    "LIDAR_CONTAMINATION",
    "RGBD_PHYSICAL_OCCLUSION",
    "CROSS_MODAL_DISAGREEMENT",
]
JAM_FAULT = "TRANSIENT_ACTUATOR_JAM"


def load_module(path: Path, name: str):
    if not path.exists():
        raise FileNotFoundError(f"Missing required file:\n  {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes-per-type", type=int, default=80)
    ap.add_argument("--seed", type=int, default=19027)
    ap.add_argument("--patience", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--progress-epsilon", type=float, default=1e-4)
    ap.add_argument("--gui", action="store_true")
    return ap.parse_args()


def deterministic_episode_seed(base_seed: int, fault_index: int, episode_index: int):
    """
    Same physical realization for every threshold:
    seed depends on fault + episode, NOT patience.
    """
    return int(base_seed + fault_index * 100_000 + episode_index * 997)


def main():
    args = parse_args()

    v16 = load_module(V16_PATH, "research_v17_v16")
    v5 = load_module(v16.V5_PATH, "research_v17_v5")
    v3 = load_module(v5.V3_PATH, "research_v17_v3")
    env = load_module(v3.ENV_PATH, "research_v17_env")

    core_model, core_features, core_inv = v16.load_policy(CORE_MODEL_PATH)
    adaptive_model, adaptive_features, adaptive_inv = v16.load_policy(
        ADAPTIVE_MODEL_PATH
    )
    router_bundle = joblib.load(ROUTER_MODEL_PATH)

    p.connect(p.GUI if args.gui else p.DIRECT)

    episode_rows = []
    step_rows = []

    try:
        global_episode = 0

        for patience in args.patience:
            print()
            print("=" * 150)
            print(f"PATience = {patience}")
            print("=" * 150)

            for fault_index, fault_type in enumerate(v16.FAULT_TYPES):
                for episode_index in range(args.episodes_per_type):
                    global_episode += 1

                    episode_seed = deterministic_episode_seed(
                        args.seed,
                        fault_index,
                        episode_index,
                    )
                    rng = np.random.default_rng(episode_seed)

                    # Use an episode id that is stable but unique in saved data.
                    world_episode_id = (
                        fault_index * 100_000
                        + episode_index
                        + 1
                    )

                    summary, rows = v16.run_episode(
                        world_episode_id,
                        fault_type,
                        rng,
                        v5,
                        v3,
                        env,
                        core_model,
                        core_features,
                        core_inv,
                        adaptive_model,
                        adaptive_features,
                        adaptive_inv,
                        router_bundle,
                        args.max_steps,
                        patience,
                        args.progress_epsilon,
                    )

                    summary["patience"] = patience
                    summary["episode_index"] = episode_index
                    summary["episode_seed"] = episode_seed
                    episode_rows.append(summary)

                    for row in rows:
                        row = dict(row)
                        row["patience"] = patience
                        row["episode_index"] = episode_index
                        row["episode_seed"] = episode_seed
                        step_rows.append(row)

                subset = [
                    r for r in episode_rows
                    if r["patience"] == patience
                    and r["fault_type"] == fault_type
                ]
                local_rate = np.mean([r["resolved_locally"] for r in subset])
                llm_rate = np.mean([r["requires_llm"] for r in subset])
                print(
                    f"{fault_type:<28} "
                    f"local={local_rate*100:6.2f}% | "
                    f"LLM={llm_rate*100:6.2f}%"
                )

    finally:
        try:
            p.disconnect()
        except Exception:
            pass

    episodes = pd.DataFrame(episode_rows)
    steps = pd.DataFrame(step_rows)

    episodes.to_csv(EPISODES_OUT, index=False)
    steps.to_csv(STEPS_OUT, index=False)

    # ------------------------------------------------------------
    # Overall summary by patience
    # ------------------------------------------------------------
    summary_rows = []

    for patience, g in episodes.groupby("patience"):
        summary_rows.append({
            "patience": int(patience),
            "n": len(g),
            "local_resolution_rate": g["resolved_locally"].mean(),
            "llm_episode_rate": g["requires_llm"].mean(),
            "mean_steps": g["steps"].mean(),
            "outcome_escalation_rate": np.mean(
                g["escalation_reason"] == "OUTCOME_NO_PROGRESS"
            ),
            "epistemic_escalation_rate": np.mean(
                g["escalation_reason"] == "EPISTEMIC_ROUTER_REJECT"
            ),
        })

    summary_df = pd.DataFrame(summary_rows).sort_values("patience")
    summary_df.to_csv(SUMMARY_OUT, index=False)

    # ------------------------------------------------------------
    # Per failure mechanism
    # ------------------------------------------------------------
    by_type_rows = []

    for (patience, fault_type), g in episodes.groupby(
        ["patience", "fault_type"]
    ):
        by_type_rows.append({
            "patience": int(patience),
            "fault_type": fault_type,
            "n": len(g),
            "local_resolution_rate": g["resolved_locally"].mean(),
            "llm_episode_rate": g["requires_llm"].mean(),
            "outcome_escalation_rate": np.mean(
                g["escalation_reason"] == "OUTCOME_NO_PROGRESS"
            ),
            "epistemic_escalation_rate": np.mean(
                g["escalation_reason"] == "EPISTEMIC_ROUTER_REJECT"
            ),
            "mean_steps": g["steps"].mean(),
            "mean_max_no_progress": g["max_no_progress_count"].mean(),
        })

    by_type_df = pd.DataFrame(by_type_rows).sort_values(
        ["patience", "fault_type"]
    )
    by_type_df.to_csv(BY_TYPE_OUT, index=False)

    # ------------------------------------------------------------
    # Calibration tradeoff
    # ------------------------------------------------------------
    trade_rows = []

    for patience in sorted(episodes["patience"].unique()):
        g = episodes[episodes["patience"] == patience]

        jam = g[g["fault_type"] == JAM_FAULT]
        sensors = g[g["fault_type"].isin(SENSOR_FAULTS)]

        jam_outcome_rate = np.mean(
            jam["escalation_reason"] == "OUTCOME_NO_PROGRESS"
        )
        sensor_false_rate = np.mean(
            sensors["escalation_reason"] == "OUTCOME_NO_PROGRESS"
        )

        rgbd = g[g["fault_type"] == "RGBD_PHYSICAL_OCCLUSION"]
        rgbd_false = np.mean(
            rgbd["escalation_reason"] == "OUTCOME_NO_PROGRESS"
        )

        discrimination = jam_outcome_rate - sensor_false_rate

        trade_rows.append({
            "patience": int(patience),
            "jam_outcome_escalation_rate": jam_outcome_rate,
            "sensor_false_escalation_rate": sensor_false_rate,
            "rgbd_false_escalation_rate": rgbd_false,
            "discrimination_index": discrimination,
            "overall_llm_episode_rate": g["requires_llm"].mean(),
            "overall_local_resolution_rate": g["resolved_locally"].mean(),
            "mean_steps": g["steps"].mean(),
        })

    trade_df = pd.DataFrame(trade_rows).sort_values("patience")

    # Diagnostic recommendation:
    # maximize separation between jam escalation and sensor false escalation;
    # if tied, prefer fewer steps.
    best_disc = trade_df["discrimination_index"].max()
    candidates = trade_df[
        np.isclose(trade_df["discrimination_index"], best_disc)
    ].copy()

    best_idx = candidates["mean_steps"].idxmin()
    best_patience = int(trade_df.loc[best_idx, "patience"])

    trade_df["diagnostic_recommended"] = (
        trade_df["patience"] == best_patience
    ).astype(int)

    trade_df.to_csv(TRADEOFF_OUT, index=False)

    # ------------------------------------------------------------
    # Matched pair comparison: which exact episodes change outcome?
    # ------------------------------------------------------------
    matched = episodes[
        [
            "patience",
            "fault_type",
            "episode_index",
            "episode_seed",
            "resolved_locally",
            "requires_llm",
            "escalation_reason",
            "steps",
        ]
    ].copy()

    print()
    print("=" * 150)
    print("V17 PROGRESS-THRESHOLD CALIBRATION")
    print("=" * 150)

    print()
    print("OVERALL BY PATIENCE")
    print("-" * 150)
    print(summary_df.to_string(index=False))

    print()
    print("BY FAILURE TYPE")
    print("-" * 150)
    print(by_type_df.to_string(index=False))

    print()
    print("CALIBRATION TRADEOFF")
    print("-" * 150)
    print(trade_df.to_string(index=False))

    print()
    print(
        f"Diagnostic recommended patience: {best_patience}"
    )
    print(
        "(Chosen by maximizing jam outcome escalation minus sensor false "
        "escalation; ties favor fewer steps.)"
    )

    print()
    print("INTERPRETATION GUIDE")
    print("-" * 150)
    print(
        "Best threshold should preserve local recovery for physical sensor "
        "faults, sharply reduce false escalation, and still catch repeated "
        "actuator-jam non-progress before long recovery loops develop."
    )

    print()
    print("Saved:")
    print(f"  {EPISODES_OUT}")
    print(f"  {STEPS_OUT}")
    print(f"  {SUMMARY_OUT}")
    print(f"  {BY_TYPE_OUT}")
    print(f"  {TRADEOFF_OUT}")


if __name__ == "__main__":
    main()
