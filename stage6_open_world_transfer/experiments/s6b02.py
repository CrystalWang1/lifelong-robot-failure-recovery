from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

STAGE3 = Path(r"C:\robot_research\robot_recovery_stage3_selective_replanning")
STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")
STAGE6 = Path(r"C:\robot_research\robot_recovery_stage6_open_world_transfer")

BASE10B = STAGE3 / "experiments" / "10B_prospective_frozen_gate_validation.py"
BASE14G = STAGE3 / "experiments" / "14G_true_ood_slip_frozen_gate_validation.py"

TEMP10B = STAGE3 / "experiments" / "_stage6B02_dev_10B_TEMP.py"
TEMP14G = STAGE3 / "experiments" / "_stage6B02_dev_14G_TEMP.py"

SELECTED6B = STAGE6 / "config" / "experiment6B01_selected_composition_stress.json"
STAGE4_MODEL = STAGE4 / "models" / "experiment09_frozen_observable_knn5.joblib"
GATE_MODEL = STAGE3 / "models" / "experiment10A_frozen_compact_gate.joblib"

CLONE_ROOT = STAGE6 / "_experiment6B02_fresh_dev_clone"

JSONL_PATH = STAGE6 / "results" / "experiment6B02_fresh_dev_snapshots.jsonl"
FLAT_PATH = STAGE6 / "data" / "experiment6B02_fresh_dev_decision_points.csv"
MERGED_PATH = STAGE6 / "data" / "experiment6B02_fresh_dev_paired.csv"
PER_SEED_PATH = STAGE6 / "results" / "experiment6B02_fresh_dev_per_seed.csv"
STATS_PATH = STAGE6 / "results" / "experiment6B02_fresh_dev_paired_tests.csv"
SUMMARY_PATH = STAGE6 / "results" / "experiment6B02_fresh_dev_summary.json"
STDOUT_PATH = STAGE6 / "results" / "experiment6B02_fresh_dev_stdout.txt"
SEED_MANIFEST_PATH = STAGE6 / "results" / "experiment6B02_fresh_dev_seed_manifest.json"

SLIP_LOG = STAGE6 / "results" / "experiment6B02_fresh_dev_runtime_slip.jsonl"
GENERATOR_MANIFEST = STAGE6 / "results" / "experiment6B02_fresh_dev_generator_manifest.json"
GENERATOR_SUMMARY = STAGE6 / "results" / "experiment6B02_fresh_dev_generator_summary.json"

OUT_FILTERED = STAGE6 / "results" / "experiment6B02_target_composition_fresh_episodes.csv"
OUT_CURVE = STAGE6 / "results" / "experiment6B02_target_composition_learning_curve.csv"
OUT_RESULT = STAGE6 / "results" / "experiment6B02_target_composition_summary.json"

# Fresh Stage6 development-only seeds, deliberately disjoint from:
# 6A development seeds [8030027, 8130027, 8230027]
# Stage6 final reserved seeds [9030027 ... 9930027]
DEV_SEEDS_6B = [
    10030027, 10130027, 10230027, 10330027, 10430027,
    10530027, 10630027, 10730027, 10830027, 10930027,
]

TARGET = (
    "TRANSIENT_ACTUATOR_JAM",
    "POST_GRASP_OBJECT_LOSS",
    "TRANSIENT_IK_FAILURE",
)

OOD_MIN = 0.17
OOD_MAX = 0.21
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


def replace_assignment(text: str, name: str, expr: str) -> str:
    pat = rf"^{re.escape(name)}\s*=.*$"
    new, n = re.subn(
        pat,
        lambda _m: f"{name} = {expr}",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if n != 1:
        raise RuntimeError(f"Could not patch assignment {name}")
    return new


def patch_10b():
    text = BASE10B.read_text(encoding="utf-8")

    for name, path in [
        ("CLONE_ROOT", CLONE_ROOT),
        ("JSONL_PATH", JSONL_PATH),
        ("FLAT_PATH", FLAT_PATH),
        ("MERGED_PATH", MERGED_PATH),
        ("PER_SEED_PATH", PER_SEED_PATH),
        ("STATS_PATH", STATS_PATH),
        ("SUMMARY_PATH", SUMMARY_PATH),
        ("STDOUT_PATH", STDOUT_PATH),
        ("SEED_MANIFEST_PATH", SEED_MANIFEST_PATH),
    ]:
        text = replace_assignment(text, name, f'Path(r"{path}")')

    text = replace_assignment(
        text,
        "NEW_SEED_BASES",
        "[" + ", ".join(map(str, DEV_SEEDS_6B)) + "]",
    )

    # 10 fresh seed sets x 60 episodes = 600.
    replacements = {
        '"planned_n_seed_sets": 5': '"planned_n_seed_sets": 10',
        '"planned_total_episodes": 300': '"planned_total_episodes": 600',
        'print(f"Planned episodes:   300")': 'print(f"Planned episodes:   600")',
        'if len(paired) != 300 or len(snap) != 300:':
            'if len(paired) != 600 or len(snap) != 600:',
        'f"Expected 300 paired + 300 snapshots; got {len(paired)} + {len(snap)}."':
            'f"Expected 600 paired + 600 snapshots; got {len(paired)} + {len(snap)}."',
        'if int((merged["_merge"] == "both").sum()) != 300:':
            'if int((merged["_merge"] == "both").sum()) != 600:',
        '"Prospective snapshot/outcome merge did not match 300/300."':
            '"Prospective snapshot/outcome merge did not match 600/600."',
        '"n_episodes": 300': '"n_episodes": 600',
    }

    for old, new in replacements.items():
        if old not in text:
            raise RuntimeError(f"Missing expected text in 10B:\n{old}")
        text = text.replace(old, new, 1)

    TEMP10B.write_text(text, encoding="utf-8")


def patch_14g():
    text = BASE14G.read_text(encoding="utf-8")

    text = text.replace(
        '"10B_prospective_frozen_gate_validation.py"',
        f'"{TEMP10B.name}"',
        1,
    )
    text = replace_assignment(text, "OOD_MIN", f"{OOD_MIN:.2f}")
    text = replace_assignment(text, "OOD_MAX", f"{OOD_MAX:.2f}")
    text = replace_assignment(
        text,
        "NEW_SEEDS",
        "[" + ", ".join(map(str, DEV_SEEDS_6B)) + "]",
    )
    text = replace_assignment(text, "CLONE", f'Path(r"{CLONE_ROOT}")')
    text = replace_assignment(text, "SLIP_LOG", f'Path(r"{SLIP_LOG}")')

    text = text.replace(
        'out = ROOT / "results" / "experiment14G_preregistered_manifest.json"',
        f'out = Path(r"{GENERATOR_MANIFEST}")',
        1,
    )
    text = text.replace(
        'summary = ROOT / "results" / "experiment14G_true_ood_summary.json"',
        f'summary = Path(r"{GENERATOR_SUMMARY}")',
        1,
    )
    text = text.replace(
        '"expected_total_episodes": 300',
        '"expected_total_episodes": 600',
        1,
    )

    TEMP14G.write_text(text, encoding="utf-8")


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


def local_counts(memory, q_raw, scaler, action):
    rows = [r for r in memory if r["decision"] == action]

    if not rows:
        return {"failures": 0, "successes": 0, "n": 0}

    X = np.vstack([r["x"] for r in rows])
    Z = scaler.transform(X)
    qz = scaler.transform(q_raw.reshape(1, -1))[0]
    d = np.sqrt(((Z - qz) ** 2).sum(axis=1))
    within = d <= LOCAL_RADIUS

    outcomes = np.asarray([int(r["outcome"]) for r in rows], dtype=int)

    return {
        "n": int(within.sum()),
        "failures": int(((outcomes == 0) & within).sum()),
        "successes": int(((outcomes == 1) & within).sum()),
    }


def run_cold_start(target_df, scaler):
    memory = []
    age = 0
    rows = []

    for i, r in target_df.reset_index(drop=True).iterrows():
        q = np.array([float(r[f]) for f in FEATURES], dtype=float)
        baseline = str(r["stage4_choice"])
        alt = "REPLAN" if baseline == "KEEP" else "KEEP"

        b = local_counts(memory, q, scaler, baseline)
        a = local_counts(memory, q, scaler, alt)

        override = (
            b["failures"] >= MIN_VERIFIED_FAILURES
            and b["successes"] == 0
            and a["failures"] < MIN_VERIFIED_FAILURES
        )

        choice = alt if override else baseline
        success = int(
            r["replan_success"] if choice == "REPLAN" else r["keep_success"]
        )

        age += 1
        memory.append({
            "age": age,
            "x": q.copy(),
            "decision": choice,
            "outcome": success,
        })
        consolidate(memory)

        rows.append({
            "exposure_index": i + 1,
            "seed_set": int(r["seed_set"]),
            "seed_base": int(r["seed_base"]),
            "seed": int(r["seed"]),
            "trial": int(r["trial"]),
            "failure1": r["failure1"],
            "failure2": r["failure2"],
            "failure3": r["failure3"],
            "stage4_choice": baseline,
            "stage4_success": int(r["stage4_success"]),
            "executed_choice": choice,
            "cold_start_success": success,
            "oracle_success": int(r["oracle_success"]),
            "override": bool(override),
            "prior_baseline_failures": b["failures"],
            "prior_baseline_successes": b["successes"],
            "prior_alternate_failures": a["failures"],
            "memory_rows_after_update": len(memory),
        })

    return pd.DataFrame(rows)


def main():
    for p in [SELECTED6B, BASE10B, BASE14G, STAGE4_MODEL, GATE_MODEL]:
        if not p.exists():
            raise FileNotFoundError(p)

    selected = json.loads(SELECTED6B.read_text(encoding="utf-8"))
    sel = selected.get("selected") or {}
    expected = " -> ".join(TARGET)

    if sel.get("composition") != expected:
        raise RuntimeError(
            f"Selected 6B composition mismatch. Expected {expected}; "
            f"got {sel.get('composition')}"
        )

    print("=" * 126)
    print("STAGE 6B-02: FRESH DEVELOPMENT STRESS FOR SELECTED FAILURE COMPOSITION")
    print("=" * 126)
    print("Target composition:")
    print(" ", expected)
    print("Fresh development seeds:", DEV_SEEDS_6B)
    print("Reserved final Stage6 seeds touched: NO")
    print("Stage5/Stage6A parameters retuned: NO")
    print()

    try:
        patch_10b()
        patch_14g()

        if CLONE_ROOT.exists():
            shutil.rmtree(CLONE_ROOT)

        for p in [
            JSONL_PATH, FLAT_PATH, MERGED_PATH, PER_SEED_PATH,
            STATS_PATH, SUMMARY_PATH, STDOUT_PATH, SEED_MANIFEST_PATH,
            SLIP_LOG, GENERATOR_MANIFEST, GENERATOR_SUMMARY,
        ]:
            p.parent.mkdir(parents=True, exist_ok=True)
            if p.exists():
                p.unlink()

        proc = subprocess.run(
            [sys.executable, str(TEMP14G), "--force-rerun"],
            cwd=str(STAGE3),
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Fresh 6B generator failed with code {proc.returncode}"
            )

        df = pd.read_csv(MERGED_PATH)
        if len(df) != 600:
            raise RuntimeError(f"Expected 600 fresh episodes; got {len(df)}")

        Xraw = np.column_stack([
            pd.to_numeric(
                df[DP_FEATURES[f]], errors="raise"
            ).astype(float).to_numpy()
            for f in FEATURES
        ])
        Xraw[:, 0] = np.clip(Xraw[:, 0] + BEST3_OFFSET, 0.0, 1.0)

        keep = pd.to_numeric(
            df["15J_success"], errors="raise"
        ).astype(int).to_numpy()

        replan = pd.to_numeric(
            df["15K_v2_success"], errors="raise"
        ).astype(int).to_numpy()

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
        stage4_choice = stage4_predict(
            stage4_model, Xraw, stage3_choice
        )

        base = df[
            [
                "seed_set", "seed_base", "seed", "trial",
                "failure1", "failure2", "failure3"
            ]
        ].copy()

        for j, f in enumerate(FEATURES):
            base[f] = Xraw[:, j]

        base["keep_success"] = keep
        base["replan_success"] = replan
        base["stage4_choice"] = stage4_choice
        base["stage4_success"] = np.where(
            stage4_choice == "REPLAN", replan, keep
        )
        base["oracle_success"] = np.maximum(keep, replan)

        mask = (
            (base["failure1"].astype(str) == TARGET[0])
            & (base["failure2"].astype(str) == TARGET[1])
            & (base["failure3"].astype(str) == TARGET[2])
        )

        target = base.loc[mask].copy()

        if len(target) < 30:
            raise RuntimeError(
                f"Only {len(target)} fresh target-composition episodes found. "
                "Need at least 30 for 6B-02."
            )

        # Deterministic exposure order: by seed set then trial.
        target = target.sort_values(
            ["seed_set", "trial", "seed"]
        ).reset_index(drop=True)

        cold = run_cold_start(target, stage4_model["scaler"])

        checkpoints = sorted(
            set(
                [5, 10, 20, 30, 40, 50, len(cold)]
            )
        )

        curve_rows = []
        for c in checkpoints:
            if c > len(cold):
                continue
            g = cold.head(c)
            curve_rows.append({
                "exposures_seen": c,
                "stage4_cumulative_success": float(
                    g["stage4_success"].mean()
                ),
                "cold_stage5_cumulative_success": float(
                    g["cold_start_success"].mean()
                ),
                "oracle_cumulative_success": float(
                    g["oracle_success"].mean()
                ),
                "overrides_so_far": int(g["override"].sum()),
            })

        curve = pd.DataFrame(curve_rows)

        summary = {
            "experiment": (
                "Stage6 6B-02 fresh development stress on selected composition"
            ),
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "development_only": True,
            "final_stage6_seeds_used": False,
            "target_composition": expected,
            "fresh_development_seeds": DEV_SEEDS_6B,
            "fresh_total_generator_episodes": int(len(df)),
            "fresh_target_composition_episodes": int(len(target)),
            "results": {
                "stage4_success": float(
                    cold["stage4_success"].mean()
                ),
                "cold_start_stage5_success": float(
                    cold["cold_start_success"].mean()
                ),
                "oracle_success": float(
                    cold["oracle_success"].mean()
                ),
                "cold_gain_vs_stage4_pp": 100.0 * float(
                    cold["cold_start_success"].mean()
                    - cold["stage4_success"].mean()
                ),
                "cold_gap_to_oracle_pp": 100.0 * float(
                    cold["oracle_success"].mean()
                    - cold["cold_start_success"].mean()
                ),
                "overrides": int(cold["override"].sum()),
            },
            "learning_curve": curve.to_dict(orient="records"),
            "status": "PASS_STAGE6B02_FRESH_COMPOSITION_STRESS",
            "interpretation_rule": (
                "6B-02 is development evidence only. It tests whether the "
                "frozen cold-start continual rule adapts to repeated exposure "
                "to a difficult failure composition using only verified "
                "outcomes. No final Stage6 seed is used."
            ),
        }

        OUT_FILTERED.parent.mkdir(parents=True, exist_ok=True)
        OUT_FILTERED.write_text(
            cold.to_csv(index=False),
            encoding="utf-8",
        )
        OUT_CURVE.write_text(
            curve.to_csv(index=False),
            encoding="utf-8",
        )
        OUT_RESULT.write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )

        print("\n" + "=" * 126)
        print("FRESH TARGET-COMPOSITION RESULTS")
        print("=" * 126)
        print(f"Fresh generator episodes:       {len(df)}")
        print(f"Target-composition episodes:    {len(target)}")
        print(f"Frozen Stage4:                  {cold['stage4_success'].mean():.3%}")
        print(f"Cold-start Stage5:              {cold['cold_start_success'].mean():.3%}")
        print(f"Oracle:                         {cold['oracle_success'].mean():.3%}")
        print(
            f"Gain vs Stage4:                 "
            f"{100*(cold['cold_start_success'].mean()-cold['stage4_success'].mean()):+.2f} pp"
        )
        print(
            f"Gap to oracle:                  "
            f"{100*(cold['oracle_success'].mean()-cold['cold_start_success'].mean()):.2f} pp"
        )
        print(f"Overrides:                      {int(cold['override'].sum())}")
        print()

        print("LEARNING CURVE")
        print("-" * 126)
        print(curve.to_string(index=False))
        print()

        print("Saved:", OUT_FILTERED)
        print("Saved:", OUT_CURVE)
        print("Saved:", OUT_RESULT)
        print()
        print("STATUS: PASS_STAGE6B02_FRESH_COMPOSITION_STRESS")

    finally:
        for p in [TEMP10B, TEMP14G]:
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass


if __name__ == "__main__":
    main()
