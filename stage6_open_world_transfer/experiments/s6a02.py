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

TEMP10B = STAGE3 / "experiments" / "_stage6A02_dev_10B_180_TEMP.py"
TEMP14G = STAGE3 / "experiments" / "_stage6A02_dev_14G_180_TEMP.py"

PROTOCOL6 = STAGE6 / "config" / "experiment6A01_open_world_transfer_protocol.json"
STAGE4_MODEL = STAGE4 / "models" / "experiment09_frozen_observable_knn5.joblib"
GATE_MODEL = STAGE3 / "models" / "experiment10A_frozen_compact_gate.joblib"

CLONE_ROOT = STAGE6 / "_experiment6A02_dev_stage2_clone"

JSONL_PATH = STAGE6 / "results" / "experiment6A02_dev_decision_snapshots.jsonl"
FLAT_PATH = STAGE6 / "data" / "experiment6A02_dev_decision_points.csv"
MERGED_PATH = STAGE6 / "data" / "experiment6A02_dev_paired_with_stage3_gate.csv"
PER_SEED_PATH = STAGE6 / "results" / "experiment6A02_dev_stage3_per_seed.csv"
STATS_PATH = STAGE6 / "results" / "experiment6A02_dev_stage3_paired_tests.csv"
SUMMARY_PATH = STAGE6 / "results" / "experiment6A02_dev_stage3_summary.json"
STDOUT_PATH = STAGE6 / "results" / "experiment6A02_dev_15L_stdout.txt"
SEED_MANIFEST_PATH = STAGE6 / "results" / "experiment6A02_dev_seed_manifest.json"

SLIP_LOG = STAGE6 / "results" / "experiment6A02_dev_runtime_slip_log.jsonl"
GENERATOR_MANIFEST = STAGE6 / "results" / "experiment6A02_dev_generator_manifest.json"
GENERATOR_SUMMARY = STAGE6 / "results" / "experiment6A02_dev_generator_summary.json"

OUT_EP = STAGE6 / "results" / "experiment6A02_context_shift_episode_detail.csv"
OUT_CONTEXT = STAGE6 / "results" / "experiment6A02_context_shift_headroom.csv"
OUT_SELECTED = STAGE6 / "config" / "experiment6A02_selected_context_shift.json"

DEV_SEEDS = [8030027, 8130027, 8230027]
N_EXPECTED = 180
OOD_MIN = 0.17
OOD_MAX = 0.21
BEST3_OFFSET = -0.20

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

CONTEXTS = [
    {"name": "BASELINE_EQUAL", "description": "Original development distribution; every episode weight = 1."},
    {"name": "JAM_FIRST_X3", "description": "Episodes with TRANSIENT_ACTUATOR_JAM first receive 3x weight."},
    {"name": "IK_FIRST_X3", "description": "Episodes with TRANSIENT_IK_FAILURE first receive 3x weight."},
    {"name": "OBJECT_LOSS_FIRST_X3", "description": "Episodes with POST_GRASP_OBJECT_LOSS first receive 3x weight."},
    {"name": "JAM_THEN_IK_X5", "description": "Episodes beginning JAM -> IK receive 5x weight."},
    {"name": "IK_THEN_JAM_X5", "description": "Episodes beginning IK -> JAM receive 5x weight."},
]

MIN_ORACLE = 0.90
MIN_HEADROOM_PP = 6.0
MIN_EFFECTIVE_N = 100.0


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
        text, "NEW_SEED_BASES", "[" + ", ".join(map(str, DEV_SEEDS)) + "]"
    )

    replacements = {
        '"planned_n_seed_sets": 5': '"planned_n_seed_sets": 3',
        '"planned_total_episodes": 300': '"planned_total_episodes": 180',
        'print(f"Planned episodes:   300")': 'print(f"Planned episodes:   180")',
        'if len(paired) != 300 or len(snap) != 300:': 'if len(paired) != 180 or len(snap) != 180:',
        'f"Expected 300 paired + 300 snapshots; got {len(paired)} + {len(snap)}."':
            'f"Expected 180 paired + 180 snapshots; got {len(paired)} + {len(snap)}."',
        'if int((merged["_merge"] == "both").sum()) != 300:': 'if int((merged["_merge"] == "both").sum()) != 180:',
        '"Prospective snapshot/outcome merge did not match 300/300."':
            '"Prospective snapshot/outcome merge did not match 180/180."',
        '"n_episodes": 300': '"n_episodes": 180',
    }

    for old, new in replacements.items():
        if old not in text:
            raise RuntimeError(f"Missing expected 10B text:\n{old}")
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
    text = replace_assignment(text, "NEW_SEEDS", "[" + ", ".join(map(str, DEV_SEEDS)) + "]")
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
        '"expected_total_episodes": 180',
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


def context_weights(df, name):
    w = np.ones(len(df), dtype=float)
    f1 = df["failure1"].astype(str)
    f2 = df["failure2"].astype(str)

    if name == "BASELINE_EQUAL":
        return w
    if name == "JAM_FIRST_X3":
        w[f1 == "TRANSIENT_ACTUATOR_JAM"] = 3.0
        return w
    if name == "IK_FIRST_X3":
        w[f1 == "TRANSIENT_IK_FAILURE"] = 3.0
        return w
    if name == "OBJECT_LOSS_FIRST_X3":
        w[f1 == "POST_GRASP_OBJECT_LOSS"] = 3.0
        return w
    if name == "JAM_THEN_IK_X5":
        mask = (f1 == "TRANSIENT_ACTUATOR_JAM") & (f2 == "TRANSIENT_IK_FAILURE")
        w[mask] = 5.0
        return w
    if name == "IK_THEN_JAM_X5":
        mask = (f1 == "TRANSIENT_IK_FAILURE") & (f2 == "TRANSIENT_ACTUATOR_JAM")
        w[mask] = 5.0
        return w
    raise ValueError(name)


def weighted_mean(x, w):
    return float(np.average(np.asarray(x, dtype=float), weights=w))


def effective_n(w):
    w = np.asarray(w, dtype=float)
    return float((w.sum() ** 2) / np.sum(w ** 2))


def main():
    if not PROTOCOL6.exists():
        raise FileNotFoundError(PROTOCOL6)

    proto = json.loads(PROTOCOL6.read_text(encoding="utf-8"))
    if proto.get("status") != "STAGE6_OPEN_WORLD_PROTOCOL_PREREGISTERED":
        raise RuntimeError("Stage6 protocol status mismatch.")
    if proto.get("development_seeds") != DEV_SEEDS:
        raise RuntimeError("Stage6 development seed mismatch.")

    final_seeds = proto["reserved_final_prospective_seeds"]
    if any(s in DEV_SEEDS for s in final_seeds):
        raise RuntimeError("Development/final seed overlap.")

    for p in [BASE10B, BASE14G, STAGE4_MODEL, GATE_MODEL]:
        if not p.exists():
            raise FileNotFoundError(p)

    print("=" * 126)
    print("STAGE 6A-02: CONTEXT-SHIFT HEADROOM AUDIT")
    print("=" * 126)
    print("Development seeds only:", DEV_SEEDS)
    print("Reserved final Stage6 seeds touched: NO")
    print("Known failure families only: YES")
    print("Stage5 parameters retuned: NO")
    print()
    print("Predeclared contexts:")
    for c in CONTEXTS:
        print(f"  {c['name']}: {c['description']}")
    print()

    try:
        patch_10b()
        patch_14g()

        if CLONE_ROOT.exists():
            shutil.rmtree(CLONE_ROOT)

        for p in [
            JSONL_PATH, FLAT_PATH, MERGED_PATH, PER_SEED_PATH,
            STATS_PATH, SUMMARY_PATH, STDOUT_PATH, SEED_MANIFEST_PATH,
            SLIP_LOG, GENERATOR_MANIFEST, GENERATOR_SUMMARY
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
            raise RuntimeError(f"Stage6A-02 generator failed with code {proc.returncode}")

        df = pd.read_csv(MERGED_PATH)
        if len(df) != N_EXPECTED:
            raise RuntimeError(f"Expected {N_EXPECTED} development rows; got {len(df)}")

        keep = pd.to_numeric(df["15J_success"], errors="raise").astype(int).to_numpy()
        replan = pd.to_numeric(df["15K_v2_success"], errors="raise").astype(int).to_numpy()
        oracle = np.maximum(keep, replan)

        Xraw = np.column_stack([
            pd.to_numeric(df[DP_FEATURES[f]], errors="raise").astype(float).to_numpy()
            for f in FEATURES
        ])
        Xraw[:, 0] = np.clip(Xraw[:, 0] + BEST3_OFFSET, 0.0, 1.0)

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

        stage4_choice = stage4_predict(joblib.load(STAGE4_MODEL), Xraw, stage3_choice)

        stage3_success = np.where(stage3_choice == "REPLAN", replan, keep)
        stage4_success = np.where(stage4_choice == "REPLAN", replan, keep)

        detail = df[
            ["seed_set", "seed_base", "seed", "failure1", "failure2", "failure3"]
        ].copy()

        detail["always_keep_success"] = keep
        detail["always_replan_success"] = replan
        detail["stage3_choice"] = stage3_choice
        detail["stage3_success"] = stage3_success
        detail["stage4_choice"] = stage4_choice
        detail["stage4_success"] = stage4_success
        detail["oracle_success"] = oracle

        rows = []

        for c in CONTEXTS:
            name = c["name"]
            w = context_weights(detail, name)

            s3 = weighted_mean(stage3_success, w)
            s4 = weighted_mean(stage4_success, w)
            o = weighted_mean(oracle, w)
            k = weighted_mean(keep, w)
            r = weighted_mean(replan, w)
            neff = effective_n(w)
            gap_pp = 100.0 * (o - s4)

            qualifies = bool(
                o >= MIN_ORACLE and
                gap_pp >= MIN_HEADROOM_PP and
                neff >= MIN_EFFECTIVE_N
            )

            rows.append({
                "context": name,
                "description": c["description"],
                "weighted_always_keep": k,
                "weighted_always_replan": r,
                "weighted_stage3": s3,
                "weighted_stage4": s4,
                "weighted_oracle": o,
                "stage4_to_oracle_headroom_pp": gap_pp,
                "effective_n": neff,
                "max_weight": float(np.max(w)),
                "qualifies": qualifies,
            })

            detail[f"weight_{name}"] = w

        summary = pd.DataFrame(rows)

        qualifying = summary[
            (summary["qualifies"]) &
            (summary["context"] != "BASELINE_EQUAL")
        ].copy()

        selected = None

        if not qualifying.empty:
            qualifying = qualifying.sort_values(
                ["stage4_to_oracle_headroom_pp", "effective_n", "context"],
                ascending=[False, False, True],
            )
            best = qualifying.iloc[0]

            selected = {
                "context": str(best["context"]),
                "description": str(best["description"]),
                "weighted_stage4": float(best["weighted_stage4"]),
                "weighted_oracle": float(best["weighted_oracle"]),
                "stage4_to_oracle_headroom_pp": float(best["stage4_to_oracle_headroom_pp"]),
                "effective_n": float(best["effective_n"]),
                "selection_rule": (
                    "Among non-baseline qualifying contexts: largest "
                    "Stage4-to-oracle headroom, then largest effective N, "
                    "then alphabetical context name."
                ),
            }

        manifest = {
            "experiment": "Stage6 6A-02 context-shift headroom audit",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "development_seeds": DEV_SEEDS,
            "reserved_final_seeds_used": False,
            "known_failure_families_only": True,
            "stage5_parameters_changed": False,
            "qualification": {
                "minimum_oracle_success": MIN_ORACLE,
                "minimum_stage4_to_oracle_headroom_pp": MIN_HEADROOM_PP,
                "minimum_effective_n": MIN_EFFECTIVE_N,
            },
            "selected_context": selected,
            "results": summary.to_dict(orient="records"),
            "status": (
                "SELECTED_STAGE6A_CONTEXT_SHIFT"
                if selected is not None
                else "NO_STAGE6A_CONTEXT_SHIFT_QUALIFIED"
            ),
        }

        OUT_EP.parent.mkdir(parents=True, exist_ok=True)
        OUT_SELECTED.parent.mkdir(parents=True, exist_ok=True)

        detail.to_csv(OUT_EP, index=False)
        summary.to_csv(OUT_CONTEXT, index=False)
        OUT_SELECTED.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        print("\n" + "=" * 126)
        print("CONTEXT-SHIFT HEADROOM RESULTS")
        print("=" * 126)
        print(summary.to_string(index=False))
        print()

        if selected is None:
            print("STATUS: NO_STAGE6A_CONTEXT_SHIFT_QUALIFIED")
            print("Next: do not touch final seeds; define a stronger development-only context shift.")
        else:
            print("SELECTED STAGE 6A CONTEXT SHIFT")
            print(f"  context:       {selected['context']}")
            print(f"  Stage4:        {selected['weighted_stage4']:.3%}")
            print(f"  oracle:        {selected['weighted_oracle']:.3%}")
            print(f"  headroom:      {selected['stage4_to_oracle_headroom_pp']:.2f} pp")
            print(f"  effective n:   {selected['effective_n']:.1f}")
            print()
            print(
                "Next: use this frozen development context in 6A-03 "
                "to compare cold-start Stage5 versus transferred prior memory."
            )

        print()
        print("Saved:", OUT_EP)
        print("Saved:", OUT_CONTEXT)
        print("Saved:", OUT_SELECTED)

    finally:
        for p in [TEMP10B, TEMP14G]:
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass


if __name__ == "__main__":
    main()
