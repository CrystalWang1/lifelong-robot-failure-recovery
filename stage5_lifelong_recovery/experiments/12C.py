from __future__ import annotations

import importlib.util
import json
import math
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
STAGE5 = Path(r"C:\robot_research\robot_recovery_stage5_lifelong_recovery")

BASE10B = STAGE3 / "experiments" / "10B_prospective_frozen_gate_validation.py"
BASE14G = STAGE3 / "experiments" / "14G_true_ood_slip_frozen_gate_validation.py"

TEMP10B = STAGE3 / "experiments" / "_stage5a12_final_10B_600_TEMP.py"
TEMP14G = STAGE3 / "experiments" / "_stage5a12_final_14G_600_TEMP.py"

RULE_FREEZE = STAGE5 / "config" / "experiment5A11_final_rule_freeze.json"
PROTOCOL = STAGE5 / "config" / "experiment5A11_final_prospective_protocol.json"
STAGE4_MODEL = STAGE4 / "models" / "experiment09_frozen_observable_knn5.joblib"

CLONE_ROOT = STAGE5 / "_experiment5A12_final_stage2_clone"

JSONL_PATH = STAGE5 / "results" / "experiment5A12_final_decision_snapshots.jsonl"
FLAT_PATH = STAGE5 / "data" / "experiment5A12_final_decision_points.csv"
MERGED10B_PATH = STAGE5 / "data" / "experiment5A12_final_paired_with_stage3_gate.csv"
PER_SEED10B_PATH = STAGE5 / "results" / "experiment5A12_final_stage3_per_seed.csv"
STATS10B_PATH = STAGE5 / "results" / "experiment5A12_final_stage3_paired_tests.csv"
SUMMARY10B_PATH = STAGE5 / "results" / "experiment5A12_final_stage3_summary.json"
STDOUT10B_PATH = STAGE5 / "results" / "experiment5A12_final_15L_stdout.txt"
SEED_MANIFEST10B_PATH = STAGE5 / "results" / "experiment5A12_final_seed_manifest.json"

SLIP_LOG = STAGE5 / "results" / "experiment5A12_final_runtime_slip_log.jsonl"
GENERATOR_MANIFEST = STAGE5 / "results" / "experiment5A12_final_generator_manifest.json"
GENERATOR_SUMMARY = STAGE5 / "results" / "experiment5A12_final_generator_summary.json"

OUT_EP = STAGE5 / "results" / "experiment5A12_final_continual_episodes.csv"
OUT_CURVE = STAGE5 / "results" / "experiment5A12_final_learning_curve.csv"
OUT_PER_SEED = STAGE5 / "results" / "experiment5A12_final_per_seed.csv"
OUT_PAIRED = STAGE5 / "results" / "experiment5A12_final_paired_tests.csv"
OUT_SUMMARY = STAGE5 / "results" / "experiment5A12_final_summary.json"

FINAL_SEEDS = [
    4030027, 4130027, 4230027, 4330027, 4430027,
    4530027, 4630027, 4730027, 4830027, 4930027,
]
N_EXPECTED = 600
OOD_MIN = 0.17
OOD_MAX = 0.21
BEST3_OFFSET = -0.20
LOCAL_RADIUS = 0.50
MIN_FAILURES = 3
CHECKPOINTS = [0, 10, 25, 50, 100, 200, 300, 450, 600]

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
    replacement = f"{name} = {expr}"
    new, n = re.subn(
        pat,
        lambda _m: replacement,
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if n != 1:
        raise RuntimeError(f"Could not patch assignment {name}.")
    return new


def patch_10b():
    text = BASE10B.read_text(encoding="utf-8")

    # Output redirection.
    for name, path in [
        ("CLONE_ROOT", CLONE_ROOT),
        ("JSONL_PATH", JSONL_PATH),
        ("FLAT_PATH", FLAT_PATH),
        ("MERGED_PATH", MERGED10B_PATH),
        ("PER_SEED_PATH", PER_SEED10B_PATH),
        ("STATS_PATH", STATS10B_PATH),
        ("SUMMARY_PATH", SUMMARY10B_PATH),
        ("STDOUT_PATH", STDOUT10B_PATH),
        ("SEED_MANIFEST_PATH", SEED_MANIFEST10B_PATH),
    ]:
        text = replace_assignment(text, name, f'Path(r"{path}")')

    final_list = "[" + ", ".join(map(str, FINAL_SEEDS)) + "]"
    text = replace_assignment(text, "NEW_SEED_BASES", final_list)

    # Targeted 300 -> 600 assumptions and 5 -> 10 metadata.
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
            raise RuntimeError(f"Could not locate required 10B text:\n{old}")
        text = text.replace(old, new, 1)

    TEMP10B.write_text(text, encoding="utf-8")


def patch_14g():
    text = BASE14G.read_text(encoding="utf-8")

    # Load the temporary final 10B.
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
        "[" + ", ".join(map(str, FINAL_SEEDS)) + "]",
    )
    text = replace_assignment(text, "CLONE", f'Path(r"{CLONE_ROOT}")')
    text = replace_assignment(text, "SLIP_LOG", f'Path(r"{SLIP_LOG}")')

    # Keep Stage 5 final generator artifacts out of Stage 3's completed outputs.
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

    # Metadata only.
    text = text.replace(
        '"expected_total_episodes": 300',
        '"expected_total_episodes": 600',
        1,
    )

    TEMP14G.write_text(text, encoding="utf-8")


def exact_mcnemar(a, b):
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    a_only = int(((a == 1) & (b == 0)).sum())
    b_only = int(((a == 0) & (b == 1)).sum())
    n = a_only + b_only

    if n == 0:
        p = 1.0
    else:
        k = min(a_only, b_only)
        tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
        p = min(1.0, 2.0 * tail)

    return {
        "a_only_success": a_only,
        "b_only_success": b_only,
        "discordant_pairs": n,
        "mcnemar_exact_two_sided_p": p,
    }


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

        kw = float(w[ymem[idx] == "KEEP"].sum())
        rw = float(w[ymem[idx] == "REPLAN"].sum())

        if np.isclose(kw, rw):
            pred.append(str(fallback[i]))
        else:
            pred.append("KEEP" if kw > rw else "REPLAN")

    return np.asarray(pred, dtype=object), Z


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


def opposite(action):
    return "REPLAN" if action == "KEEP" else "KEEP"


def validate_freeze():
    freeze = json.loads(RULE_FREEZE.read_text(encoding="utf-8"))
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))

    fr = freeze["frozen_rule"]
    assert abs(float(fr["selected_observation_shift"]["offset"]) - BEST3_OFFSET) < 1e-12
    assert abs(float(fr["continual_override"]["local_radius"]) - LOCAL_RADIUS) < 1e-12
    assert int(fr["continual_override"]["minimum_prior_verified_failures"]) == MIN_FAILURES

    assert protocol["final_seed_bases"] == FINAL_SEEDS
    assert int(protocol["planned_total_episodes"]) == N_EXPECTED


def run_generator():
    patch_10b()
    patch_14g()

    if CLONE_ROOT.exists():
        shutil.rmtree(CLONE_ROOT)

    for p in [
        JSONL_PATH, FLAT_PATH, MERGED10B_PATH, PER_SEED10B_PATH,
        STATS10B_PATH, SUMMARY10B_PATH, STDOUT10B_PATH,
        SEED_MANIFEST10B_PATH, SLIP_LOG, GENERATOR_MANIFEST,
        GENERATOR_SUMMARY,
    ]:
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            p.unlink()

    print("\nRunning FINAL 600-episode prospective generator...\n")
    proc = subprocess.run(
        [
            sys.executable,
            str(TEMP14G),
            "--force-rerun",
        ],
        cwd=str(STAGE3),
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Final prospective generator failed with code {proc.returncode}."
        )


def main():
    if OUT_SUMMARY.exists():
        raise RuntimeError(
            f"Completed final Stage5A output already exists:\n{OUT_SUMMARY}\n"
            "Do not overwrite or rerun the completed final prospective test."
        )

    for p in [BASE10B, BASE14G, RULE_FREEZE, PROTOCOL, STAGE4_MODEL]:
        if not p.exists():
            raise FileNotFoundError(p)

    validate_freeze()

    print("=" * 124)
    print("STAGE 5A-12: FINAL PROSPECTIVE FACTUAL-ONLY CONTINUAL-LEARNING TEST")
    print("=" * 124)
    print("FROZEN BEFORE OUTCOMES")
    print(f"  best3_p observation shift:  {BEST3_OFFSET:+.2f}")
    print(f"  local radius:               {LOCAL_RADIUS:.2f}")
    print(f"  prior failures required:    {MIN_FAILURES}")
    print(f"  physical slip regime:       {OOD_MIN:.2f}-{OOD_MAX:.2f} m")
    print(f"  final seed bases:           {FINAL_SEEDS}")
    print(f"  planned episodes:           {N_EXPECTED}")
    print("  post-test tuning permitted: NO")
    print()

    try:
        run_generator()

        paired = pd.read_csv(MERGED10B_PATH)
        if len(paired) != N_EXPECTED:
            raise RuntimeError(f"Expected {N_EXPECTED} merged rows; got {len(paired)}.")

        # Frozen Stage3 choice from 10B.
        stage3_choice = paired["frozen_gate_choice"].astype(str).to_numpy()

        # Apply the frozen observation shift to exactly the decision-time features.
        Xraw = np.column_stack([
            pd.to_numeric(paired[DP_FEATURES[f]], errors="raise").astype(float).to_numpy()
            for f in FEATURES
        ])
        Xraw[:, FEATURES.index("best3_p")] = np.clip(
            Xraw[:, FEATURES.index("best3_p")] + BEST3_OFFSET,
            0.0, 1.0,
        )

        keep = pd.to_numeric(paired["15J_success"], errors="raise").astype(int).to_numpy()
        replan = pd.to_numeric(paired["15K_v2_success"], errors="raise").astype(int).to_numpy()
        oracle = np.maximum(keep, replan)

        # Stage3 under shifted observation, using the frozen Stage3 pipeline.
        # The 10B gate output is from unshifted raw snapshot, so recompute with the
        # frozen model after the preregistered best3_p shift.
        gate_path = STAGE3 / "models" / "experiment10A_frozen_compact_gate.joblib"
        gate = joblib.load(gate_path)
        gate_df = pd.DataFrame({
            "dp_local_best3_p": Xraw[:, 0],
            "dp_local_s2_last_action_changed_state": Xraw[:, 1],
            "dp_local_s2_state_change_magnitude": Xraw[:, 2],
            "dp_local_s2_ik_failed": Xraw[:, 3],
            "dp_local_s2_estimated_shift_m_filled": Xraw[:, 4],
        })
        gate_df = gate_df[list(gate["features"])]
        gp = gate["pipeline"].predict_proba(gate_df)[:, 1]
        stage3_choice = np.where(
            gp >= float(gate["decision_threshold"]),
            "REPLAN", "KEEP"
        )
        stage3_success = np.where(stage3_choice == "REPLAN", replan, keep)

        # Frozen Stage4 baseline under the same shifted observation.
        mem = joblib.load(STAGE4_MODEL)
        stage4_choice, Z = stage4_predict(mem, Xraw, stage3_choice)
        stage4_success = np.where(stage4_choice == "REPLAN", replan, keep)

        # Frozen Stage5 factual-only continual rule.
        Xdep = np.empty((0, len(FEATURES)), dtype=float)
        Adep = np.array([], dtype=object)
        Rdep = np.array([], dtype=int)

        stage5_choice = []
        stage5_success = []
        overrides = []
        base_fail_counts = []
        base_success_counts = []
        alt_fail_counts = []

        curve_rows = [{
            "episodes_seen": 0,
            "stage3_cumulative_success": np.nan,
            "stage4_cumulative_success": np.nan,
            "stage5_cumulative_success": np.nan,
            "oracle_cumulative_success": np.nan,
            "deployment_memory_rows": 0,
            "overrides_so_far": 0,
        }]

        c3 = c4 = c5 = co = 0
        nover = 0

        episode_rows = []

        for i in range(N_EXPECTED):
            q = Z[i]
            baseline = str(stage4_choice[i])
            alt = opposite(baseline)

            _, bfail, bsucc = local_evidence(q, Xdep, Adep, Rdep, baseline)
            _, afail, _ = local_evidence(q, Xdep, Adep, Rdep, alt)

            override = (
                bfail >= MIN_FAILURES
                and bsucc == 0
                and afail < MIN_FAILURES
            )
            choice = alt if override else baseline
            factual = int(replan[i] if choice == "REPLAN" else keep[i])

            # Update only after execution + verification.
            Xdep = np.vstack([Xdep, q.reshape(1, -1)])
            Adep = np.append(Adep, choice)
            Rdep = np.append(Rdep, factual)

            stage5_choice.append(choice)
            stage5_success.append(factual)
            overrides.append(bool(override))
            base_fail_counts.append(bfail)
            base_success_counts.append(bsucc)
            alt_fail_counts.append(afail)

            c3 += int(stage3_success[i])
            c4 += int(stage4_success[i])
            c5 += factual
            co += int(oracle[i])
            nover += int(override)

            episode_rows.append({
                "episode_index": i + 1,
                "seed_set": paired["seed_set"].iloc[i],
                "seed_base": paired["seed_base"].iloc[i],
                "seed": paired["seed"].iloc[i],
                "failure1": paired["failure1"].iloc[i],
                "failure2": paired["failure2"].iloc[i],
                "failure3": paired["failure3"].iloc[i],
                "stage3_choice": stage3_choice[i],
                "stage3_success": int(stage3_success[i]),
                "stage4_choice": baseline,
                "stage4_success": int(stage4_success[i]),
                "stage5_choice": choice,
                "stage5_success": factual,
                "oracle_success": int(oracle[i]),
                "override": bool(override),
                "prior_local_baseline_failures": bfail,
                "prior_local_baseline_successes": bsucc,
                "prior_local_alternate_failures": afail,
                "deployment_memory_rows_after_update": i + 1,
            })

            n = i + 1
            if n in CHECKPOINTS:
                curve_rows.append({
                    "episodes_seen": n,
                    "stage3_cumulative_success": c3 / n,
                    "stage4_cumulative_success": c4 / n,
                    "stage5_cumulative_success": c5 / n,
                    "oracle_cumulative_success": co / n,
                    "deployment_memory_rows": n,
                    "overrides_so_far": nover,
                })

        ep = pd.DataFrame(episode_rows)
        curve = pd.DataFrame(curve_rows)

        stage5_success = np.asarray(stage5_success, dtype=int)

        paired_tests = []
        for name, base in [
            ("stage5_vs_stage4", stage4_success),
            ("stage5_vs_stage3", stage3_success),
        ]:
            x = exact_mcnemar(stage5_success, base)
            x["comparison"] = name
            paired_tests.append(x)
        paired_tests = pd.DataFrame(paired_tests)

        per_seed = (
            ep.groupby(["seed_set", "seed_base"])
            .agg(
                n=("episode_index", "size"),
                stage3_success=("stage3_success", "mean"),
                stage4_success=("stage4_success", "mean"),
                stage5_success=("stage5_success", "mean"),
                oracle_success=("oracle_success", "mean"),
                overrides=("override", "sum"),
            )
            .reset_index()
        )

        rates = {
            "always_keep_success": float(keep.mean()),
            "always_replan_success": float(replan.mean()),
            "stage3_shifted_success": float(stage3_success.mean()),
            "stage4_shifted_success": float(stage4_success.mean()),
            "stage5_continual_success": float(stage5_success.mean()),
            "oracle_success": float(oracle.mean()),
        }

        helpful = int(
            ((stage5_success == 1) & (stage4_success == 0)).sum()
        )
        harmful = int(
            ((stage5_success == 0) & (stage4_success == 1)).sum()
        )

        summary = {
            "experiment": "Stage5 5A-12 final prospective factual-only continual-learning test",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "status": "PASS_FINAL_PROSPECTIVE_TEST",
            "final_seed_bases": FINAL_SEEDS,
            "n_episodes": N_EXPECTED,
            "frozen_rule": {
                "best3_p_offset": BEST3_OFFSET,
                "local_radius": LOCAL_RADIUS,
                "minimum_prior_verified_failures": MIN_FAILURES,
                "factual_update_only_after_verification": True,
            },
            "results": {
                **rates,
                "stage5_gain_vs_stage4_pp":
                    100 * (rates["stage5_continual_success"] - rates["stage4_shifted_success"]),
                "stage5_gap_to_oracle_pp":
                    100 * (rates["oracle_success"] - rates["stage5_continual_success"]),
                "n_overrides": int(np.sum(overrides)),
                "helpful_overrides_vs_stage4": helpful,
                "harmful_overrides_vs_stage4": harmful,
            },
            "paired_tests": paired_tests.to_dict(orient="records"),
            "per_seed": per_seed.to_dict(orient="records"),
            "learning_curve": curve.to_dict(orient="records"),
            "integrity": {
                "rule_frozen_before_final_test": True,
                "final_seeds_reserved_before_final_test": True,
                "no_counterfactual_used_for_online_updates": True,
                "no_future_episode_information_used": True,
                "no_post_test_tuning": True,
            },
        }

        OUT_EP.parent.mkdir(parents=True, exist_ok=True)
        ep.to_csv(OUT_EP, index=False)
        curve.to_csv(OUT_CURVE, index=False)
        per_seed.to_csv(OUT_PER_SEED, index=False)
        paired_tests.to_csv(OUT_PAIRED, index=False)
        OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print("\n" + "=" * 124)
        print("FINAL STAGE 5A RESULTS")
        print("=" * 124)
        print(f"Always KEEP:             {rates['always_keep_success']:.3%}")
        print(f"Always REPLAN:           {rates['always_replan_success']:.3%}")
        print(f"Frozen Stage3 shifted:   {rates['stage3_shifted_success']:.3%}")
        print(f"Frozen Stage4 shifted:   {rates['stage4_shifted_success']:.3%}")
        print(f"Stage5 continual:        {rates['stage5_continual_success']:.3%}")
        print(f"Oracle ceiling:          {rates['oracle_success']:.3%}")
        print(
            f"Stage5 gain vs Stage4:   "
            f"{100*(rates['stage5_continual_success']-rates['stage4_shifted_success']):+.2f} pp"
        )
        print(
            f"Stage5 gap to oracle:    "
            f"{100*(rates['oracle_success']-rates['stage5_continual_success']):.2f} pp"
        )
        print(f"Overrides:               {int(np.sum(overrides))}")
        print(f"Helpful vs Stage4:       {helpful}")
        print(f"Harmful vs Stage4:       {harmful}")
        print()
        print("PAIRED TESTS")
        print(paired_tests.to_string(index=False))
        print()
        print("LEARNING CURVE")
        print(curve.to_string(index=False))
        print()
        print("Saved:", OUT_EP)
        print("Saved:", OUT_CURVE)
        print("Saved:", OUT_PER_SEED)
        print("Saved:", OUT_PAIRED)
        print("Saved:", OUT_SUMMARY)
        print()
        print("STATUS: PASS_FINAL_PROSPECTIVE_TEST")
        print("The frozen Stage 5A rule must not be retuned on these final outcomes.")

    finally:
        for p in [TEMP10B, TEMP14G]:
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass


if __name__ == "__main__":
    main()
