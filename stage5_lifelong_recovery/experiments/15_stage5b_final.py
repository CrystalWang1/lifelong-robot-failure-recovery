from __future__ import annotations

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

TEMP10B = STAGE3 / "experiments" / "_stage5b03_final_10B_600_TEMP.py"
TEMP14G = STAGE3 / "experiments" / "_stage5b03_final_14G_600_TEMP.py"

FREEZE_5A = STAGE5 / "config" / "experiment5A11_final_rule_freeze.json"
FREEZE_5B = STAGE5 / "config" / "experiment5B02_final_memory_rule_freeze.json"
PROTOCOL_5B = STAGE5 / "config" / "experiment5B02_final_prospective_protocol.json"

STAGE4_MODEL = STAGE4 / "models" / "experiment09_frozen_observable_knn5.joblib"
GATE_MODEL = STAGE3 / "models" / "experiment10A_frozen_compact_gate.joblib"

CLONE_ROOT = STAGE5 / "_experiment5B03_final_stage2_clone"

JSONL_PATH = STAGE5 / "results" / "experiment5B03_final_decision_snapshots.jsonl"
FLAT_PATH = STAGE5 / "data" / "experiment5B03_final_decision_points.csv"
MERGED10B_PATH = STAGE5 / "data" / "experiment5B03_final_paired_with_stage3_gate.csv"
PER_SEED10B_PATH = STAGE5 / "results" / "experiment5B03_final_stage3_per_seed.csv"
STATS10B_PATH = STAGE5 / "results" / "experiment5B03_final_stage3_paired_tests.csv"
SUMMARY10B_PATH = STAGE5 / "results" / "experiment5B03_final_stage3_summary.json"
STDOUT10B_PATH = STAGE5 / "results" / "experiment5B03_final_15L_stdout.txt"
SEED_MANIFEST10B_PATH = STAGE5 / "results" / "experiment5B03_final_seed_manifest.json"

SLIP_LOG = STAGE5 / "results" / "experiment5B03_final_runtime_slip_log.jsonl"
GENERATOR_MANIFEST = STAGE5 / "results" / "experiment5B03_final_generator_manifest.json"
GENERATOR_SUMMARY = STAGE5 / "results" / "experiment5B03_final_generator_summary.json"

OUT_EP = STAGE5 / "results" / "experiment5B03_final_bounded_memory_episodes.csv"
OUT_CURVE = STAGE5 / "results" / "experiment5B03_final_learning_curve.csv"
OUT_PER_SEED = STAGE5 / "results" / "experiment5B03_final_per_seed.csv"
OUT_PAIRED = STAGE5 / "results" / "experiment5B03_final_paired_tests.csv"
OUT_SUMMARY = STAGE5 / "results" / "experiment5B03_final_summary.json"

FINAL_SEEDS = [
    6030027, 6130027, 6230027, 6330027, 6430027,
    6530027, 6630027, 6730027, 6830027, 6930027,
]

N_EXPECTED = 600
OOD_MIN = 0.17
OOD_MAX = 0.21
BEST3_OFFSET = -0.20
LOCAL_RADIUS = 0.50
MIN_FAILURES = 3
MEMORY_BUDGET = 100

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

    text = replace_assignment(
        text,
        "NEW_SEED_BASES",
        "[" + ", ".join(map(str, FINAL_SEEDS)) + "]",
    )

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

        keep_w = float(w[ymem[idx] == "KEEP"].sum())
        replan_w = float(w[ymem[idx] == "REPLAN"].sum())

        if np.isclose(keep_w, replan_w):
            pred.append(str(fallback[i]))
        else:
            pred.append("KEEP" if keep_w > replan_w else "REPLAN")

    return np.asarray(pred, dtype=object), Z


def opposite(action):
    return "REPLAN" if action == "KEEP" else "KEEP"


def local_evidence(q, X, actions, rewards, action):
    idx = np.flatnonzero(actions == action)
    if len(idx) == 0:
        return 0, 0, 0

    d = np.sqrt(((X[idx] - q) ** 2).sum(axis=1))
    local = d <= LOCAL_RADIUS

    if not np.any(local):
        return 0, 0, 0

    rr = rewards[idx][local]
    return (
        int(len(rr)),
        int(np.sum(rr == 0)),
        int(np.sum(rr == 1)),
    )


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
                oldest_idx = idx[np.argmin(timestamps[idx])]
                candidates.append(oldest_idx)

        if not candidates:
            raise RuntimeError("No consolidation candidate found.")

        evict = min(candidates, key=lambda i: timestamps[i])

        keep_mask = np.ones(len(X), dtype=bool)
        keep_mask[evict] = False

        X = X[keep_mask]
        actions = actions[keep_mask]
        rewards = rewards[keep_mask]
        timestamps = timestamps[keep_mask]
        removed += 1

    return X, actions, rewards, timestamps, removed


def validate_freeze():
    f5a = json.loads(FREEZE_5A.read_text(encoding="utf-8"))
    f5b = json.loads(FREEZE_5B.read_text(encoding="utf-8"))
    proto = json.loads(PROTOCOL_5B.read_text(encoding="utf-8"))

    fr = f5a["frozen_rule"]

    assert abs(float(fr["selected_observation_shift"]["offset"]) - BEST3_OFFSET) < 1e-12
    assert abs(float(fr["continual_override"]["local_radius"]) - LOCAL_RADIUS) < 1e-12
    assert int(fr["continual_override"]["minimum_prior_verified_failures"]) == MIN_FAILURES

    br = f5b["bounded_memory_rule"]
    assert br["strategy"] == "STRATIFIED_ACTION_OUTCOME"
    assert int(br["memory_budget"]) == MEMORY_BUDGET

    assert proto["fresh_seed_bases"] == FINAL_SEEDS
    assert int(proto["planned_total_episodes"]) == N_EXPECTED


def run_generator():
    patch_10b()
    patch_14g()

    if CLONE_ROOT.exists():
        shutil.rmtree(CLONE_ROOT)

    for p in [
        JSONL_PATH,
        FLAT_PATH,
        MERGED10B_PATH,
        PER_SEED10B_PATH,
        STATS10B_PATH,
        SUMMARY10B_PATH,
        STDOUT10B_PATH,
        SEED_MANIFEST10B_PATH,
        SLIP_LOG,
        GENERATOR_MANIFEST,
        GENERATOR_SUMMARY,
    ]:
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            p.unlink()

    print("\nRunning FINAL 5B 600-episode prospective generator...\n")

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
            f"Final 5B prospective generator failed with code {proc.returncode}."
        )


def main():
    if OUT_SUMMARY.exists():
        raise RuntimeError(
            f"Completed final 5B output already exists:\n{OUT_SUMMARY}\n"
            "Do not overwrite or rerun the completed final prospective 5B test."
        )

    for p in [
        BASE10B,
        BASE14G,
        FREEZE_5A,
        FREEZE_5B,
        PROTOCOL_5B,
        STAGE4_MODEL,
        GATE_MODEL,
    ]:
        if not p.exists():
            raise FileNotFoundError(p)

    validate_freeze()

    print("=" * 126)
    print("STAGE 5B-03: FINAL PROSPECTIVE BOUNDED-MEMORY VALIDATION")
    print("=" * 126)
    print("FROZEN BEFORE OUTCOMES")
    print(f"  best3_p observation shift:    {BEST3_OFFSET:+.2f}")
    print(f"  Stage5A local radius:         {LOCAL_RADIUS:.2f}")
    print(f"  Stage5A failure threshold:    {MIN_FAILURES}")
    print("  Stage5B strategy:             STRATIFIED_ACTION_OUTCOME")
    print(f"  Stage5B deployment budget:    {MEMORY_BUDGET}")
    print(f"  physical slip regime:         {OOD_MIN:.2f}-{OOD_MAX:.2f} m")
    print(f"  fresh 5B seed bases:          {FINAL_SEEDS}")
    print(f"  planned episodes:             {N_EXPECTED}")
    print("  post-test tuning permitted:   NO")
    print()

    try:
        run_generator()

        paired = pd.read_csv(MERGED10B_PATH)

        if len(paired) != N_EXPECTED:
            raise RuntimeError(
                f"Expected {N_EXPECTED} final 5B rows; got {len(paired)}."
            )

        keep = pd.to_numeric(
            paired["15J_success"], errors="raise"
        ).astype(int).to_numpy()

        replan = pd.to_numeric(
            paired["15K_v2_success"], errors="raise"
        ).astype(int).to_numpy()

        oracle = np.maximum(keep, replan)

        Xraw = np.column_stack([
            pd.to_numeric(
                paired[DP_FEATURES[f]],
                errors="raise",
            ).astype(float).to_numpy()
            for f in FEATURES
        ])

        Xraw[:, 0] = np.clip(
            Xraw[:, 0] + BEST3_OFFSET,
            0.0,
            1.0,
        )

        # Frozen Stage3 under the preregistered shifted observation.
        gate = joblib.load(GATE_MODEL)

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
            "REPLAN",
            "KEEP",
        )

        stage3_success = np.where(
            stage3_choice == "REPLAN",
            replan,
            keep,
        )

        # Frozen Stage4 baseline.
        mem = joblib.load(STAGE4_MODEL)
        stage4_choice, Z = stage4_predict(
            mem,
            Xraw,
            stage3_choice,
        )

        stage4_success = np.where(
            stage4_choice == "REPLAN",
            replan,
            keep,
        )

        # Two deployment memories on the SAME stream:
        # 1. exact frozen unbounded Stage5A
        # 2. frozen bounded Stage5B
        X_u = np.empty((0, len(FEATURES)), dtype=float)
        A_u = np.array([], dtype=object)
        R_u = np.array([], dtype=int)
        T_u = np.array([], dtype=int)

        X_b = np.empty((0, len(FEATURES)), dtype=float)
        A_b = np.array([], dtype=object)
        R_b = np.array([], dtype=int)
        T_b = np.array([], dtype=int)

        rows = []

        c3 = c4 = cu = cb = co = 0
        over_u = over_b = 0
        total_evictions = 0
        max_bounded_memory = 0

        curve_rows = [{
            "episodes_seen": 0,
            "stage3_cumulative_success": np.nan,
            "stage4_cumulative_success": np.nan,
            "stage5A_unbounded_cumulative_success": np.nan,
            "stage5B_bounded_cumulative_success": np.nan,
            "oracle_cumulative_success": np.nan,
            "unbounded_memory_rows": 0,
            "bounded_memory_rows": 0,
            "bounded_total_evictions": 0,
        }]

        for i in range(N_EXPECTED):
            q = Z[i]
            baseline = str(stage4_choice[i])
            alt = opposite(baseline)

            # ---------- Stage5A UNBOUNDED ----------
            _, ufail, usuccess = local_evidence(
                q, X_u, A_u, R_u, baseline
            )
            _, ualt_fail, _ = local_evidence(
                q, X_u, A_u, R_u, alt
            )

            override_u = (
                ufail >= MIN_FAILURES
                and usuccess == 0
                and ualt_fail < MIN_FAILURES
            )

            choice_u = alt if override_u else baseline
            success_u = int(
                replan[i] if choice_u == "REPLAN" else keep[i]
            )

            X_u = np.vstack([X_u, q.reshape(1, -1)])
            A_u = np.append(A_u, choice_u)
            R_u = np.append(R_u, success_u)
            T_u = np.append(T_u, i + 1)

            # ---------- Stage5B BOUNDED ----------
            _, bfail, bsuccess = local_evidence(
                q, X_b, A_b, R_b, baseline
            )
            _, balt_fail, _ = local_evidence(
                q, X_b, A_b, R_b, alt
            )

            override_b = (
                bfail >= MIN_FAILURES
                and bsuccess == 0
                and balt_fail < MIN_FAILURES
            )

            choice_b = alt if override_b else baseline
            success_b = int(
                replan[i] if choice_b == "REPLAN" else keep[i]
            )

            X_b = np.vstack([X_b, q.reshape(1, -1)])
            A_b = np.append(A_b, choice_b)
            R_b = np.append(R_b, success_b)
            T_b = np.append(T_b, i + 1)

            X_b, A_b, R_b, T_b, evicted = consolidate_stratified(
                X_b,
                A_b,
                R_b,
                T_b,
                MEMORY_BUDGET,
            )

            total_evictions += evicted
            max_bounded_memory = max(
                max_bounded_memory,
                len(X_b),
            )

            c3 += int(stage3_success[i])
            c4 += int(stage4_success[i])
            cu += success_u
            cb += success_b
            co += int(oracle[i])

            over_u += int(override_u)
            over_b += int(override_b)

            rows.append({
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

                "stage5A_unbounded_choice": choice_u,
                "stage5A_unbounded_success": success_u,
                "stage5A_unbounded_override": bool(override_u),

                "stage5B_bounded_choice": choice_b,
                "stage5B_bounded_success": success_b,
                "stage5B_bounded_override": bool(override_b),

                "oracle_success": int(oracle[i]),

                "unbounded_memory_rows_after_update": int(len(X_u)),
                "bounded_memory_rows_after_consolidation": int(len(X_b)),
                "bounded_evictions_this_episode": int(evicted),
                "bounded_total_evictions": int(total_evictions),

                "bounded_keep_success_mem": int(
                    np.sum((A_b == "KEEP") & (R_b == 1))
                ),
                "bounded_keep_failure_mem": int(
                    np.sum((A_b == "KEEP") & (R_b == 0))
                ),
                "bounded_replan_success_mem": int(
                    np.sum((A_b == "REPLAN") & (R_b == 1))
                ),
                "bounded_replan_failure_mem": int(
                    np.sum((A_b == "REPLAN") & (R_b == 0))
                ),
            })

            n = i + 1

            if n in CHECKPOINTS:
                curve_rows.append({
                    "episodes_seen": n,
                    "stage3_cumulative_success": c3 / n,
                    "stage4_cumulative_success": c4 / n,
                    "stage5A_unbounded_cumulative_success": cu / n,
                    "stage5B_bounded_cumulative_success": cb / n,
                    "oracle_cumulative_success": co / n,
                    "unbounded_memory_rows": int(len(X_u)),
                    "bounded_memory_rows": int(len(X_b)),
                    "bounded_total_evictions": int(total_evictions),
                })

        ep = pd.DataFrame(rows)
        curve = pd.DataFrame(curve_rows)

        s3 = ep["stage3_success"].to_numpy(dtype=int)
        s4 = ep["stage4_success"].to_numpy(dtype=int)
        su = ep["stage5A_unbounded_success"].to_numpy(dtype=int)
        sb = ep["stage5B_bounded_success"].to_numpy(dtype=int)
        so = ep["oracle_success"].to_numpy(dtype=int)

        rates = {
            "always_keep_success": float(keep.mean()),
            "always_replan_success": float(replan.mean()),
            "stage3_shifted_success": float(s3.mean()),
            "stage4_shifted_success": float(s4.mean()),
            "stage5A_unbounded_success": float(su.mean()),
            "stage5B_bounded_success": float(sb.mean()),
            "oracle_success": float(so.mean()),
        }

        helpful_b_vs_stage4 = int(
            ((sb == 1) & (s4 == 0)).sum()
        )
        harmful_b_vs_stage4 = int(
            ((sb == 0) & (s4 == 1)).sum()
        )

        bounded_only_vs_unbounded = int(
            ((sb == 1) & (su == 0)).sum()
        )
        unbounded_only_vs_bounded = int(
            ((sb == 0) & (su == 1)).sum()
        )

        paired_tests = []

        for name, a, b in [
            ("stage5B_bounded_vs_stage5A_unbounded", sb, su),
            ("stage5B_bounded_vs_stage4", sb, s4),
            ("stage5B_bounded_vs_stage3", sb, s3),
        ]:
            x = exact_mcnemar(a, b)
            x["comparison"] = name
            paired_tests.append(x)

        paired_tests = pd.DataFrame(paired_tests)

        per_seed = (
            ep.groupby(["seed_set", "seed_base"])
            .agg(
                n=("episode_index", "size"),
                stage3_success=("stage3_success", "mean"),
                stage4_success=("stage4_success", "mean"),
                stage5A_unbounded_success=("stage5A_unbounded_success", "mean"),
                stage5B_bounded_success=("stage5B_bounded_success", "mean"),
                oracle_success=("oracle_success", "mean"),
                unbounded_overrides=("stage5A_unbounded_override", "sum"),
                bounded_overrides=("stage5B_bounded_override", "sum"),
            )
            .reset_index()
        )

        bounded_loss_pp = 100 * (
            rates["stage5A_unbounded_success"]
            - rates["stage5B_bounded_success"]
        )

        criteria = {
            "bounded_loss_vs_unbounded_le_1pp": bool(
                bounded_loss_pp <= 1.0 + 1e-12
            ),
            "bounded_outperforms_stage4": bool(
                rates["stage5B_bounded_success"]
                > rates["stage4_shifted_success"]
            ),
            "bounded_zero_harmful_vs_stage4": bool(
                harmful_b_vs_stage4 == 0
            ),
            "bounded_memory_never_exceeds_100": bool(
                max_bounded_memory <= MEMORY_BUDGET
            ),
        }

        pass_5b = all(criteria.values())

        summary = {
            "experiment": (
                "Stage5 5B-03 final prospective bounded-memory validation"
            ),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "status": (
                "PASS_FINAL_5B_PROSPECTIVE_TEST"
                if pass_5b
                else "FINAL_5B_PROSPECTIVE_CRITERIA_NOT_ALL_MET"
            ),
            "fresh_seed_bases": FINAL_SEEDS,
            "n_episodes": N_EXPECTED,
            "frozen_rules": {
                "best3_p_offset": BEST3_OFFSET,
                "local_radius": LOCAL_RADIUS,
                "minimum_prior_verified_failures": MIN_FAILURES,
                "bounded_memory_strategy": "STRATIFIED_ACTION_OUTCOME",
                "bounded_memory_budget": MEMORY_BUDGET,
            },
            "results": {
                **rates,
                "bounded_loss_vs_unbounded_pp": bounded_loss_pp,
                "bounded_gain_vs_stage4_pp": 100 * (
                    rates["stage5B_bounded_success"]
                    - rates["stage4_shifted_success"]
                ),
                "bounded_gap_to_oracle_pp": 100 * (
                    rates["oracle_success"]
                    - rates["stage5B_bounded_success"]
                ),
                "bounded_helpful_vs_stage4": helpful_b_vs_stage4,
                "bounded_harmful_vs_stage4": harmful_b_vs_stage4,
                "bounded_only_success_vs_unbounded": bounded_only_vs_unbounded,
                "unbounded_only_success_vs_bounded": unbounded_only_vs_bounded,
                "unbounded_final_memory_rows": int(len(X_u)),
                "bounded_final_memory_rows": int(len(X_b)),
                "bounded_max_memory_rows": int(max_bounded_memory),
                "bounded_total_evictions": int(total_evictions),
            },
            "success_criteria": criteria,
            "paired_tests": paired_tests.to_dict(orient="records"),
            "per_seed": per_seed.to_dict(orient="records"),
            "learning_curve": curve.to_dict(orient="records"),
            "integrity": {
                "5B_rule_frozen_before_outcomes": True,
                "fresh_5B_seeds_preregistered_before_outcomes": True,
                "counterfactual_not_used_for_online_updates": True,
                "consolidation_after_verified_append_only": True,
                "full_future_failure_sequence_not_used_for_decision": True,
                "post_test_tuning_permitted": False,
            },
        }

        OUT_EP.parent.mkdir(parents=True, exist_ok=True)

        ep.to_csv(OUT_EP, index=False)
        curve.to_csv(OUT_CURVE, index=False)
        per_seed.to_csv(OUT_PER_SEED, index=False)
        paired_tests.to_csv(OUT_PAIRED, index=False)

        OUT_SUMMARY.write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )

        print("\n" + "=" * 126)
        print("FINAL STAGE 5B RESULTS")
        print("=" * 126)
        print(f"Always KEEP:              {rates['always_keep_success']:.3%}")
        print(f"Always REPLAN:            {rates['always_replan_success']:.3%}")
        print(f"Frozen Stage3 shifted:    {rates['stage3_shifted_success']:.3%}")
        print(f"Frozen Stage4 shifted:    {rates['stage4_shifted_success']:.3%}")
        print(f"Stage5A unbounded:         {rates['stage5A_unbounded_success']:.3%}")
        print(f"Stage5B bounded-100:       {rates['stage5B_bounded_success']:.3%}")
        print(f"Oracle ceiling:            {rates['oracle_success']:.3%}")
        print()
        print(f"5B loss vs unbounded:      {bounded_loss_pp:+.2f} pp")
        print(
            f"5B gain vs Stage4:         "
            f"{100*(rates['stage5B_bounded_success']-rates['stage4_shifted_success']):+.2f} pp"
        )
        print(
            f"5B gap to oracle:          "
            f"{100*(rates['oracle_success']-rates['stage5B_bounded_success']):.2f} pp"
        )
        print(f"Helpful 5B vs Stage4:      {helpful_b_vs_stage4}")
        print(f"Harmful 5B vs Stage4:      {harmful_b_vs_stage4}")
        print()
        print(f"Unbounded final memory:    {len(X_u)}")
        print(f"Bounded final memory:      {len(X_b)}")
        print(f"Bounded max memory:        {max_bounded_memory}")
        print(f"Bounded total evictions:   {total_evictions}")
        print()
        print("SUCCESS CRITERIA")
        for k, v in criteria.items():
            print(f"  {k}: {v}")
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
        print(
            "STATUS:",
            "PASS_FINAL_5B_PROSPECTIVE_TEST"
            if pass_5b
            else "FINAL_5B_PROSPECTIVE_CRITERIA_NOT_ALL_MET",
        )
        print(
            "Do not retune the frozen 5B memory rule on these prospective outcomes."
        )

    finally:
        for p in [TEMP10B, TEMP14G]:
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass


if __name__ == "__main__":
    main()
