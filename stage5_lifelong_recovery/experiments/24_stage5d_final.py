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

TEMP10B = STAGE3 / "experiments" / "_stage5d05_final_10B_600_TEMP.py"
TEMP14G = STAGE3 / "experiments" / "_stage5d05_final_14G_600_TEMP.py"

FREEZE5D = STAGE5 / "config" / "experiment5D04_final_teacher_rule_freeze.json"
PROTOCOL5D = STAGE5 / "config" / "experiment5D04_final_prospective_protocol.json"

STAGE4_MODEL = STAGE4 / "models" / "experiment09_frozen_observable_knn5.joblib"
GATE_MODEL = STAGE3 / "models" / "experiment10A_frozen_compact_gate.joblib"

CLONE_ROOT = STAGE5 / "_experiment5D05_final_stage2_clone"

JSONL_PATH = STAGE5 / "results" / "experiment5D05_final_decision_snapshots.jsonl"
FLAT_PATH = STAGE5 / "data" / "experiment5D05_final_decision_points.csv"
MERGED_PATH = STAGE5 / "data" / "experiment5D05_final_paired_with_stage3_gate.csv"
PER_SEED_STAGE3 = STAGE5 / "results" / "experiment5D05_final_stage3_per_seed.csv"
STATS_STAGE3 = STAGE5 / "results" / "experiment5D05_final_stage3_paired_tests.csv"
SUMMARY_STAGE3 = STAGE5 / "results" / "experiment5D05_final_stage3_summary.json"
STDOUT_STAGE3 = STAGE5 / "results" / "experiment5D05_final_15L_stdout.txt"
SEED_MANIFEST = STAGE5 / "results" / "experiment5D05_final_seed_manifest.json"

SLIP_LOG = STAGE5 / "results" / "experiment5D05_final_runtime_slip_log.jsonl"
GENERATOR_MANIFEST = STAGE5 / "results" / "experiment5D05_final_generator_manifest.json"
GENERATOR_SUMMARY = STAGE5 / "results" / "experiment5D05_final_generator_summary.json"

OUT_EP = STAGE5 / "results" / "experiment5D05_final_teacher_episodes.csv"
OUT_CURVE = STAGE5 / "results" / "experiment5D05_final_learning_curve.csv"
OUT_PER_SEED = STAGE5 / "results" / "experiment5D05_final_per_seed.csv"
OUT_PAIRED = STAGE5 / "results" / "experiment5D05_final_paired_tests.csv"
OUT_SUMMARY = STAGE5 / "results" / "experiment5D05_final_summary.json"

FINAL_SEEDS = [
    7030027, 7130027, 7230027, 7330027, 7430027,
    7530027, 7630027, 7730027, 7830027, 7930027,
]

N_EXPECTED = 600
OOD_MIN = 0.17
OOD_MAX = 0.21
BEST3_OFFSET = -0.20
LOCAL_RADIUS = 0.50
MIN_FAILURES = 3
MEMORY_BUDGET = 100
CHECKPOINTS = [0,10,25,50,100,200,300,450,600]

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


def replace_assignment(text, name, expr):
    pat = rf"^{re.escape(name)}\s*=.*$"
    rep = f"{name} = {expr}"
    new, n = re.subn(pat, lambda _: rep, text, count=1, flags=re.MULTILINE)
    if n != 1:
        raise RuntimeError(f"Could not patch {name}")
    return new


def patch_10b():
    text = BASE10B.read_text(encoding="utf-8")

    for name, path in [
        ("CLONE_ROOT", CLONE_ROOT),
        ("JSONL_PATH", JSONL_PATH),
        ("FLAT_PATH", FLAT_PATH),
        ("MERGED_PATH", MERGED_PATH),
        ("PER_SEED_PATH", PER_SEED_STAGE3),
        ("STATS_PATH", STATS_STAGE3),
        ("SUMMARY_PATH", SUMMARY_STAGE3),
        ("STDOUT_PATH", STDOUT_STAGE3),
        ("SEED_MANIFEST_PATH", SEED_MANIFEST),
    ]:
        text = replace_assignment(text, name, f'Path(r"{path}")')

    text = replace_assignment(
        text,
        "NEW_SEED_BASES",
        "[" + ", ".join(map(str, FINAL_SEEDS)) + "]",
    )

    repl = {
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

    for old, new in repl.items():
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


def opposite(a):
    return "REPLAN" if a == "KEEP" else "KEEP"


def stage4_predict(model, Xraw, fallback):
    scaler = model["scaler"]
    Xmem = np.asarray(model["X_memory"], float)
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
        pred.append(
            str(fallback[i]) if np.isclose(kw, rw)
            else ("KEEP" if kw > rw else "REPLAN")
        )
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


def append_consolidate(X, A, Y, T, q, action, reward, stamp):
    X = np.vstack([X, q.reshape(1, -1)])
    A = np.append(A, action)
    Y = np.append(Y, int(reward))
    T = np.append(T, int(stamp))

    while len(X) > MEMORY_BUDGET:
        strata = [("KEEP",0),("KEEP",1),("REPLAN",0),("REPLAN",1)]
        counts = {
            s: int(np.sum((A == s[0]) & (Y == s[1])))
            for s in strata
        }
        m = max(counts.values())
        largest = [s for s, c in counts.items() if c == m]
        cand = []
        for a, r in largest:
            idx = np.flatnonzero((A == a) & (Y == r))
            if len(idx):
                cand.append(idx[np.argmin(T[idx])])
        ev = min(cand, key=lambda j: T[j])
        keep = np.ones(len(X), dtype=bool)
        keep[ev] = False
        X, A, Y, T = X[keep], A[keep], Y[keep], T[keep]

    return X, A, Y, T


def run_policy(name, retain_teacher, keep, replan, stage4_choice, Z, seed_base):
    X = np.empty((0, len(FEATURES)), float)
    A = np.array([], dtype=object)
    Y = np.array([], dtype=int)
    T = np.array([], dtype=int)

    rows = []
    stamp = 0
    max_mem = 0

    for i, q in enumerate(Z):
        base = str(stage4_choice[i])
        alt = opposite(base)

        _, bf, bs = local_evidence(q, X, A, Y, base)
        _, af, _ = local_evidence(q, X, A, Y, alt)

        override = (
            bf >= MIN_FAILURES
            and bs == 0
            and af < MIN_FAILURES
        )

        first = alt if override else base
        first_success = int(
            replan[i] if first == "REPLAN" else keep[i]
        )

        stamp += 1
        X, A, Y, T = append_consolidate(
            X, A, Y, T, q, first, first_success, stamp
        )

        teacher_called = first_success == 0
        teacher_action = None
        teacher_success = None

        if teacher_called:
            teacher_action = opposite(first)
            teacher_success = int(
                replan[i] if teacher_action == "REPLAN" else keep[i]
            )

            if retain_teacher:
                stamp += 1
                X, A, Y, T = append_consolidate(
                    X, A, Y, T, q, teacher_action, teacher_success, stamp
                )

            final_success = teacher_success
        else:
            final_success = 1

        max_mem = max(max_mem, len(X))

        rows.append({
            "policy": name,
            "episode_index": i + 1,
            "seed_base": seed_base[i],
            "retain_teacher_outcome": bool(retain_teacher),
            "stage4_choice": base,
            "first_action": first,
            "first_action_success": first_success,
            "override": int(override),
            "teacher_called": int(teacher_called),
            "teacher_action": teacher_action,
            "teacher_success": teacher_success,
            "final_success": int(final_success),
            "memory_rows": int(len(X)),
        })

    df = pd.DataFrame(rows)

    segments = []
    for label, lo, hi in [
        ("early_1_200", 0, 200),
        ("middle_201_400", 200, 400),
        ("late_401_600", 400, 600),
    ]:
        z = df.iloc[lo:hi]
        segments.append({
            "policy": name,
            "segment": label,
            "teacher_calls": int(z["teacher_called"].sum()),
            "teacher_call_rate": float(z["teacher_called"].mean()),
            "first_action_success_rate": float(z["first_action_success"].mean()),
            "final_success_rate": float(z["final_success"].mean()),
        })

    summary = {
        "policy": name,
        "retain_teacher_outcome": bool(retain_teacher),
        "first_action_success_rate": float(df["first_action_success"].mean()),
        "final_success_rate": float(df["final_success"].mean()),
        "teacher_calls": int(df["teacher_called"].sum()),
        "teacher_call_rate": float(df["teacher_called"].mean()),
        "teacher_successes": int(
            pd.to_numeric(df["teacher_success"], errors="coerce")
            .fillna(0)
            .sum()
        ),
        "final_memory_rows": int(df["memory_rows"].iloc[-1]),
        "max_memory_rows": int(max_mem),
    }

    return df, summary, segments


def exact_mcnemar(a, b):
    a = np.asarray(a, int)
    b = np.asarray(b, int)
    ao = int(((a == 1) & (b == 0)).sum())
    bo = int(((a == 0) & (b == 1)).sum())
    n = ao + bo
    if n == 0:
        p = 1.0
    else:
        k = min(ao, bo)
        tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
        p = min(1.0, 2.0 * tail)
    return {
        "a_only_success": ao,
        "b_only_success": bo,
        "discordant_pairs": n,
        "mcnemar_exact_two_sided_p": p,
    }


def validate_freeze():
    f = json.loads(FREEZE5D.read_text(encoding="utf-8"))
    p = json.loads(PROTOCOL5D.read_text(encoding="utf-8"))

    assert f["status"] == "FINAL_5D_RULE_FROZEN_BEFORE_PROSPECTIVE_TEST"
    assert p["fresh_seed_bases"] == FINAL_SEEDS
    assert int(p["planned_total_episodes"]) == N_EXPECTED
    assert f["frozen_teacher_protocol"]["trigger"] == "after every verified first-action failure"
    assert f["frozen_teacher_protocol"]["teacher_proposal"] == "opposite recovery decision from failed first action"
    assert f["frozen_teacher_protocol"]["retain_teacher_action_outcome"] is True


def main():
    if OUT_SUMMARY.exists():
        raise RuntimeError(
            f"Completed Stage5D final output already exists:\n{OUT_SUMMARY}\n"
            "Do not overwrite or rerun the completed final prospective test."
        )

    for p in [
        BASE10B, BASE14G, FREEZE5D, PROTOCOL5D,
        STAGE4_MODEL, GATE_MODEL
    ]:
        if not p.exists():
            raise FileNotFoundError(p)

    validate_freeze()

    print("=" * 128)
    print("STAGE 5D-05: FINAL PROSPECTIVE TEACHER-ASSISTANCE VALIDATION")
    print("=" * 128)
    print("Frozen rule: teacher after verified first-action failure")
    print("Teacher proposal: opposite recovery decision")
    print("Teacher outcome retained: YES")
    print("Memory budget: 100")
    print("Fresh seeds:", FINAL_SEEDS)
    print("Planned episodes:", N_EXPECTED)
    print("Post-outcome tuning: NO")
    print()

    try:
        patch_10b()
        patch_14g()

        if CLONE_ROOT.exists():
            shutil.rmtree(CLONE_ROOT)

        for p in [
            JSONL_PATH, FLAT_PATH, MERGED_PATH, PER_SEED_STAGE3,
            STATS_STAGE3, SUMMARY_STAGE3, STDOUT_STAGE3,
            SEED_MANIFEST, SLIP_LOG, GENERATOR_MANIFEST, GENERATOR_SUMMARY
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
            raise RuntimeError(f"Generator failed: {proc.returncode}")

        paired = pd.read_csv(MERGED_PATH)
        if len(paired) != N_EXPECTED:
            raise RuntimeError(f"Expected {N_EXPECTED} rows, got {len(paired)}")

        keep = pd.to_numeric(paired["15J_success"]).astype(int).to_numpy()
        replan = pd.to_numeric(paired["15K_v2_success"]).astype(int).to_numpy()
        oracle = np.maximum(keep, replan)

        Xraw = np.column_stack([
            pd.to_numeric(paired[DP_FEATURES[f]]).astype(float).to_numpy()
            for f in FEATURES
        ])
        Xraw[:,0] = np.clip(Xraw[:,0] + BEST3_OFFSET, 0.0, 1.0)

        gate = joblib.load(GATE_MODEL)
        gd = pd.DataFrame({
            "dp_local_best3_p": Xraw[:,0],
            "dp_local_s2_last_action_changed_state": Xraw[:,1],
            "dp_local_s2_state_change_magnitude": Xraw[:,2],
            "dp_local_s2_ik_failed": Xraw[:,3],
            "dp_local_s2_estimated_shift_m_filled": Xraw[:,4],
        })[list(gate["features"])]
        prob = gate["pipeline"].predict_proba(gd)[:,1]
        s3_choice = np.where(
            prob >= float(gate["decision_threshold"]),
            "REPLAN",
            "KEEP",
        )

        s4_choice, Z = stage4_predict(
            joblib.load(STAGE4_MODEL),
            Xraw,
            s3_choice,
        )

        seed_base = paired["seed_base"].to_numpy()

        d_ret, s_ret, seg_ret = run_policy(
            "RETAIN_TEACHER_MEMORY",
            True,
            keep,
            replan,
            s4_choice,
            Z,
            seed_base,
        )

        d_drop, s_drop, seg_drop = run_policy(
            "NO_TEACHER_MEMORY",
            False,
            keep,
            replan,
            s4_choice,
            Z,
            seed_base,
        )

        stage4_success = np.array([
            replan[i] if s4_choice[i] == "REPLAN" else keep[i]
            for i in range(N_EXPECTED)
        ], dtype=int)

        d_ret["stage4_success"] = stage4_success
        d_ret["oracle_success"] = oracle
        d_drop["stage4_success"] = stage4_success
        d_drop["oracle_success"] = oracle

        ret_final = d_ret["final_success"].to_numpy(int)
        drop_final = d_drop["final_success"].to_numpy(int)

        paired_rows = []
        for name, a, b in [
            ("stage5D_retain_vs_no_teacher_memory", ret_final, drop_final),
            ("stage5D_retain_vs_stage4", ret_final, stage4_success),
        ]:
            x = exact_mcnemar(a,b)
            x["comparison"] = name
            paired_rows.append(x)
        paired_tests = pd.DataFrame(paired_rows)

        # Learning curve for retained policy.
        curve = [{
            "episodes_seen": 0,
            "stage4_success": np.nan,
            "stage5D_first_action_success": np.nan,
            "stage5D_final_success": np.nan,
            "oracle_success": np.nan,
            "teacher_calls": 0,
            "teacher_call_rate": np.nan,
            "memory_rows": 0,
        }]
        for n in CHECKPOINTS[1:]:
            sub = d_ret.iloc[:n]
            curve.append({
                "episodes_seen": n,
                "stage4_success": float(stage4_success[:n].mean()),
                "stage5D_first_action_success": float(sub["first_action_success"].mean()),
                "stage5D_final_success": float(sub["final_success"].mean()),
                "oracle_success": float(oracle[:n].mean()),
                "teacher_calls": int(sub["teacher_called"].sum()),
                "teacher_call_rate": float(sub["teacher_called"].mean()),
                "memory_rows": int(sub["memory_rows"].iloc[-1]),
            })
        curve_df = pd.DataFrame(curve)

        per_seed = []
        for sb, grp in d_ret.groupby("seed_base"):
            idx = grp.index.to_numpy()
            per_seed.append({
                "seed_base": int(sb),
                "n": len(grp),
                "stage4_success": float(stage4_success[idx].mean()),
                "stage5D_first_action_success": float(grp["first_action_success"].mean()),
                "stage5D_final_success": float(grp["final_success"].mean()),
                "oracle_success": float(oracle[idx].mean()),
                "teacher_calls": int(grp["teacher_called"].sum()),
                "teacher_call_rate": float(grp["teacher_called"].mean()),
            })
        per_seed = pd.DataFrame(per_seed)

        stage4_rate = float(stage4_success.mean())
        oracle_rate = float(oracle.mean())

        oracle_gap_pp = 100 * (oracle_rate - s_ret["final_success_rate"])
        gain_stage4_pp = 100 * (s_ret["final_success_rate"] - stage4_rate)
        call_saved = s_drop["teacher_calls"] - s_ret["teacher_calls"]
        call_reduction_pp = 100 * (
            s_drop["teacher_call_rate"] - s_ret["teacher_call_rate"]
        )

        criteria = {
            "stage5D_final_within_1pp_oracle": bool(oracle_gap_pp <= 1.0 + 1e-12),
            "teacher_call_rate_le_15pct": bool(s_ret["teacher_call_rate"] <= 0.15 + 1e-12),
            "stage5D_outperforms_stage4": bool(s_ret["final_success_rate"] > stage4_rate),
            "memory_never_exceeds_100": bool(s_ret["max_memory_rows"] <= 100),
            "teacher_memory_not_more_calls_than_ablation": bool(
                s_ret["teacher_calls"] <= s_drop["teacher_calls"]
            ),
        }

        pass_final = all(criteria.values())

        all_ep = pd.concat([d_ret, d_drop], ignore_index=True)
        all_ep.to_csv(OUT_EP, index=False)
        curve_df.to_csv(OUT_CURVE, index=False)
        per_seed.to_csv(OUT_PER_SEED, index=False)
        paired_tests.to_csv(OUT_PAIRED, index=False)

        summary = {
            "experiment": "Stage5 5D-05 final prospective teacher-assistance validation",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "status": (
                "PASS_FINAL_5D_PROSPECTIVE_TEST"
                if pass_final else
                "FINAL_5D_PROSPECTIVE_CRITERIA_NOT_ALL_MET"
            ),
            "fresh_seed_bases": FINAL_SEEDS,
            "n_episodes": N_EXPECTED,
            "results": {
                "stage4_success_rate": stage4_rate,
                "stage5D_retain_teacher_memory": s_ret,
                "stage5D_no_teacher_memory": s_drop,
                "oracle_success_rate": oracle_rate,
                "gain_vs_stage4_pp": gain_stage4_pp,
                "gap_to_oracle_pp": oracle_gap_pp,
                "teacher_calls_saved_by_retention": int(call_saved),
                "teacher_call_rate_reduction_pp": float(call_reduction_pp),
            },
            "success_criteria": criteria,
            "paired_tests": paired_tests.to_dict(orient="records"),
            "teacher_dependence_segments": seg_ret + seg_drop,
            "learning_curve": curve_df.to_dict(orient="records"),
            "integrity": {
                "rule_frozen_before_outcomes": True,
                "fresh_seeds_preregistered": True,
                "teacher_queried_after_verified_failure_only": True,
                "teacher_proposal_executed_before_outcome_known": True,
                "unexecuted_counterfactual_not_used_for_online_updates": True,
                "post_test_tuning_permitted": False,
            },
        }

        OUT_SUMMARY.write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )

        print("\n" + "=" * 128)
        print("FINAL STAGE 5D RESULTS")
        print("=" * 128)
        print(f"Frozen Stage4:                  {stage4_rate:.3%}")
        print(f"Stage5D first-action success:   {s_ret['first_action_success_rate']:.3%}")
        print(f"Stage5D final success:          {s_ret['final_success_rate']:.3%}")
        print(f"Oracle ceiling:                 {oracle_rate:.3%}")
        print(f"Gain vs Stage4:                 {gain_stage4_pp:+.2f} pp")
        print(f"Gap to oracle:                  {oracle_gap_pp:.2f} pp")
        print()
        print(f"Teacher calls (retain):         {s_ret['teacher_calls']}")
        print(f"Teacher call rate (retain):     {s_ret['teacher_call_rate']:.3%}")
        print(f"Teacher successful rescues:     {s_ret['teacher_successes']}")
        print(f"Memory max rows:                {s_ret['max_memory_rows']}")
        print()
        print("PROSPECTIVE TEACHER-MEMORY ABLATION")
        print(f"No-memory teacher calls:        {s_drop['teacher_calls']}")
        print(f"No-memory teacher call rate:    {s_drop['teacher_call_rate']:.3%}")
        print(f"Calls saved by retention:       {call_saved:+d}")
        print(f"Call-rate reduction:            {call_reduction_pp:+.2f} pp")
        print()
        print("SUCCESS CRITERIA")
        for k,v in criteria.items():
            print(f"  {k}: {v}")
        print()
        print("PAIRED TESTS")
        print(paired_tests.to_string(index=False))
        print()
        print("TEACHER DEPENDENCE BY SEGMENT")
        print(pd.DataFrame(seg_ret + seg_drop).to_string(index=False))
        print()
        print("LEARNING CURVE")
        print(curve_df.to_string(index=False))
        print()
        print("Saved:", OUT_EP)
        print("Saved:", OUT_CURVE)
        print("Saved:", OUT_PER_SEED)
        print("Saved:", OUT_PAIRED)
        print("Saved:", OUT_SUMMARY)
        print()
        print(
            "STATUS:",
            "PASS_FINAL_5D_PROSPECTIVE_TEST"
            if pass_final else
            "FINAL_5D_PROSPECTIVE_CRITERIA_NOT_ALL_MET",
        )
        print("Do not retune the frozen Stage5D rule on these outcomes.")

    finally:
        for p in [TEMP10B, TEMP14G]:
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass


if __name__ == "__main__":
    main()
