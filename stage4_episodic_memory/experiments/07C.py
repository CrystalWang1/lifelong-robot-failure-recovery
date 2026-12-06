from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

STAGE3 = Path(r"C:\robot_research\robot_recovery_stage3_selective_replanning")
STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")

SOURCE = STAGE3 / "experiments" / "14G_true_ood_slip_frozen_gate_validation.py"
POLICY_PATH = STAGE4 / "models" / "experiment06_frozen_episodic_override_policy.json"
MEMORY_PATH = STAGE4 / "data" / "episodic_memory.csv"

PATCHED_SOURCE = STAGE4 / "archive" / "experiment07B_patched_14G_generator.py"
GENERATOR_STDOUT = STAGE4 / "results" / "experiment07B_generator_console.txt"

PAIRED_PATH = STAGE4 / "data" / "experiment07B_true_ood_paired_with_gate.csv"
PER_EPISODE_PATH = STAGE4 / "results" / "experiment07B_stage4_policy_comparison.csv"
PER_SEQUENCE_PATH = STAGE4 / "results" / "experiment07B_per_sequence.csv"
SUMMARY_PATH = STAGE4 / "results" / "experiment07B_prospective_stage4_summary.json"
PATCH_MANIFEST_PATH = STAGE4 / "results" / "experiment07B_patch_manifest.json"

FRESH_SEEDS = [3030027, 3130027, 3230027, 3330027, 3430027]

LEGACY_STAGE3_OUTPUTS = [
    STAGE3 / "results" / "experiment14G_runtime_slip_log.jsonl",
    STAGE3 / "results" / "experiment14G_ood_decision_snapshots.jsonl",
    STAGE3 / "data" / "experiment14G_true_ood_decision_points.csv",
    STAGE3 / "data" / "experiment14G_true_ood_paired_with_gate.csv",
    STAGE3 / "results" / "experiment14G_true_ood_per_seed.csv",
    STAGE3 / "results" / "experiment14G_true_ood_paired_tests.csv",
    STAGE3 / "results" / "experiment14G_true_ood_summary.json",
    STAGE3 / "results" / "experiment14G_15L_stdout.txt",
    STAGE3 / "results" / "experiment14G_seed_manifest.json",
    STAGE3 / "results" / "experiment14G_preregistered_manifest.json",
]

def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def normalize_gate_choice(v) -> str:
    t = str(v).strip().upper()
    if t in {"KEEP", "KEEP_PLAN", "0", "0.0"}:
        return "KEEP"
    if t in {"REPLAN", "REPLAN_PLAN", "1", "1.0"}:
        return "REPLAN"
    raise ValueError(f"Unexpected gate choice: {v!r}")

def exact_mcnemar_two_sided(b: int, c: int) -> float:
    # Exact two-sided binomial test under p=.5 for discordant pairs.
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)

def patch_generator(source_text: str) -> str:
    text = source_text

    # The temporary script lives in Stage 4, so force ROOT back to the frozen
    # Stage 3 repository for all dependencies.
    root_pattern = re.compile(r"^ROOT\s*=.*$", re.MULTILINE)
    m = root_pattern.search(text)
    if not m:
        raise RuntimeError("Could not locate ROOT assignment in Stage 3 14G source.")
    root_replacement = (
        'ROOT = Path(r"C:\\robot_research\\robot_recovery_stage3_selective_replanning")\n'
        'STAGE4_ROOT = Path(r"C:\\robot_research\\robot_recovery_stage4_episodic_memory")'
    )
    # Use a callable replacement so re.sub does not reinterpret backslashes
    # in Windows paths as replacement escapes such as \r.
    text = root_pattern.sub(lambda _m: root_replacement, text, count=1)

    # Fresh seeds fixed before prospective outcomes are generated.
    new_seed_pattern = re.compile(r"^NEW_SEEDS\s*=.*$", re.MULTILINE)
    if not new_seed_pattern.search(text):
        raise RuntimeError("Could not locate NEW_SEEDS assignment.")
    text = new_seed_pattern.sub(
        f"NEW_SEEDS = {FRESH_SEEDS!r}", text, count=1
    )

    # Keep the private execution clone in Stage 4.
    clone_pattern = re.compile(r"^CLONE\s*=.*$", re.MULTILINE)
    if not clone_pattern.search(text):
        raise RuntimeError("Could not locate CLONE assignment.")
    text = clone_pattern.sub(
        'CLONE = STAGE4_ROOT / "_experiment07B_stage2_true_ood_slip_clone"',
        text,
        count=1,
    )

    # Rename only experiment artifact names/text from 14G -> 07B.
    text = text.replace("experiment14G", "experiment07B")

    # Redirect experiment07B outputs to Stage 4 while leaving all other Stage 3
    # dependencies under ROOT.
    text = re.sub(
        r'ROOT\s*/\s*"results"\s*/\s*("experiment07B[^"]*")',
        r'STAGE4_ROOT / "results" / \1',
        text,
    )
    text = re.sub(
        r'ROOT\s*/\s*"data"\s*/\s*("experiment07B[^"]*")',
        r'STAGE4_ROOT / "data" / \1',
        text,
    )

    return text

def main():
    for sub in ["archive", "results", "data"]:
        (STAGE4 / sub).mkdir(parents=True, exist_ok=True)

    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)
    if not POLICY_PATH.exists():
        raise FileNotFoundError(POLICY_PATH)
    if not MEMORY_PATH.exists():
        raise FileNotFoundError(MEMORY_PATH)

    policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))

    # Freeze check: Stage 4 memory bank must be byte-identical to what Exp06 froze.
    expected_memory_hash = policy.get("memory_sha256")
    actual_memory_hash = sha256_file(MEMORY_PATH)
    if expected_memory_hash != actual_memory_hash:
        raise RuntimeError(
            "Historical memory bank changed after Experiment 06 freeze.\n"
            f"Expected: {expected_memory_hash}\nActual:   {actual_memory_hash}"
        )

    source_hash_before = sha256_file(SOURCE)
    legacy_before = {str(p): sha256_file(p) for p in LEGACY_STAGE3_OUTPUTS}

    source_text = SOURCE.read_text(encoding="utf-8")
    patched_text = patch_generator(source_text)
    PATCHED_SOURCE.write_text(patched_text, encoding="utf-8")

    # Pre-register the exact patch before generating outcomes.
    patch_manifest = {
        "experiment": "07B",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "purpose": "Fresh-seed prospective Stage 4 test",
        "stage3_source": str(SOURCE),
        "stage3_source_sha256": source_hash_before,
        "patched_source": str(PATCHED_SOURCE),
        "patched_source_sha256": sha256_file(PATCHED_SOURCE),
        "fresh_seed_bases": FRESH_SEEDS,
        "ood_slip_range_m": [0.09, 0.13],
        "frozen_policy_path": str(POLICY_PATH),
        "frozen_policy_sha256": sha256_file(POLICY_PATH),
        "frozen_memory_sha256": actual_memory_hash,
        "decision_rule": policy["decision_rule"],
        "n_frozen_override_sequences": policy["n_override_sequences"],
        "no_policy_changes_after_outcomes": True,
    }
    PATCH_MANIFEST_PATH.write_text(
        json.dumps(patch_manifest, indent=2), encoding="utf-8"
    )

    print("=" * 104)
    print("STAGE 4 EXPERIMENT 07B: FRESH-SEED PROSPECTIVE MEMORY TEST")
    print("=" * 104)
    print("Fresh seed bases:", FRESH_SEEDS)
    print("Frozen policy hash:", sha256_file(POLICY_PATH))
    print("Frozen memory hash:", actual_memory_hash)
    print("Patched generator:", PATCHED_SOURCE)
    print()
    print("Running frozen Stage 3 true-OOD generator on fresh seeds...")
    print()

    proc = subprocess.run(
        [sys.executable, str(PATCHED_SOURCE)],
        cwd=str(STAGE4),
        text=True,
        capture_output=True,
    )
    GENERATOR_STDOUT.write_text(
        proc.stdout + "\n\n--- STDERR ---\n" + proc.stderr,
        encoding="utf-8",
    )

    # Echo generator output because it contains the runtime OOD verification.
    if proc.stdout:
        print(proc.stdout)
    if proc.stderr:
        print("--- GENERATOR STDERR ---")
        print(proc.stderr)

    if proc.returncode != 0:
        raise RuntimeError(
            f"Fresh-seed generator failed with return code {proc.returncode}. "
            f"See {GENERATOR_STDOUT}"
        )

    # Ensure frozen Stage 3 source and original 14G evidence were not modified.
    source_hash_after = sha256_file(SOURCE)
    if source_hash_after != source_hash_before:
        raise RuntimeError("Frozen Stage 3 14G source changed during Experiment 07B.")

    legacy_after = {str(p): sha256_file(p) for p in LEGACY_STAGE3_OUTPUTS}
    changed_legacy = [
        p for p in legacy_before if legacy_before[p] != legacy_after[p]
    ]
    if changed_legacy:
        raise RuntimeError(
            "One or more frozen Stage 3 Experiment 14G artifacts changed:\n"
            + "\n".join(changed_legacy)
        )

    if not PAIRED_PATH.exists():
        raise FileNotFoundError(
            f"Expected fresh paired output not found: {PAIRED_PATH}"
        )

    df = pd.read_csv(PAIRED_PATH)
    if len(df) != 300:
        raise RuntimeError(f"Expected 300 prospective episodes, found {len(df)}.")

    observed_seed_bases = sorted(
        set(pd.to_numeric(df["seed_base"], errors="raise").astype(int))
    )
    if observed_seed_bases != sorted(FRESH_SEEDS):
        raise RuntimeError(
            f"Fresh seed bases mismatch. Observed {observed_seed_bases}"
        )

    overrides = policy["overrides"]

    records = []
    for _, r in df.iterrows():
        triple = " -> ".join(
            [str(r["failure1"]), str(r["failure2"]), str(r["failure3"])]
        )

        gate_choice = normalize_gate_choice(r["frozen_gate_choice"])
        gate_success = int(float(r["frozen_gate_success"]))
        keep_success = int(float(r["15J_success"]))
        replan_success = int(float(r["15K_v2_success"]))
        oracle_success = int(float(r["oracle_success"]))

        if triple in overrides:
            memory_choice = str(overrides[triple]["recommendation"]).upper()
            memory_source = "EXACT_SEQUENCE_MEMORY"
        else:
            memory_choice = gate_choice
            memory_source = "STAGE3_GATE_FALLBACK"

        memory_success = (
            keep_success if memory_choice == "KEEP" else replan_success
        )

        records.append({
            "seed_set": r.get("seed_set", ""),
            "seed_base": int(r["seed_base"]),
            "seed": int(r["seed"]),
            "trial": int(r["trial"]),
            "failure1": r["failure1"],
            "failure2": r["failure2"],
            "failure3": r["failure3"],
            "failure_sequence": triple,
            "keep_success": keep_success,
            "replan_success": replan_success,
            "stage3_gate_choice": gate_choice,
            "stage3_gate_success": gate_success,
            "stage4_memory_choice": memory_choice,
            "stage4_memory_success": memory_success,
            "memory_source": memory_source,
            "decision_changed": int(memory_choice != gate_choice),
            "oracle_success": oracle_success,
        })

    out = pd.DataFrame(records)
    out.to_csv(PER_EPISODE_PATH, index=False, encoding="utf-8-sig")

    gate_rate = float(out["stage3_gate_success"].mean())
    mem_rate = float(out["stage4_memory_success"].mean())
    oracle_rate = float(out["oracle_success"].mean())

    mem_only = int(
        ((out["stage4_memory_success"] == 1) &
         (out["stage3_gate_success"] == 0)).sum()
    )
    gate_only = int(
        ((out["stage4_memory_success"] == 0) &
         (out["stage3_gate_success"] == 1)).sum()
    )
    both_success = int(
        ((out["stage4_memory_success"] == 1) &
         (out["stage3_gate_success"] == 1)).sum()
    )
    both_fail = int(
        ((out["stage4_memory_success"] == 0) &
         (out["stage3_gate_success"] == 0)).sum()
    )
    p_mcnemar = exact_mcnemar_two_sided(mem_only, gate_only)

    changed = int(out["decision_changed"].sum())
    changed_helpful = int(
        ((out["decision_changed"] == 1) &
         (out["stage4_memory_success"] == 1) &
         (out["stage3_gate_success"] == 0)).sum()
    )
    changed_harmful = int(
        ((out["decision_changed"] == 1) &
         (out["stage4_memory_success"] == 0) &
         (out["stage3_gate_success"] == 1)).sum()
    )

    seq_rows = []
    for triple, g in out.groupby("failure_sequence", sort=True):
        seq_rows.append({
            "failure_sequence": triple,
            "n": len(g),
            "has_frozen_memory_override": triple in overrides,
            "frozen_memory_recommendation": (
                overrides[triple]["recommendation"] if triple in overrides else ""
            ),
            "stage3_gate_success_rate": float(g["stage3_gate_success"].mean()),
            "stage4_memory_success_rate": float(g["stage4_memory_success"].mean()),
            "oracle_success_rate": float(g["oracle_success"].mean()),
            "decisions_changed": int(g["decision_changed"].sum()),
        })
    seq_df = pd.DataFrame(seq_rows)
    seq_df.to_csv(PER_SEQUENCE_PATH, index=False, encoding="utf-8-sig")

    summary = {
        "experiment": "07B",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "design": "fresh-seed prospective comparison with frozen Stage 3 gate and frozen Exp06 memory policy",
        "fresh_seed_bases": FRESH_SEEDS,
        "n_episodes": len(out),
        "ood_slip_range_m": [0.09, 0.13],
        "frozen_stage3_gate_success": gate_rate,
        "frozen_stage4_memory_policy_success": mem_rate,
        "oracle_success": oracle_rate,
        "absolute_gain_vs_stage3_gate": mem_rate - gate_rate,
        "gap_to_oracle": oracle_rate - mem_rate,
        "decision_changes": changed,
        "decision_changes_helpful": changed_helpful,
        "decision_changes_harmful": changed_harmful,
        "paired_counts": {
            "both_success": both_success,
            "memory_only_success": mem_only,
            "stage3_gate_only_success": gate_only,
            "both_fail": both_fail,
        },
        "mcnemar_exact_two_sided_p": p_mcnemar,
        "stage3_source_unchanged": source_hash_after == source_hash_before,
        "stage3_14G_artifacts_unchanged": len(changed_legacy) == 0,
        "prospective_rows_not_appended_to_memory": True,
        "status": "PASS_PROSPECTIVE_TEST",
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print()
    print("=" * 104)
    print("STAGE 4 PROSPECTIVE RESULTS")
    print("=" * 104)
    print(f"Episodes:                     {len(out)}")
    print(f"Frozen Stage 3 gate success:  {gate_rate:.6f}")
    print(f"Frozen Stage 4 memory success:{mem_rate:.6f}")
    print(f"Oracle success:               {oracle_rate:.6f}")
    print(f"Absolute gain vs Stage 3:     {mem_rate - gate_rate:+.6f}")
    print(f"Gap to oracle:                {oracle_rate - mem_rate:+.6f}")
    print()
    print(f"Decisions changed by memory:  {changed}")
    print(f"Helpful changes:              {changed_helpful}")
    print(f"Harmful changes:              {changed_harmful}")
    print()
    print("Paired outcomes:")
    print(f"  both success:               {both_success}")
    print(f"  memory only success:        {mem_only}")
    print(f"  Stage 3 gate only success:  {gate_only}")
    print(f"  both fail:                  {both_fail}")
    print(f"  exact McNemar p:            {p_mcnemar:.12g}")
    print()
    print("Per-sequence results:")
    for _, r in seq_df.iterrows():
        mark = "MEMORY" if r["has_frozen_memory_override"] else "FALLBACK"
        print(
            f"  {mark:8s} n={int(r['n']):2d} "
            f"S3={r['stage3_gate_success_rate']:.3f} "
            f"S4={r['stage4_memory_success_rate']:.3f} "
            f"oracle={r['oracle_success_rate']:.3f} "
            f"changed={int(r['decisions_changed']):2d}  "
            f"{r['failure_sequence']}"
        )
    print()
    print("Per-episode:", PER_EPISODE_PATH)
    print("Per-sequence:", PER_SEQUENCE_PATH)
    print("Summary:", SUMMARY_PATH)
    print("Generator console:", GENERATOR_STDOUT)
    print()
    print("STATUS: PASS_PROSPECTIVE_TEST")
    print()
    print("Prospective episodes were NOT appended to memory.")
    print("Do not change the frozen policy based on this result.")

if __name__ == "__main__":
    main()
