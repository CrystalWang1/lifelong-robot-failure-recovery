"""
Stage 2 Experiment 11 — Freeze and Consolidate Stage 2 Evidence

Run:
    py experiments\11_freeze_and_consolidate_stage2.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
DOCS = ROOT / "docs"

MASTER_CSV = RESULTS / "stage2_master_results.csv"
MANIFEST_CSV = RESULTS / "stage2_frozen_manifest.csv"
SUMMARY_MD = DOCS / "stage2_results_summary.md"
JSON_OUT = RESULTS / "stage2_master_results.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path):
    return pd.read_csv(path) if path.exists() else None


def overall(df):
    if df is None or df.empty:
        return pd.DataFrame()
    if "ordered_pair" in df.columns:
        df = df.loc[df["ordered_pair"].astype(str).eq("OVERALL")].copy()
    return df


def add(rows, exp, condition, metric, value, n=np.nan, note=""):
    rows.append({
        "experiment": exp,
        "condition": condition,
        "metric": metric,
        "value": float(value),
        "n": n,
        "note": note,
    })


def collect(rows, exp, filename, metrics, note):
    df = overall(read_csv(RESULTS / filename))
    if df is None or df.empty:
        return
    for _, r in df.iterrows():
        cond = str(r.get("selector", r.get("method", "unknown")))
        n = r.get("n", np.nan)
        for m in metrics:
            if m in r and pd.notna(r[m]):
                add(rows, exp, cond, m, r[m], n, note)


def retention_check(rows):
    path = RESULTS / "experiment10_primitive_retention_replay.csv"
    df = read_csv(path)
    if df is None or df.empty:
        return {"available": False}

    original = float(pd.to_numeric(df["original_correct"], errors="coerce").mean())
    adapted = float(pd.to_numeric(df["adapted_correct"], errors="coerce").mean())
    n = int(len(df))
    passed = adapted >= 1.0 - 1e-12

    add(rows, "Exp10", "original_value", "primitive_retention_accuracy", original, n,
        "Replay over previously validated primitive states.")
    add(rows, "Exp10", "transition_adapted_value", "primitive_retention_accuracy", adapted, n,
        "Promotion gate requires 100% primitive replay accuracy.")

    return {
        "available": True,
        "n": n,
        "original_accuracy": original,
        "adapted_accuracy": adapted,
        "gate_pass": passed,
    }


def manifest():
    candidates = [
        MODELS / "stage2_value_model_exp04.joblib",
        MODELS / "stage2_history_order_model_exp09.joblib",
        MODELS / "stage2_transition_adapted_value_exp10.joblib",
        RESULTS / "experiment07_live_compound_summary.csv",
        RESULTS / "experiment08_oracle_ablation_summary.csv",
        RESULTS / "experiment09_live_history_summary.csv",
        RESULTS / "experiment10_live_adaptation_summary.csv",
        RESULTS / "experiment10_primitive_retention_replay.csv",
    ]
    out = []
    for p in candidates:
        if p.exists():
            out.append({
                "artifact_type": "model" if p.parent == MODELS else "result",
                "artifact_name": p.name,
                "relative_path": str(p.relative_to(ROOT)),
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            })
    return pd.DataFrame(out)


def lookup(master, exp, cond, metric):
    q = master.loc[
        master["experiment"].eq(exp)
        & master["condition"].eq(cond)
        & master["metric"].eq(metric)
    ]
    return None if q.empty else float(q.iloc[0]["value"])


def pct(x):
    return "NA" if x is None or pd.isna(x) else f"{100*x:.1f}%"


def write_summary(master, retention, mani):
    e7s = lookup(master, "Exp07", "stage2_transition_aware_search", "live_compound_success")
    e7v = lookup(master, "Exp07", "stage2_myopic_value_greedy", "live_compound_success")
    e8o = lookup(master, "Exp08", "oracle_order_search", "live_compound_success")
    e8b = lookup(master, "Exp08", "observation_only_search", "live_compound_success")
    e9h = lookup(master, "Exp09", "history_aware_search", "live_compound_success")
    e10o = lookup(master, "Exp10", "history_aware_original_value", "live_compound_success")
    e10a = lookup(master, "Exp10", "history_aware_adapted_value", "live_compound_success")

    lines = [
        "# Stage 2 Frozen Results Summary",
        "",
        "## Core architecture",
        "",
        "**KB remembers. Value generalizes. Search plans/composes. History estimates latent recovery state. Execution validates.**",
        "",
        "## Headline empirical progression",
        "",
        f"- Experiment 07 transition-aware search: **{pct(e7s)}** vs myopic value greedy **{pct(e7v)}**.",
        f"- Experiment 08 oracle-order search: **{pct(e8o)}**; observation-only search: **{pct(e8b)}**.",
        f"- Experiment 09 history-aware search: **{pct(e9h)}**.",
        f"- Experiment 10 history-aware + original value: **{pct(e10o)}**; history-aware + transition-adapted value: **{pct(e10a)}**.",
        "",
        "## Experiment 10 retention gate",
        "",
    ]
    if retention.get("available"):
        lines += [
            f"- Primitive replay states: **{retention['n']}**",
            f"- Original value accuracy: **{pct(retention['original_accuracy'])}**",
            f"- Adapted value accuracy: **{pct(retention['adapted_accuracy'])}**",
            f"- Retention gate: **{'PASS' if retention['gate_pass'] else 'FAIL'}**",
        ]
    else:
        lines += ["- Primitive retention replay file not found."]

    lines += [
        "",
        "## Paper-ready interpretation",
        "",
        "Stage 2 progresses from validated memory retrieval to learned recovery-value/compatibility, "
        "transition-aware search, temporal latent-state estimation, and verification-gated transition adaptation. "
        "The oracle-order ablation showed that instantaneous features did not consistently identify which active "
        "failure should be handled first. Temporal history repaired first-step ordering, while verified post-transition "
        "experience repaired the remaining second-stage value-distribution shift. The final history-aware, "
        "transition-adapted system matched the oracle planning ceiling on held-out controlled live-simulator compound tasks.",
        "",
        "## Important scope boundaries",
        "",
        "- Experiment 05 establishes zero-shot composability, not search advantage, because its score factorizes.",
        "- Experiment 06 is a controlled symbolic transition benchmark with privileged ordered latent-state information.",
        "- Experiments 07–10 use one continuous PyBullet world, but jam and IK remain controlled semantic fault latches.",
        "- Post-grasp object loss is a displacement-based proxy, not contact-rich grasp/slip physics.",
        "- Positive transition examples are execution-verified; alternative-action negatives are ontology-derived.",
        "- Therefore describe the learned model as recovery value/compatibility, not fully empirical P(success|state, action).",
        "- The 100% results apply to the controlled four-mechanism ontology and tested simulator distribution, not universal robot recovery.",
        "",
        "## Recommended next phase",
        "",
        "Freeze Experiments 01–10 as the Stage 2 core. Further work should emphasize robustness or transfer: sensor noise, wider perturbations, unseen compounds, higher-fidelity simulation, or hardware.",
        "",
        f"Frozen manifest contains **{len(mani)}** hashed artifacts.",
        "",
    ]
    SUMMARY_MD.write_text("\n".join(lines), encoding="utf-8")


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)

    rows = []

    collect(rows, "Exp03", "experiment03_live_final_summary.csv",
            ["selection_accuracy", "raw_task_success", "verified_joint_success", "verified_joint_accuracy"],
            "Matched new PyBullet execution baseline.")
    collect(rows, "Exp04", "experiment04_heldout_summary.csv",
            ["selection_accuracy", "execution_supported_joint", "joint_success"],
            "Held-out recovery-value/compatibility evaluation; negatives ontology-derived.")
    collect(rows, "Exp05", "experiment05_summary.csv",
            ["exact_sequence_accuracy", "compound_success", "execution_supported_planning_success"],
            "Zero-shot composition benchmark; composability, not search advantage.")
    collect(rows, "Exp06", "experiment06_summary.csv",
            ["exact_sequence_accuracy", "terminal_goal_rate", "execution_supported_planning_success"],
            "Controlled symbolic transition benchmark.")
    collect(rows, "Exp07", "experiment07_live_compound_summary.csv",
            ["live_compound_success", "step1_clear_rate", "step2_clear_rate"],
            "Continuous PyBullet compound-recovery execution.")
    collect(rows, "Exp08", "experiment08_oracle_ablation_summary.csv",
            ["live_compound_success", "step1_clear_rate", "step2_clear_rate"],
            "Oracle-order ablation.")
    collect(rows, "Exp09", "experiment09_live_history_summary.csv",
            ["live_compound_success", "step1_clear_rate", "step2_clear_rate"],
            "History-aware latent-order estimation.")
    collect(rows, "Exp10", "experiment10_live_adaptation_summary.csv",
            ["live_compound_success", "step1_clear_rate", "step2_clear_rate"],
            "Transition-adapted history-aware recovery.")

    retention = retention_check(rows)

    master = pd.DataFrame(rows)
    if master.empty:
        raise RuntimeError("No Stage 2 result files were found.")

    master.to_csv(MASTER_CSV, index=False)
    JSON_OUT.write_text(json.dumps(master.to_dict(orient="records"), indent=2), encoding="utf-8")

    mani = manifest()
    mani.to_csv(MANIFEST_CSV, index=False)

    write_summary(master, retention, mani)

    print("=" * 120)
    print("STAGE 2 — EXPERIMENT 11: FREEZE AND CONSOLIDATE")
    print("=" * 120)
    print()

    print("EXPERIMENT 10 RETENTION CHECK")
    if retention.get("available"):
        print(f"  Replay states:            {retention['n']}")
        print(f"  Original value accuracy:  {retention['original_accuracy']:.3f}")
        print(f"  Adapted value accuracy:   {retention['adapted_accuracy']:.3f}")
        print(f"  Retention gate:           {'PASS' if retention['gate_pass'] else 'FAIL'}")
    else:
        print("  Retention replay file not found.")

    print()
    print("HEADLINE STAGE 2 RESULTS")
    headline = master.loc[
        master["experiment"].isin(["Exp07", "Exp08", "Exp09", "Exp10"])
        & master["metric"].eq("live_compound_success")
    ][["experiment", "condition", "value", "n"]]
    print(headline.to_string(index=False))

    print()
    print("Saved:")
    for p in [MASTER_CSV, JSON_OUT, MANIFEST_CSV, SUMMARY_MD]:
        print(f"  {p}")

    print()
    if retention.get("available") and retention.get("gate_pass"):
        print("STATUS: Stage 2 core evidence can be frozen. Experiment 10 passed the primitive retention gate.")
    elif retention.get("available"):
        print("STATUS: DO NOT freeze the adapted model. Experiment 10 failed the primitive retention gate.")
    else:
        print("STATUS: retention could not be verified.")


if __name__ == "__main__":
    main()
