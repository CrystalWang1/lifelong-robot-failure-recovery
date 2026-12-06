from __future__ import annotations
import hashlib, json, math, shutil
from datetime import datetime
from pathlib import Path
import pandas as pd

STAGE3 = Path(r"C:\robot_research\robot_recovery_stage3_selective_replanning")
STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")
POLICY_PATH = STAGE4 / "models" / "experiment06_frozen_episodic_override_policy.json"
MEMORY_PATH = STAGE4 / "data" / "episodic_memory.csv"
CANONICAL_PAIRED = STAGE4 / "data" / "experiment07B_true_ood_paired_with_gate.csv"
PER_EPISODE_PATH = STAGE4 / "results" / "experiment07B_stage4_policy_comparison.csv"
PER_SEQUENCE_PATH = STAGE4 / "results" / "experiment07B_per_sequence.csv"
SUMMARY_PATH = STAGE4 / "results" / "experiment07B_prospective_stage4_summary.json"
RECOVERY_PATH = STAGE4 / "results" / "experiment07C_output_recovery_manifest.json"
FRESH_SEEDS = [3030027, 3130027, 3230027, 3330027, 3430027]

def sha256_file(path):
    if not path.exists(): return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def normalize_gate_choice(v):
    t = str(v).strip().upper()
    if t in {"KEEP","KEEP_PLAN","0","0.0"}: return "KEEP"
    if t in {"REPLAN","REPLAN_PLAN","1","1.0"}: return "REPLAN"
    raise ValueError(f"Unexpected gate choice: {v!r}")

def exact_mcnemar_two_sided(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)

def candidate_files():
    roots = [STAGE4/"data", STAGE4/"results", STAGE3/"data", STAGE3/"results"]
    seen, out = set(), []
    for root in roots:
        if not root.exists(): continue
        for p in root.glob("*.csv"):
            key = str(p.resolve()).lower()
            if key not in seen:
                seen.add(key); out.append(p)
    return out

def identify_fresh_paired():
    required = {"seed_base","seed","trial","failure1","failure2","failure3",
                "15J_success","15K_v2_success","frozen_gate_choice",
                "frozen_gate_success","oracle_success"}
    matches, inspected = [], []
    for p in candidate_files():
        try:
            df = pd.read_csv(p)
        except Exception:
            continue
        if not required.issubset(df.columns): continue
        try:
            seeds = sorted(set(pd.to_numeric(df["seed_base"], errors="raise").astype(int)))
        except Exception:
            continue
        inspected.append({"path":str(p),"rows":len(df),"seed_bases":seeds})
        if len(df)==300 and seeds==sorted(FRESH_SEEDS):
            matches.append((p,df))
    if not matches:
        raise FileNotFoundError("No 300-row fresh paired CSV found.\nInspected:\n" +
                                "\n".join(map(str, inspected)))
    matches.sort(key=lambda x: (1 if str(x[0]).startswith(str(STAGE4)) else 0,
                                x[0].stat().st_mtime), reverse=True)
    return matches[0], inspected, [str(p) for p,_ in matches]

def main():
    print("="*104)
    print("STAGE 4 EXPERIMENT 07C-R: RECOVER FRESH PROSPECTIVE OUTPUT")
    print("="*104)
    print("No simulation will be rerun.\n")

    policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    expected = policy.get("memory_sha256")
    actual = sha256_file(MEMORY_PATH)
    if expected != actual:
        raise RuntimeError(f"Historical memory changed after freeze.\nExpected {expected}\nActual   {actual}")

    (source_path, df), inspected, all_matches = identify_fresh_paired()
    print("Fresh paired output located:")
    print(" ", source_path)
    print("Rows:", len(df))
    print("Seed bases:", sorted(set(df["seed_base"].astype(int))))

    CANONICAL_PAIRED.parent.mkdir(parents=True, exist_ok=True)
    if source_path.resolve() != CANONICAL_PAIRED.resolve():
        shutil.copy2(source_path, CANONICAL_PAIRED)
        print("Copied to:", CANONICAL_PAIRED)

    overrides = policy["overrides"]
    records = []
    for _, r in df.iterrows():
        triple = " -> ".join([str(r["failure1"]),str(r["failure2"]),str(r["failure3"])])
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
        memory_success = keep_success if memory_choice=="KEEP" else replan_success
        records.append({
            "seed_set":r.get("seed_set",""),"seed_base":int(r["seed_base"]),
            "seed":int(r["seed"]),"trial":int(r["trial"]),
            "failure1":r["failure1"],"failure2":r["failure2"],"failure3":r["failure3"],
            "failure_sequence":triple,"keep_success":keep_success,"replan_success":replan_success,
            "stage3_gate_choice":gate_choice,"stage3_gate_success":gate_success,
            "stage4_memory_choice":memory_choice,"stage4_memory_success":memory_success,
            "memory_source":memory_source,"decision_changed":int(memory_choice!=gate_choice),
            "oracle_success":oracle_success
        })
    out = pd.DataFrame(records)
    out.to_csv(PER_EPISODE_PATH,index=False,encoding="utf-8-sig")

    gate_rate = float(out["stage3_gate_success"].mean())
    mem_rate = float(out["stage4_memory_success"].mean())
    oracle_rate = float(out["oracle_success"].mean())
    mem_only = int(((out.stage4_memory_success==1)&(out.stage3_gate_success==0)).sum())
    gate_only = int(((out.stage4_memory_success==0)&(out.stage3_gate_success==1)).sum())
    both_success = int(((out.stage4_memory_success==1)&(out.stage3_gate_success==1)).sum())
    both_fail = int(((out.stage4_memory_success==0)&(out.stage3_gate_success==0)).sum())
    p = exact_mcnemar_two_sided(mem_only,gate_only)
    changed = int(out.decision_changed.sum())
    helpful = int(((out.decision_changed==1)&(out.stage4_memory_success==1)&(out.stage3_gate_success==0)).sum())
    harmful = int(((out.decision_changed==1)&(out.stage4_memory_success==0)&(out.stage3_gate_success==1)).sum())

    seq_rows=[]
    for triple,g in out.groupby("failure_sequence",sort=True):
        seq_rows.append({
            "failure_sequence":triple,"n":len(g),
            "has_frozen_memory_override":triple in overrides,
            "frozen_memory_recommendation":overrides[triple]["recommendation"] if triple in overrides else "",
            "stage3_gate_success_rate":float(g.stage3_gate_success.mean()),
            "stage4_memory_success_rate":float(g.stage4_memory_success.mean()),
            "oracle_success_rate":float(g.oracle_success.mean()),
            "decisions_changed":int(g.decision_changed.sum())
        })
    seq_df = pd.DataFrame(seq_rows)
    seq_df.to_csv(PER_SEQUENCE_PATH,index=False,encoding="utf-8-sig")

    RECOVERY_PATH.write_text(json.dumps({
        "experiment":"07C-R","created_at":datetime.now().isoformat(timespec="seconds"),
        "simulation_rerun":False,"located_source":str(source_path),
        "all_matching_candidates":all_matches,"canonical_copy":str(CANONICAL_PAIRED),
        "fresh_seed_bases":FRESH_SEEDS,"rows":len(df),"frozen_memory_hash_verified":True
    },indent=2),encoding="utf-8")

    SUMMARY_PATH.write_text(json.dumps({
        "experiment":"07B_recovered","created_at":datetime.now().isoformat(timespec="seconds"),
        "design":"fresh-seed prospective comparison; outputs generated before wrapper path error",
        "fresh_seed_bases":FRESH_SEEDS,"n_episodes":len(out),"ood_slip_range_m":[0.09,0.13],
        "frozen_stage3_gate_success":gate_rate,"frozen_stage4_memory_policy_success":mem_rate,
        "oracle_success":oracle_rate,"absolute_gain_vs_stage3_gate":mem_rate-gate_rate,
        "gap_to_oracle":oracle_rate-mem_rate,"decision_changes":changed,
        "decision_changes_helpful":helpful,"decision_changes_harmful":harmful,
        "paired_counts":{"both_success":both_success,"memory_only_success":mem_only,
                         "stage3_gate_only_success":gate_only,"both_fail":both_fail},
        "mcnemar_exact_two_sided_p":p,"prospective_rows_not_appended_to_memory":True,
        "status":"PASS_PROSPECTIVE_TEST_RECOVERED"
    },indent=2),encoding="utf-8")

    print("\n"+"="*104)
    print("STAGE 4 PROSPECTIVE RESULTS")
    print("="*104)
    print(f"Episodes:                      {len(out)}")
    print(f"Frozen Stage 3 gate success:   {gate_rate:.6f}")
    print(f"Frozen Stage 4 memory success: {mem_rate:.6f}")
    print(f"Oracle success:                {oracle_rate:.6f}")
    print(f"Absolute gain vs Stage 3:      {mem_rate-gate_rate:+.6f}")
    print(f"Gap to oracle:                 {oracle_rate-mem_rate:+.6f}")
    print(f"\nDecisions changed by memory:   {changed}")
    print(f"Helpful changes:               {helpful}")
    print(f"Harmful changes:               {harmful}")
    print("\nPaired outcomes:")
    print(f"  both success:                {both_success}")
    print(f"  memory only success:         {mem_only}")
    print(f"  Stage 3 gate only success:   {gate_only}")
    print(f"  both fail:                   {both_fail}")
    print(f"  exact McNemar p:             {p:.12g}")
    print("\nPer-sequence results:")
    for _,r in seq_df.iterrows():
        mark="MEMORY" if r["has_frozen_memory_override"] else "FALLBACK"
        print(f"  {mark:8s} n={int(r['n']):2d} S3={r['stage3_gate_success_rate']:.3f} "
              f"S4={r['stage4_memory_success_rate']:.3f} oracle={r['oracle_success_rate']:.3f} "
              f"changed={int(r['decisions_changed']):2d}  {r['failure_sequence']}")
    print("\nSTATUS: PASS_PROSPECTIVE_TEST_RECOVERED")
    print("Fresh prospective episodes were NOT appended to memory.")

if __name__=="__main__":
    main()
