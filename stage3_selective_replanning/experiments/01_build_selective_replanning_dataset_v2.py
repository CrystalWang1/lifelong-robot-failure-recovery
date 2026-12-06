#!/usr/bin/env python
from __future__ import annotations

import argparse, hashlib, json, re
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

THIS_FILE = Path(__file__).resolve()
STAGE3_ROOT = THIS_FILE.parents[1]
DEFAULT_STAGE2_ROOT = STAGE3_ROOT.parent / "robot_recovery_stage2_kb_value_search"
DATA_DIR = STAGE3_ROOT / "data"
RESULTS_DIR = STAGE3_ROOT / "results"

REFERENCE = {
    "n_paired_episodes": 300,
    "both_success": 203,
    "15J_only_success": 46,
    "15K_v2_only_success": 51,
    "both_fail": 0,
    "15J_success_rate": 0.830,
    "15K_v2_success_rate": 0.847,
    "mcnemar_exact_two_sided_p": 0.685,
}

AGG_COLS = set(REFERENCE)

KEEP_ALIASES = [
    "15j_success","15j_final_success","15j_full_success","15j_recovery_success",
    "exp15j_success","open_loop_success","openloop_success","keep_success",
    "keep_final_success","j_success","success_15j","final_success_15j",
]
REPLAN_ALIASES = [
    "15k_v2_success","15k_success","15k_v2_final_success","15k_v2_full_success",
    "15k_v2_recovery_success","exp15k_v2_success","receding_horizon_success",
    "replan_success","replan_final_success","k_success","success_15k_v2",
    "final_success_15k_v2",
]
ID_ALIASES = ["paired_episode_id","episode_id","episode","trial_id","trial","case_id"]
SEED_ALIASES = ["seed_base","seed","base_seed","test_seed","episode_seed"]

def norm(x):
    return re.sub(r"[^a-z0-9]+","_",str(x).strip().lower()).strip("_")

def resolve(df, aliases):
    m = {norm(c): c for c in df.columns}
    for a in aliases:
        if norm(a) in m:
            return m[norm(a)]
    return None

def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()

def coerce_binary(s, name):
    if pd.api.types.is_bool_dtype(s):
        return s.astype("Int64")
    n=pd.to_numeric(s,errors="coerce")
    if len(n.dropna()) and set(n.dropna().unique()).issubset({0,1,0.0,1.0}):
        return n.round().astype("Int64")
    mp={"1":1,"true":1,"yes":1,"success":1,"succeeded":1,"pass":1,
        "0":0,"false":0,"no":0,"fail":0,"failed":0,"failure":0}
    out=s.astype("string").str.strip().str.lower().map(mp).astype("Int64")
    bad=s.notna() & out.isna()
    if bad.any():
        raise RuntimeError(f"Cannot convert {name} to binary: {s.loc[bad].unique()[:10]}")
    return out

def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--stage2-root",type=Path,default=DEFAULT_STAGE2_ROOT)
    p.add_argument("--strict-reference",action="store_true")
    p.add_argument("--show-candidates",action="store_true")
    return p.parse_args()

def main():
    args=parse_args()
    stage2=args.stage2_root.resolve()
    DATA_DIR.mkdir(parents=True,exist_ok=True)
    RESULTS_DIR.mkdir(parents=True,exist_ok=True)

    print("="*100)
    print("STAGE 3 — EXPERIMENT 01 v2: DISCOVER & BUILD SELECTIVE-REPLANNING DATASET")
    print("="*100)
    print("Stage 2:",stage2)
    print("Stage 3:",STAGE3_ROOT)

    agg=stage2/"results"/"experiment15L_multiseed_paired_comparison.csv"
    agg_record=None
    if agg.is_file():
        adf=pd.read_csv(agg)
        if len(adf)==1 and AGG_COLS.issubset(adf.columns):
            agg_record={k:adf.iloc[0][k] for k in AGG_COLS}
            print("\nDetected aggregate 15L summary — not an episode-level training table.")
            for k in ["n_paired_episodes","15J_success_rate","15K_v2_success_rate",
                      "both_success","15J_only_success","15K_v2_only_success",
                      "both_fail","mcnemar_exact_two_sided_p"]:
                print(f"  {k}: {agg_record[k]}")

    inventory=[]
    candidates=[]
    for p in sorted(stage2.rglob("*.csv")):
        if ".venv" in [x.lower() for x in p.parts]:
            continue
        try:
            df=pd.read_csv(p)
        except Exception as e:
            inventory.append({"path":str(p),"rows":None,"score":-1,"status":f"READ_ERROR:{e}","columns":""})
            continue
        kc=resolve(df,KEEP_ALIASES)
        rc=resolve(df,REPLAN_ALIASES)
        ic=resolve(df,ID_ALIASES)
        sc=resolve(df,SEED_ALIASES)
        score=(2 if len(df)>=20 else 0)+(4 if kc else 0)+(4 if rc else 0)+(1 if ic else 0)+(1 if sc else 0)+(1 if "15l" in p.name.lower() else 0)
        status="ROW_LEVEL_PAIRED_CANDIDATE" if len(df)>=20 and kc and rc else "INVENTORY_ONLY"
        inventory.append({"path":str(p),"rows":len(df),"score":score,"status":status,
                          "keep_col":kc,"replan_col":rc,"episode_id_col":ic,"seed_col":sc,
                          "columns":" | ".join(map(str,df.columns))})
        if status=="ROW_LEVEL_PAIRED_CANDIDATE":
            candidates.append((score,p,df,kc,rc,ic,sc))

    inv_path=RESULTS_DIR/"experiment01_stage2_csv_inventory.csv"
    pd.DataFrame(inventory).sort_values(["score","rows"],ascending=[False,False],na_position="last").to_csv(inv_path,index=False)
    candidates.sort(key=lambda x:(x[0],len(x[2])),reverse=True)

    if args.show_candidates:
        print("\nTOP CSV CANDIDATES")
        print("-"*100)
        for r in sorted(inventory,key=lambda r:(r["score"],-1 if r["rows"] is None else r["rows"]),reverse=True)[:20]:
            print(f"score={r['score']:>2} rows={str(r['rows']):>5} {Path(r['path']).name}")
            if r.get("keep_col") or r.get("replan_col"):
                print(f"      keep={r.get('keep_col')} | replan={r.get('replan_col')}")

    reference_match=None
    if agg_record is not None:
        close=lambda a,b,t=.002: abs(float(a)-float(b))<=t
        reference_match=(
            int(agg_record["n_paired_episodes"])==300 and
            int(agg_record["both_success"])==203 and
            int(agg_record["15J_only_success"])==46 and
            int(agg_record["15K_v2_only_success"])==51 and
            int(agg_record["both_fail"])==0 and
            close(agg_record["15J_success_rate"],.830) and
            close(agg_record["15K_v2_success_rate"],.847) and
            close(agg_record["mcnemar_exact_two_sided_p"],.685)
        )
        if args.strict_reference and not reference_match:
            raise RuntimeError("Aggregate 15L results do not match frozen Stage 2 reference.")

    summary={
        "experiment":"Stage 3 Experiment 01 v2",
        "timestamp_utc":datetime.now(timezone.utc).isoformat(),
        "stage2_root":str(stage2),
        "aggregate_file":str(agg) if agg.exists() else None,
        "aggregate_sha256":sha256(agg) if agg.exists() else None,
        "reference_match":reference_match,
        "csv_files_scanned":len(inventory),
        "episode_level_candidates_found":len(candidates),
        "dataset_built":False,
    }

    if candidates:
        _,src,df,kc,rc,ic,sc=candidates[0]
        k=coerce_binary(df[kc],kc)
        r=coerce_binary(df[rc],rc)
        valid=k.notna() & r.notna()
        out=df.loc[valid].copy().reset_index(drop=True)
        k=k.loc[valid].reset_index(drop=True).astype(int)
        r=r.loc[valid].reset_index(drop=True).astype(int)
        out.insert(0,"stage3_row_id",range(len(out)))
        out["stage3_keep_success"]=k
        out["stage3_replan_success"]=r
        out["stage3_selective_label"]=[
            "KEEP_BETTER" if a==1 and b==0 else
            "REPLAN_BETTER" if a==0 and b==1 else
            "EQUIVALENT"
            for a,b in zip(k,r)
        ]
        out["stage3_oracle_action"]=out["stage3_selective_label"].map(
            {"KEEP_BETTER":"KEEP_PLAN","REPLAN_BETTER":"REPLAN","EQUIVALENT":"EITHER"}
        )
        out["stage3_decision_critical"]=(out["stage3_selective_label"]!="EQUIVALENT").astype(int)

        oracle=DATA_DIR/"experiment01_selective_replanning_oracle.csv"
        critical=DATA_DIR/"experiment01_decision_critical_episodes.csv"
        out.to_csv(oracle,index=False)
        out[out["stage3_decision_critical"]==1].to_csv(critical,index=False)

        counts={
            "n":len(out),
            "both_success":int(((k==1)&(r==1)).sum()),
            "keep_only":int(((k==1)&(r==0)).sum()),
            "replan_only":int(((k==0)&(r==1)).sum()),
            "both_fail":int(((k==0)&(r==0)).sum()),
        }
        print("\nROW-LEVEL PAIRED DATASET FOUND")
        print("-"*100)
        print("Selected:",src)
        print("Counts:",counts)
        summary.update({"dataset_built":True,"selected_source":str(src),
                        "selected_source_sha256":sha256(src),"oracle_counts":counts,
                        "oracle_dataset":str(oracle),"decision_critical_dataset":str(critical)})
    else:
        print("\nNO EPISODE-LEVEL PAIRED KEEP-vs-REPLAN CSV FOUND")
        print("-"*100)
        print("The 15L paired-comparison file is aggregate only.")
        print("No training rows will be fabricated.")
        print("Next step: reconstruct decision-point rows from frozen 15J/15K-v2/15L execution artifacts.")
        summary["next_action"]="Reconstruct episode-level decision-point data from frozen Stage 2 execution artifacts."

    summary_path=RESULTS_DIR/"experiment01_dataset_summary.json"
    summary_path.write_text(json.dumps(summary,indent=2,default=str),encoding="utf-8")

    print("\nOUTPUTS")
    print(inv_path)
    print(summary_path)
    print("\nFrozen Stage 2 benchmark matched:",reference_match)
    print("Episode-level candidates found:",len(candidates))
    print("Oracle dataset built:",summary["dataset_built"])
    return 0

if __name__=="__main__":
    raise SystemExit(main())
