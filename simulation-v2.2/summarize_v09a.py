"""Audit that the registry was exercised; trial success is independent."""
import argparse,json
from collections import Counter
from pathlib import Path
from summarize_v07a import load,describe,read
from carp_v07c_policy import FAMILIES
from carp_v09a_registry import CATALOG

def main():
    p=argparse.ArgumentParser();p.add_argument("dataset",type=Path);a=p.parse_args();root=a.dataset
    cfg=json.loads((root/"benchmark_config.json").read_text(encoding="utf-8"))
    if cfg["version"]!="0.9A":p.error("Expected V09A dataset")
    rows=[];offers=Counter();selected=Counter();lengths=Counter();preview_lengths=Counter();plan_calls=errors=0;no_preview=0
    for f in cfg["families"]:
        for i in range(cfg["per_family"]):
            seed=cfg["seed"]+10000*FAMILIES.index(f)+i
            for arm in cfg["policies"]:
                folder=root/f/f"seed_{seed}"/arm
                r=load(folder,f,seed,"expanded")
                if not r["valid"]:raise RuntimeError(f"{folder}: {r['reason']}")
                rows.append(r)
                for rec in read(folder/"registry_v09a.jsonl"):
                    if rec["kind"]=="registry_error":
                        errors+=1;print("Registry error",folder,rec)
                    elif rec["kind"]=="offer":
                        offers.update(s["name"] for s in rec["skills"])
                    elif rec["kind"]=="plan":
                        plan_calls+=1
                        a=rec["executing_v08b_plan"];selected.update(a)
                        lengths[len(a)]+=1
                        no_preview+=not rec["preview_candidates"]
                        for c in rec["preview_candidates"]:preview_lengths[len(c["actions"])]+=1
                # An episode must have registry coverage; no eligible failure entails no offers/plans.
                if r["episodes"] and not (folder/"registry_v09a.jsonl").is_file():
                    raise RuntimeError(f"{folder}: recovery without registry audit")
    print("Missions",json.dumps(describe(rows)))
    print("Registered contracts",len(CATALOG),"distinct offered",len(offers),"registry errors",errors)
    print("Offer counts",dict(offers))
    print("Executing V08B plan actions",dict(selected),"planning calls",plan_calls)
    print("Executing plan lengths",dict(sorted(lengths.items())))
    print("Preview plan lengths",dict(sorted(preview_lengths.items())),"calls without preview",no_preview)
    if errors:raise SystemExit(1)
if __name__=="__main__":main()
