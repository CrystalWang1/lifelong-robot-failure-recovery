"""V2.3 experimental verified extended skills: learn, verify, retain, replay.
Additive simulation-only entrypoint; no changes to V2.2 release.
"""
import argparse, contextlib, io, json, subprocess, sys
from pathlib import Path
from unittest.mock import patch
from carp_v09c_release import PROFILES,child_args,preflight
from continual_v18 import seed_check
from carp_v15_library import load_registry,digest,MAX_RECORDS
from summarize_v07a import read,one
from carp_extended_skill import ExtendedProvider,prompt_json,prompt_digest,definitions_by_request,records_from_verified,require,sha

HERE=Path(__file__).resolve().parent
FAMILY="dock"
PROFILE=(.06,32,.10,20,0,0) # compound docking + object orientation; no forced failure
VERSION="2.3-extended-pilot-1"
LIBRARY="verified_extended_skills.json"

def read_json(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def write_json(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+"\n",encoding="utf-8")
def hashes():
    entries={}
    for line in (HERE/"SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected,n=line.split("  ",1);require(sha(HERE/n)==expected,"Release changed: "+n);entries[n]=expected
    return {"release":entries,"runner":sha(Path(__file__)),"extended_provider":sha(HERE/"carp_extended_skill.py")}

def child(a):
    import iam_carp_v21 as entry
    args=["iam_carp_v21.py","--iam-root",a.iam_root,"--dataset",a.dataset,"--scenario",FAMILY,
          "--seed",str(a.seed),"--backend","pybullet","--assist-after","0","--assist-rounds","2",
          "--llm-model",a.model,"--llm-timeout",str(a.timeout)]
    if a.phase=="learn":
        args+=["--provider","ollama","--consultation-policy","consult-first"]
    else:
        args+=["--provider","library","--consultation-policy","local-first","--skill-library",a.library,"--reuse-policy","similar"]
    with patch.dict(PROFILES,{FAMILY:PROFILE}),patch.object(entry,"AutomaticProvider",ExtendedProvider),patch("sys.argv",args):
        entry.main()

def audit(plan,row,root,registry=None):
    import verify_v21
    dataset=root/row["dataset"];cfg=read_json(dataset/"release_v21.json")
    learn=row["phase"]=="learn"
    expected={"version":"2.1","family":FAMILY,"backend":"pybullet","seed":row["seed"],"mode":"simulation_only",
        "provider":"ollama" if learn else "library","consultation_policy":"consult-first" if learn else "local-first",
        "arbitration_mode":"intent-only","candidate_context":"hidden","assist_after":0,"max_assistance_rounds":2,
        "memory_initially_exists":False,"reuse_policy":"exact" if learn else "similar",
        "library_sha256":None if learn else digest(registry),"llm_model":plan["model"],"llm_timeout":plan["timeout"]}
    for k,v in expected.items():require(cfg.get(k)==v,"Trial configuration mismatch: "+k)
    require(Path(cfg["memory_file"]).resolve()==(dataset/"memory.json").resolve(),"Memory isolation failed")
    if not learn:require(load_registry(dataset/"library_snapshot_v21.json")==registry,"Library snapshot mismatch")
    with patch.dict(PROFILES,{FAMILY:PROFILE}):
        _,args=child_args("dynamic_aem",FAMILY,row["seed"],Path(plan["iam_root"]),dataset,dataset/"memory.json","pybullet")
        require(cfg["engine_argv"]==args,"Native engine configuration differs")
        with patch.object(verify_v21,"prompt_json",prompt_json),patch.object(verify_v21,"prompt_digest",prompt_digest),contextlib.redirect_stdout(io.StringIO()):
            report=verify_v21.verify(dataset)
    m=one(dataset/"trials.jsonl")["metrics"];scene=one(dataset/"scenes.jsonl")
    require(scene["scenario"]==FAMILY and scene["seed"]==m["seed"]==row["seed"],"Scene mismatch")
    require(type(m["transfers_planned"]) is int and m["transfers_planned"]>0,"Invalid transfer count")
    report["mission_success"]=bool(report["mission_success"] and m["transfers_ok"]==m["transfers_planned"])
    events=read(dataset/"assistance_v21.jsonl");actual=read(dataset/"actions.jsonl");outcomes=read(dataset/"episode_outcomes_v07c.jsonl")
    clean=all(a["safe_after"] is True for a in actual)
    if learn:
        defs=definitions_by_request(events)
        learned=records_from_verified(dataset,report,events,actual,outcomes)
        reuse=[];require(not report["library_selections"],"Learning used library")
    else:
        require(report["llm_calls"]==0 and not definitions_by_request(events),"Replay called model")
        learned=[];defs={}
        allowed={r["skill_id"]:r for r in registry["records"]}
        reuse=[]
        if clean and report["mission_success"] and report["collisions"]==0:
            for x in report["library_selection_evidence"]:
                if not x["verified_success"]:continue
                record=allowed[x["skill_id"]]
                require(x["actions"]==record["actions"],"Extended replay changed sequence")
                reuse.append({"skill_id":x["skill_id"],"name":record["extended_skill"]["name"],"actions":x["actions"],
                              "source_seed":record["scope"]["seed"],"cross_seed":record["scope"]["seed"]!=row["seed"],
                              "verified":True})
    return {"mission_success":report["mission_success"],"collisions":report["collisions"],"unsafe_actions":sum(a["safe_after"] is not True for a in actual),
            "llm_calls":report["llm_calls"],"llm_status_counts":report["llm_status_counts"],"proposed_definitions":sum(map(len,defs.values())),
            "learned":learned,"verified_reuse":reuse,"scene_offsets":scene["offsets"]}

def source_rows(base,count):return [{"phase":"learn","seed":s,"dataset":f"learn_{s}"} for s in range(base,base+count)]
def replay_rows(plan,records):
    seeds=sorted({r["scope"]["seed"] for r in records})
    return ([{"phase":"repeat","seed":s,"dataset":f"repeat_{s}"} for s in seeds]+
            ([{"phase":"transfer","seed":s,"dataset":f"transfer_{s}"} for s in plan["transfer_seeds"]] if seeds else []))
def registry_from(results):
    # Deduplicate identical definitions within source/path; retain first evidence per path.
    seen=set();records=[]
    for r in results:
        for d in r["learned"]:
            key=(d["scope"]["seed"],d["cell"],tuple(d["actions"]),digest(d["state"]),digest(d["observation"]))
            if key in seen:continue
            seen.add(key);records.append(d)
    require(len(records)<=MAX_RECORDS,"Registry limit exceeded")
    return {"schema":"v15-composites","records":records}

def launch(plan,row,root):
    argv=[sys.executable,"-u",str(Path(__file__).resolve()),"_child","--phase",row["phase"],"--seed",str(row["seed"]),
          "--iam-root",plan["iam_root"],"--dataset",str(root/row["dataset"]),"--model",plan["model"],
          "--timeout",str(plan["timeout"]),"--library",str(root/LIBRARY)]
    print("=== "+row["dataset"]+" ===",flush=True)
    with (root/(row["dataset"]+".log")).open("w",encoding="utf-8") as out:
        code=subprocess.run(argv,cwd=HERE,stdout=out,stderr=subprocess.STDOUT).returncode
    with (root/"runs.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps({**row,"exit_code":code})+"\n")
    print("exit =",code,flush=True)
    return code

def verify(root):
    plan=read_json(root/"plan.json")
    require(plan["version"]==VERSION and plan["think"] is False and plan["profile"]==list(PROFILE) and plan["hashes"]==hashes(),"Protocol or source changed")
    sources=source_rows(plan["seed_base"],plan["learn_scenes"])
    require(plan["sources"]==sources and plan["transfer_seeds"]==list(range(plan["seed_base"]+plan["learn_scenes"],plan["seed_base"]+plan["learn_scenes"]+plan["transfer_scenes"])),"Plan changed")
    ledger=read(root/"runs.jsonl");errors=[];out=[];acquired=[];repeated_offsets={}
    def trial(row,reg=None):
        try:
            entries=[x for x in ledger if x["dataset"]==row["dataset"]]
            require(len(entries)==1 and entries[0]=={**row,"exit_code":0},"Missing/failed or inconsistent process")
            result=audit(plan,row,root,reg)
            out.append({**row,**{k:v for k,v in result.items() if k not in ("learned","scene_offsets")},"acquired_skill_ids":[r["skill_id"] for r in result["learned"]]})
            return result
        except Exception as ex:errors.append({"dataset":row["dataset"],"error":str(ex)});return None
    for row in sources:
        r=trial(row)
        if r is not None:
            acquired.append(r);repeated_offsets[row["seed"]]=r["scene_offsets"]
    registry=registry_from(acquired)
    require(load_registry(root/LIBRARY)==registry,"Stored extended skills do not match re-audited source evidence")
    replay=replay_rows(plan,registry["records"])
    require(read_json(root/"replay_plan.json")==replay,"Replay schedule changed")
    require([r["dataset"] for r in ledger]==[r["dataset"] for r in sources+replay],"Run ledger schedule mismatch")
    for row in replay:
        r=trial(row,registry)
        if r and row["phase"]=="repeat" and row["seed"] in repeated_offsets and r["scene_offsets"]!=repeated_offsets[row["seed"]]:
            errors.append({"dataset":row["dataset"],"error":"Repeat scene offsets differ"})
    report={"complete_and_verified":not errors,"learn_trials":len(sources),"proposed_definitions":sum(r["proposed_definitions"] for r in out),
       "verified_extended_skills":len(registry["records"]),"extended_skills":[{"skill_id":r["skill_id"],"name":r["extended_skill"]["name"],"preconditions":r["extended_skill"]["verified_preconditions"],
            "expected_effects":r["extended_skill"]["definition"]["expected_effects"],"observed_effects":r["extended_skill"]["verified_effects"],"actions":r["actions"],"source_seed":r["scope"]["seed"]} for r in registry["records"]],
       "same_seed_reuse_successes":sum(r["phase"]=="repeat" and bool(r["verified_reuse"]) for r in out),
       "cross_seed_reuse_successes":sum(r["phase"]=="transfer" and any(x["cross_seed"] for x in r["verified_reuse"]) for r in out),
       "collisions":sum(r["collisions"] for r in out),"errors":errors,"trials":out}
    write_json(root/"summary_extended_skills.json",report);print(json.dumps(report,indent=2));return report

def run(a):
    require(1<=a.learn_scenes<=10 and 0<=a.transfer_scenes<=10 and 0<=a.seed_base and 1<=a.timeout<=120 and a.model.strip(),"Bounded experiment configuration required")
    iam=Path(a.iam_root).resolve();sources=source_rows(a.seed_base,a.learn_scenes)
    transfer=list(range(a.seed_base+a.learn_scenes,a.seed_base+a.learn_scenes+a.transfer_scenes))
    seeds={r["seed"] for r in sources}|set(transfer)
    require(not seed_check(seeds)["missing"],"Model fold files required")
    manifest=hashes();inputs=preflight(HERE,iam,"pybullet",[(FAMILY,s) for s in sorted(seeds)])
    root=Path(a.experiment).resolve();root.mkdir(parents=True,exist_ok=False)
    plan={"version":VERSION,"profile":PROFILE,"seed_base":a.seed_base,"learn_scenes":a.learn_scenes,"transfer_scenes":a.transfer_scenes,
          "sources":sources,"transfer_seeds":transfer,"model":a.model,"timeout":a.timeout,"iam_root":str(iam),"hashes":manifest,"preflight":inputs,"think":False}
    write_json(root/"plan.json",plan)
    acquired=[]
    for row in sources:
        if launch(plan,row,root)==0:
            try:acquired.append(audit(plan,row,root))
            except Exception as ex:print("Acquisition audit failed:",str(ex),flush=True)
    registry=registry_from(acquired);write_json(root/LIBRARY,registry);load_registry(root/LIBRARY)
    replay=replay_rows(plan,registry["records"]);write_json(root/"replay_plan.json",replay)
    print("Verified extended skills:",len(registry["records"]),flush=True)
    for row in replay:launch(plan,row,root)
    return verify(root)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="cmd",required=True)
    r=sub.add_parser("run");r.add_argument("--iam-root",required=True);r.add_argument("--experiment",required=True)
    r.add_argument("--seed-base",type=int,default=2303000);r.add_argument("--learn-scenes",type=int,default=3);r.add_argument("--transfer-scenes",type=int,default=2)
    r.add_argument("--model",default="qwen3:1.7b");r.add_argument("--timeout",type=float,default=120)
    v=sub.add_parser("verify");v.add_argument("experiment",type=Path)
    c=sub.add_parser("_child");c.add_argument("--phase",choices=("learn","repeat","transfer"),required=True);c.add_argument("--seed",type=int,required=True)
    for k in ("iam-root","dataset","model","library"):c.add_argument("--"+k,required=True)
    c.add_argument("--timeout",type=float,required=True)
    a=p.parse_args()
    if a.cmd=="_child":child(a);return
    report=run(a) if a.cmd=="run" else verify(a.experiment.resolve())
    if not report["complete_and_verified"]:sys.exit(2)
if __name__=="__main__":main()
