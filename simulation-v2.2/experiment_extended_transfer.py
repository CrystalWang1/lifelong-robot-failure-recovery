"""Confirm frozen V2.3 extended skill replay on predeclared fresh simulation seeds."""
import argparse,contextlib,io,json,shutil,subprocess,sys
from pathlib import Path
from unittest.mock import patch
import experiment_extended_skill as exp
from carp_extended_retrieval import lookup
from carp_v09c_release import PROFILES,child_args,preflight
from continual_v18 import seed_check
from carp_v15_library import load_registry,digest
from carp_extended_skill import require,sha
from summarize_v07a import read,one
HERE=exp.HERE
VERSION="2.3.1-extended-transfer"
LIBRARY=exp.LIBRARY

def hashes():
    return {**exp.hashes(),"transfer_runner":sha(Path(__file__)),
            "retrieval":sha(HERE/"carp_extended_retrieval.py")}

def source_info(source):
    with patch.object(exp,"write_json",lambda *_:None),contextlib.redirect_stdout(io.StringIO()):
        report=exp.verify(source)
    require(report["complete_and_verified"] and report["verified_extended_skills"]>0,
            "Source acquisition must be complete with verified skills")
    plan=exp.read_json(source/"plan.json")
    registry=load_registry(source/LIBRARY)
    return plan,registry

def schedule(source_plan,base,count):
    require(type(base) is int and base>=0 and type(count) is int and 1<=count<=20,"Invalid seed schedule")
    seeds=list(range(base,base+count))
    past={r["seed"] for r in source_plan["sources"]}|set(source_plan["transfer_seeds"])
    require(not past.intersection(seeds),"Previously used acquisition or transfer seed")
    require(not seed_check(set(seeds))["missing"],"Model fold files required")
    return [{"seed":s,"dataset":f"fresh_{s}"} for s in seeds]

def child(a):
    import iam_carp_v21 as entry
    args=["iam_carp_v21.py","--iam-root",a.iam_root,"--dataset",a.dataset,
          "--scenario",exp.FAMILY,"--seed",str(a.seed),"--backend","pybullet",
          "--assist-after","0","--assist-rounds","2","--provider","library",
          "--consultation-policy","local-first","--skill-library",a.library,
          "--reuse-policy","functional","--llm-model",a.model,"--llm-timeout",str(a.timeout)]
    with patch.dict(PROFILES,{exp.FAMILY:exp.PROFILE}),patch.object(entry,"lookup",lookup),patch("sys.argv",args):
        entry.main()

def audit(plan,row,root,registry):
    import verify_v21
    dataset=root/row["dataset"];cfg=exp.read_json(dataset/"release_v21.json")
    expected={"version":"2.1","family":exp.FAMILY,"backend":"pybullet","seed":row["seed"],"mode":"simulation_only",
        "provider":"library","consultation_policy":"local-first","arbitration_mode":"intent-only","candidate_context":"hidden",
        "assist_after":0,"max_assistance_rounds":2,"memory_initially_exists":False,"reuse_policy":"functional",
        "library_sha256":digest(registry),"llm_model":plan["model"],"llm_timeout":plan["timeout"]}
    for k,v in expected.items():require(cfg.get(k)==v,"Trial configuration mismatch: "+k)
    require(Path(cfg["memory_file"]).resolve()==(dataset/"memory.json").resolve(),"Memory isolation failed")
    require(load_registry(dataset/"library_snapshot_v21.json")==registry,"Library snapshot mismatch")
    with patch.dict(PROFILES,{exp.FAMILY:exp.PROFILE}):
        _,args=child_args("dynamic_aem",exp.FAMILY,row["seed"],Path(plan["iam_root"]),dataset,dataset/"memory.json","pybullet")
        require(cfg["engine_argv"]==args,"Native engine configuration mismatch")
        with patch.object(verify_v21,"lookup",lookup),contextlib.redirect_stdout(io.StringIO()):
            report=verify_v21.verify(dataset)
    m=one(dataset/"trials.jsonl")["metrics"];scene=one(dataset/"scenes.jsonl")
    require(scene["scenario"]==exp.FAMILY and scene["seed"]==m["seed"]==row["seed"],"Scene mismatch")
    require(type(m["transfers_planned"]) is int and m["transfers_planned"]>0,"Invalid transfer count")
    events=read(dataset/"assistance_v21.jsonl")
    require(report["llm_calls"]==0 and not any(e["kind"] in ("LLM_CALL_STARTED","LLM_CALL_RESULT","EXTENDED_SKILL_DEFINITIONS") for e in events),"Unexpected model call")
    success=bool(report["mission_success"] and m["transfers_ok"]==m["transfers_planned"])
    actual=read(dataset/"actions.jsonl");unsafe=sum(a["safe_after"] is not True for a in actual)
    allowed={r["skill_id"]:r for r in registry["records"]};reused=[]
    for x in report["library_selection_evidence"]:
        rec=allowed[x["skill_id"]]
        require(x["cross_seed"] and x["source_seed"]!=row["seed"] and not x["adapted"]
                and not x["state_changes"] and x["actions"]==rec["actions"],"Not unchanged cross-seed replay")
        if success and not unsafe and report["collisions"]==0 and x["verified_success"]:
            reused.append({"skill_id":x["skill_id"],"name":rec["extended_skill"]["name"],
                "source_seed":x["source_seed"],"actions":x["actions"],
                "distance_rms":x["distance_rms"],"beyond_legacy_geometry":not x["v16_geometry_eligible"]})
    return {**row,"mission_success":success,"collisions":report["collisions"],"unsafe_actions":unsafe,
            "llm_calls":report["llm_calls"],"library_selections":report["library_selections"],
            "library_no_match_requests":report["library_no_match_requests"],"verified_reuse":reused}

def verify(root):
    root=root.resolve();plan=exp.read_json(root/"plan.json")
    require(plan["version"]==VERSION and plan["hashes"]==hashes()
            and plan["profile"]==list(exp.PROFILE) and plan["policy"]=="functional_exact_contract","Protocol or source changed")
    source=Path(plan["source"]);sp,registry=source_info(source)
    require(plan["source_plan_sha256"]==sha(source/"plan.json") and
            plan["library_sha256"]==sha(source/LIBRARY)==sha(root/LIBRARY) and
            load_registry(root/LIBRARY)==registry,"Frozen source library changed")
    require(plan["iam_root"]==sp["iam_root"] and plan["model"]==sp["model"] and plan["timeout"]==sp["timeout"],"Source settings changed")
    rows=schedule(sp,plan["seed_base"],plan["scenes"])
    require(rows==plan["schedule"],"Predeclared schedule changed")
    require(plan["preflight"]["iam_source_hashes"]==sp["preflight"]["iam_source_hashes"],"IAM source differs from acquisition")
    current=preflight(HERE,Path(plan["iam_root"]),"pybullet",[(exp.FAMILY,r["seed"]) for r in rows])
    require(current["iam_source_hashes"]==plan["preflight"]["iam_source_hashes"],"IAM source changed since transfer")
    ledger=read(root/"runs.jsonl")
    require(len(ledger)==len(rows),"Incomplete run ledger")
    trials=[];errors=[]
    for row,entry in zip(rows,ledger):
        try:
            require(entry=={**row,"exit_code":0},"Missing, failed or inconsistent process")
            trials.append(audit(plan,row,root,registry))
        except Exception as exc:errors.append({"dataset":row["dataset"],"error":str(exc)})
    report={"complete_and_verified":not errors,"planned_fresh_scenes":len(rows),"audited_scenes":len(trials),
            "frozen_extended_skills":len(registry["records"]),
            "mission_successes":sum(t["mission_success"] for t in trials),
            "cross_seed_reuse_successes":sum(bool(t["verified_reuse"]) for t in trials),
            "llm_calls":sum(t["llm_calls"] for t in trials),"collisions":sum(t["collisions"] for t in trials),
            "unsafe_actions":sum(t["unsafe_actions"] for t in trials),"errors":errors,"trials":trials}
    exp.write_json(root/"summary_extended_transfer.json",report);print(json.dumps(report,indent=2));return report

def run(a):
    source=Path(a.source).resolve();sp,registry=source_info(source)
    iam=Path(a.iam_root).resolve()
    require(str(iam)==sp["iam_root"],"Use the same IAM checkout as acquisition")
    rows=schedule(sp,a.seed_base,a.scenes)
    manifest=hashes()
    inputs=preflight(HERE,iam,"pybullet",[(exp.FAMILY,r["seed"]) for r in rows])
    require(inputs["iam_source_hashes"]==sp["preflight"]["iam_source_hashes"],"IAM source differs from acquisition")
    root=Path(a.experiment).resolve();root.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(source/LIBRARY,root/LIBRARY)
    plan={"version":VERSION,"source":str(source),"source_plan_sha256":sha(source/"plan.json"),
          "library_sha256":sha(root/LIBRARY),"profile":exp.PROFILE,"policy":"functional_exact_contract",
          "seed_base":a.seed_base,"scenes":a.scenes,"schedule":rows,"iam_root":str(iam),
          "model":sp["model"],"timeout":sp["timeout"],"hashes":manifest,"preflight":inputs}
    exp.write_json(root/"plan.json",plan)
    for row in rows:
        require(sha(root/LIBRARY)==plan["library_sha256"],"Frozen registry changed")
        print("=== "+row["dataset"]+" ===",flush=True)
        argv=[sys.executable,"-u",str(Path(__file__).resolve()),"_child","--seed",str(row["seed"]),
              "--iam-root",str(iam),"--dataset",str(root/row["dataset"]),"--library",str(root/LIBRARY),
              "--model",plan["model"],"--timeout",str(plan["timeout"])]
        with (root/(row["dataset"]+".log")).open("w",encoding="utf-8") as out:
            code=subprocess.run(argv,cwd=HERE,stdout=out,stderr=subprocess.STDOUT).returncode
        with (root/"runs.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps({**row,"exit_code":code})+"\n")
        print("exit =",code,flush=True)
    return verify(root)

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest="cmd",required=True)
    r=s.add_parser("run")
    for k in ("source","experiment","iam-root"):r.add_argument("--"+k,required=True)
    r.add_argument("--seed-base",type=int,default=2303005);r.add_argument("--scenes",type=int,default=4)
    v=s.add_parser("verify");v.add_argument("experiment",type=Path)
    c=s.add_parser("_child");c.add_argument("--seed",type=int,required=True)
    for k in ("iam-root","dataset","library","model"):c.add_argument("--"+k,required=True)
    c.add_argument("--timeout",type=float,required=True)
    a=p.parse_args()
    if a.cmd=="_child":child(a);return
    result=run(a) if a.cmd=="run" else verify(a.experiment)
    if not result["complete_and_verified"]:sys.exit(2)
if __name__=="__main__":main()
