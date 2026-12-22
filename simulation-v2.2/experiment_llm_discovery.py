"""Additive V2.2 exploratory paired study: local-only vs early LLM consultation.
No changes to installed skills, safety checks, model weights or memory commits.
"""
import argparse, contextlib, hashlib, io, json, subprocess, sys, time
from pathlib import Path
from unittest.mock import patch
from collections import Counter
from carp_v21_policy import route as normal_route, local_intents
from carp_v146_symbolic import complete
from carp_v09c_release import PROFILES, child_args, preflight
from continual_v18 import seed_check
from summarize_v07a import read, one

HERE = Path(__file__).resolve().parent
ARMS = ("local", "escalate")
# Identical existing simulator settings mechanisms: xy meters, yaw degrees,
# docking xy meters, docking yaw degrees, detection miss rate, pixel noise.
# These are challenge distributions, not individual forced failures.
CHALLENGES = {
    "borderline_dock_yaw": ("dock", (.055, 32, .045, 9, 0, 0)),
    "compound_light_perception": ("perception", (.045, 30, .070, 14, .08, 3)),
    "compound_moderate_perception": ("perception", (.05, 28, .075, 15, .12, 5)),
}

def policy(arm):
    return "local-first" if arm == "local" else "consult-first"

def route(config, q):
    # Built-in V2.1 consultation policy; same local baseline and limits.
    return normal_route(config, q)

def no_think_transport(url, payload, headers, timeout, local):
    from carp_v20_provider import post_json
    require(local, "Discovery uses local Ollama only")
    return post_json(url, {**payload, "think": False}, headers, timeout, local)

def install_profile(challenge):
    family, profile = CHALLENGES[challenge]
    return family, patch.dict(PROFILES, {family: profile})

def file_hash(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def release_hashes():
    # Additional experiment files are intentionally not in the unchanged release manifest.
    hashes={}
    for line in (HERE/"SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, relative=line.split("  ",1)
        observed=file_hash(HERE/relative)
        require(observed==expected,"Release file changed: "+relative)
        hashes[relative]=observed
    return hashes

def read_json(p):
    return json.loads(p.read_text(encoding="utf-8"))

def write_json(p, data):
    p.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")

def child_args_for(plan, row, dataset):
    return [sys.executable, "-u", str(Path(__file__).resolve()), "_child", "--challenge", row["challenge"],
            "--arm", row["arm"], "--iam-root", plan["iam_root"], "--dataset", str(dataset),
            "--seed", str(row["seed"]), "--llm-model", plan["llm_model"], "--llm-timeout", str(plan["llm_timeout"])]

def child(a):
    import iam_carp_v21 as entry
    family, scope = install_profile(a.challenge)
    provider = "local" if a.arm == "local" else "ollama"
    args = ["iam_carp_v21.py", "--iam-root", a.iam_root, "--dataset", a.dataset,
            "--scenario", family, "--backend", "pybullet", "--seed", str(a.seed),
            "--provider", provider, "--assist-after", "0", "--assist-rounds", "2",
            "--consultation-policy", policy(a.arm), "--llm-model", a.llm_model,
            "--llm-timeout", str(a.llm_timeout)]
    original_provider = entry.AutomaticProvider
    def no_think_provider(*args, **kwargs):
        kwargs["transport"] = no_think_transport
        return original_provider(*args, **kwargs)
    with scope, patch.object(entry, "AutomaticProvider", no_think_provider), patch("sys.argv", args):
        entry.main()

def schedule(base, per):
    rows = []
    for i in range(per):
        for j, challenge in enumerate(CHALLENGES):
            seed = base + i*len(CHALLENGES) + j
            arms = ARMS if (i+j)%2 == 0 else ARMS[::-1]
            for arm in arms:
                rows.append({"challenge":challenge,"seed":seed,"arm":arm,
                             "dataset":f"{challenge}_{seed}_{arm}"})
    return rows

def require(ok, msg):
    if not ok: raise ValueError(msg)

def audit_trial(plan, row, dataset):
    import verify_v21
    family, scope = install_profile(row["challenge"])
    cfg = read_json(dataset/"release_v21.json")
    expected = {"version":"2.1","backend":"pybullet","family":family,"seed":row["seed"],
                "provider":"local" if row["arm"]=="local" else "ollama",
                "consultation_policy":policy(row["arm"]),"assist_after":0,"max_assistance_rounds":2,
                "candidate_context":"hidden","arbitration_mode":"intent-only","library_sha256":None,
                "memory_initially_exists":False,"reuse_policy":"exact","mode":"simulation_only",
                "llm_model":plan["llm_model"],"llm_timeout":plan["llm_timeout"],"fallback_provider":None}
    for k,v in expected.items(): require(cfg.get(k)==v, f"Config mismatch: {k}")
    require(Path(cfg["memory_file"]).resolve()==(dataset/"memory.json").resolve(),"Memory not isolated")
    with scope:
        _, argv=child_args("dynamic_aem",family,row["seed"],Path(plan["iam_root"]),dataset,dataset/"memory.json","pybullet")
        require(cfg["engine_argv"]==argv,"Native engine settings mismatch")
        with patch.object(verify_v21,"route",route), contextlib.redirect_stdout(io.StringIO()):
            report=verify_v21.verify(dataset)
    scene=one(dataset/"scenes.jsonl"); t=one(dataset/"trials.jsonl")
    m=t["metrics"]
    require(scene["scenario"]==family and scene["seed"]==row["seed"] and m["seed"]==row["seed"],"Scene mismatch")
    require(type(m["transfers_planned"]) is int and m["transfers_planned"]>0,"Invalid transfer count")
    if row["arm"]=="local":require(report["llm_calls"]==0,"Local control called LLM")
    actions=read(dataset/"actions.jsonl")
    return {"success":bool(report["mission_success"] and report["collisions"]==0 and m["transfers_ok"]==m["transfers_planned"]),
            "collisions":report["collisions"],"unsafe_actions":sum(a["safe_after"] is not True for a in actions),
            "transfers":m["transfers_ok"],"transfers_planned":m["transfers_planned"],
            "llm_calls":report["llm_calls"],"llm_status_counts":report["llm_status_counts"],
            "scene_offsets":scene["offsets"],
            "events":read(dataset/"assistance_v21.jsonl"),
            "outcomes":read(dataset/"episode_outcomes_v07c.jsonl")}

# Compare precisely the recorded pre-consultation context, ignoring generated
# request IDs and routing labels. Do not claim unrecorded physical state equality.
MATCH_KEYS=("cell","reason","state","observation","prior_execution","executed_steps",
            "remaining_hard_steps","remaining_hard_plans","available_skills","assist_round",
            "excluded_failed_actions","candidates","adapter_last_failure_kind","max_sequence_length")

def same_context(a,b):
    return all(k in a and k in b and a[k]==b[k] for k in MATCH_KEYS)

def evidence(local, assisted):
    if not (not local["success"] and assisted["success"] and
            local["collisions"]==assisted["collisions"]==0 and
            local["unsafe_actions"]==assisted["unsafe_actions"]==0):
        return []
    le=local["events"]; ae=assisted["events"]
    lr=[e for e in le if e["kind"]=="NEEDS_ASSISTANCE"]
    out=[]
    for e in ae:
        if e["kind"]!="NEEDS_ASSISTANCE":continue
        q=e["request"];rid=q["request_id"]
        if q["provider"]!="ollama":continue
        # First consultation in mission only; later checkpoints may be affected
        # by earlier model choices, even when symbolic observations happen to match.
        prior=ae[:ae.index(e)]
        if any(r["kind"]=="LLM_CALL_STARTED" for r in prior):break
        if q["routing_reason"]!="consult_first" or q["assist_round"]!=1:continue
        matches=[r for r in lr if same_context(r["request"],q) and
                 any(o["episode"]==r["episode"] and o["result"]=="SAFE_STOP" for o in local["outcomes"])]
        if len(matches)!=1:continue
        lreq=matches[0]; lid=lreq["request"]["request_id"]
        sel=next((r for r in ae if r["kind"]=="ASSIST_SELECTED" and r["request_id"]==rid),None)
        reply=next((r for r in ae if r["kind"]=="LLM_CALL_RESULT" and r["request_id"]==rid),None)
        if not sel or not sel["llm_indices"] or not reply or reply["status"]!="parsed":continue
        receipts=[r for r in ae if r["kind"]=="ASSIST_ACTION_RESULT" and r["request_id"]==rid]
        if [r["action"] for r in receipts]!=sel["actions"] or not all(
                r["verified"] and r["safe_after"] and r["retained_outcome"] for r in receipts):continue
        if not any(o["episode"]==e["episode"] and o["result"]=="SUCCESS" for o in assisted["outcomes"]):continue
        lp={tuple(p) for intent in local_intents(lreq["request"]) for p in complete(lreq["request"],intent["actions"])}
        local_sel=next((r for r in le if r["kind"]=="ASSIST_SELECTED" and r["request_id"]==lid),None)
        native={tuple(p["actions"]) for p in q["candidates"]}
        out.append({"cell":q["cell"],"round":q["assist_round"],"reason":q["routing_reason"],
                    "local_request_id":lid,"llm_request_id":rid,"same_recorded_context":True,
                    "prior_execution":q["prior_execution"],"observation":q["observation"],
                    "local_selected":local_sel["actions"] if local_sel else None,
                    "local_pool_size":len(lp),"llm_proposals":reply["proposals"],
                    "executed_verified_sequence":sel["actions"],
                    "outside_local_intent_pool":tuple(sel["actions"]) not in lp,
                    "outside_native_candidate_pool":tuple(sel["actions"]) not in native,
                    "local_episode":"SAFE_STOP","llm_episode":"SUCCESS",
                    "local_mission":False,"llm_mission":True})
    return out

def first_consultation(local, assisted):
    ae=assisted["events"];le=local["events"]
    req=next((e for e in ae if e["kind"]=="NEEDS_ASSISTANCE" and
              e["request"]["provider"]=="ollama"),None)
    if req is None:return None
    q=req["request"];rid=q["request_id"]
    match=[e for e in le if e["kind"]=="NEEDS_ASSISTANCE" and same_context(e["request"],q)]
    if len(match)!=1:return {"same_recorded_context":False,"cell":q["cell"]}
    lreq=match[0]["request"];lid=lreq["request_id"]
    pool={tuple(p) for i in local_intents(lreq) for p in complete(lreq,i["actions"])}
    native={tuple(p["actions"]) for p in q["candidates"]}
    arb=next((r for r in ae if r["kind"]=="ASSIST_ARBITRATION" and r["request_id"]==rid),{})
    proposed={tuple(r["actions"]) for r in arb.get("ranked",[]) if r.get("llm_indices")}
    sel=next((r for r in ae if r["kind"]=="ASSIST_SELECTED" and r["request_id"]==rid),{})
    base=next((r for r in le if r["kind"]=="ASSIST_SELECTED" and r["request_id"]==lid),{})
    reply=next((r for r in ae if r["kind"]=="LLM_CALL_RESULT" and r["request_id"]==rid),{})
    receipts=[r for r in ae if r["kind"]=="ASSIST_ACTION_RESULT" and r["request_id"]==rid]
    return {"same_recorded_context":True,"cell":q["cell"],"round":q["assist_round"],
            "initial_failure":q["observation"].get("initial_failure"),
            "actual_llm_status":reply.get("status"),"available_skills":[s["name"] for s in q["available_skills"]],
            "llm_proposals":reply.get("proposals",[]),"local_selected":base.get("actions"),
            "llm_arm_selected":sel.get("actions"),"llm_credited_selection":bool(sel.get("llm_indices")),
            "local_intent_pool_size":len(pool),"native_pool_size":len(native),
            "llm_candidate_count":len(proposed),"outside_both_pools":[list(p) for p in sorted(proposed-pool-native)],
            "action_results":[{"action":r["action"],"verified":r["verified"],"safe_after":r["safe_after"]} for r in receipts]}


def evaluate_pair(local, assisted):
    require(local["scene_offsets"]==assisted["scene_offsets"],"Scene offsets unequal")
    status=("both_success" if local["success"] and assisted["success"] else
            "local_only" if local["success"] else "llm_only" if assisted["success"] else "both_failed")
    cases=evidence(local,assisted)
    return {"outcome":status,"first_consultation":first_consultation(local,assisted),
            "verified_rescues":cases,"novel_rescue":any(
        c["outside_local_intent_pool"] and c["outside_native_candidate_pool"] for c in cases)}

def verify(root):
    plan=read_json(root/"plan.json")
    require(plan["version"]=="2.2-case-discovery-1" and plan["challenges"]==json.loads(json.dumps(CHALLENGES)),"Unexpected protocol")
    require(plan["ollama_think"] is False and plan["consultation"]=="early_after_native_failure","Unexpected treatment")
    require(plan["rows"]==schedule(plan["seed_base"],plan["per_challenge"]),"Schedule changed")
    require(plan["release_hashes"]==release_hashes(),"Release provenance changed")
    require(plan["runner_sha256"]==file_hash(Path(__file__)),"Experiment runner changed")
    ledger=read(root/"runs.jsonl")
    require([r["dataset"] for r in ledger]==[r["dataset"] for r in plan["rows"][:len(ledger)]],"Ledger order mismatch")
    by={};errors=[]
    for row in plan["rows"]:
        rd=next((r for r in ledger if r["dataset"]==row["dataset"]),None)
        try:
            require(rd is not None and rd["exit_code"]==0,"Missing or failed process")
            by[row["dataset"]]=audit_trial(plan,row,root/row["dataset"])
        except Exception as ex:errors.append({"dataset":row["dataset"],"error":str(ex)})
    pairs=[]
    for row in plan["rows"]:
        if row["arm"]!="local":continue
        k=row["dataset"];other=k.removesuffix("_local")+"_escalate"
        if k not in by or other not in by:continue
        try:p=evaluate_pair(by[k],by[other])
        except Exception as ex:errors.append({"dataset":k,"error":str(ex)});continue
        pairs.append({"seed":row["seed"],"challenge":row["challenge"],**p})
    report={"planned_pairs":len(plan["rows"])//2,"matched_pairs":len(pairs),"complete_and_verified":not errors,
            "outcomes":dict(Counter(p["outcome"] for p in pairs)),
            "verified_rescue_pairs":sum(bool(p["verified_rescues"]) for p in pairs),
            "novel_rescue_pairs":sum(p["novel_rescue"] for p in pairs),
            "llm_status_counts":dict(sum((Counter(r["llm_status_counts"]) for r in by.values()),Counter())),
            "collisions":sum(r["collisions"] for r in by.values()),"errors":errors,"pairs":pairs}
    write_json(root/"summary_discovery.json",report)
    print(json.dumps(report,indent=2))
    return report

def run(a):
    require(1<=a.per_challenge<=30 and a.seed_base>=0 and 1<=a.llm_timeout<=120 and a.llm_model.strip(),"Invalid study settings")
    rows=schedule(a.seed_base,a.per_challenge)
    seeds={r["seed"] for r in rows}
    folds=seed_check(seeds)
    require(not folds["missing"],"Model fold files required")
    iam=Path(a.iam_root).resolve()
    inputs=preflight(HERE,iam,"pybullet",[(CHALLENGES[r["challenge"]][0],r["seed"]) for r in rows if r["arm"]=="local"])
    hashes=release_hashes()
    root=Path(a.experiment).resolve();root.mkdir(parents=True,exist_ok=False)
    plan={"version":"2.2-case-discovery-1","seed_base":a.seed_base,"per_challenge":a.per_challenge,
          "iam_root":str(iam),"llm_model":a.llm_model,"llm_timeout":a.llm_timeout,
          "challenges":CHALLENGES,"rows":rows,"fold_check":folds,"preflight":inputs,
          "ollama_think":False,"consultation":"early_after_native_failure",
          "release_hashes":hashes,"runner_sha256":file_hash(Path(__file__))}
    write_json(root/"plan.json",plan)
    for row in rows:
        print("=== "+row["dataset"]+" ===",flush=True)
        start=time.perf_counter()
        with (root/(row["dataset"]+".log")).open("w",encoding="utf-8") as log:
            rc=subprocess.run(child_args_for(plan,row,root/row["dataset"]),cwd=HERE,stdout=log,stderr=subprocess.STDOUT).returncode
        with (root/"runs.jsonl").open("a",encoding="utf-8") as f:
            f.write(json.dumps({**row,"exit_code":rc,"wall_seconds":round(time.perf_counter()-start,3)})+"\n")
        print("exit =",rc,flush=True)
    return verify(root)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="cmd",required=True)
    p=sub.add_parser("run");p.add_argument("--iam-root",required=True);p.add_argument("--experiment",required=True)
    p.add_argument("--seed-base",type=int,default=2302000);p.add_argument("--per-challenge",type=int,default=2)
    p.add_argument("--llm-model",default="qwen3:1.7b");p.add_argument("--llm-timeout",type=float,default=120)
    p=sub.add_parser("verify");p.add_argument("experiment",type=Path)
    p=sub.add_parser("_child");p.add_argument("--challenge",choices=CHALLENGES,required=True)
    p.add_argument("--arm",choices=ARMS,required=True);p.add_argument("--iam-root",required=True)
    p.add_argument("--dataset",required=True);p.add_argument("--seed",type=int,required=True)
    p.add_argument("--llm-model",required=True);p.add_argument("--llm-timeout",type=float,required=True)
    a=parser.parse_args()
    if a.cmd=="_child":child(a);return
    r=run(a) if a.cmd=="run" else verify(a.experiment.resolve())
    if not r["complete_and_verified"]:sys.exit(2)

if __name__=="__main__":main()
