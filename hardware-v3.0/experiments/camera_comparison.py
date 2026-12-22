"""Step 49A: preregistered, stationary camera-only comparison pilot.

One operator-authorized trial per invocation. Both arms use the identical
camera skill and detector; memory is a dispatch gate in one arm only.
No automatic retries, movement, memory admission, or model updates.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import sys
import tempfile
import time
import uuid

from experience_memory import repository as m
from experience_memory import retrieval as retrieval
from recovery import hardware_coordinator as h
from recovery import memory_reuse_trial as reuse
from recovery import camera_recovery as camera
from detection.failure_detector import load_config

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_COHORT=ROOT/"comparison_evidence"/"step49_camera_pilot"
DEFAULT_EVIDENCE=ROOT/"coordinator_evidence"
ORDER=("fixed","memory","memory","fixed","fixed","memory")
PINS={"coordinator_sha256":reuse.COORDINATOR_SHA256,
      "retrieval_sha256":"b79aa992c13b196c4653ba72dcbf93606e4c13e71070db2088ecc02c62a01278",
      "wrapper_sha256":"ae59fb6669a5ca7341e44891f26b1cf9673dc8b2a2d80a77f30b32796fd16788",
      "repository_sha256":"45d6d7031be2cb72dd20a7278ce356eb153ce02699cf36230bfeb1b3b77cd659"}


def digest(raw):return hashlib.sha256(raw).hexdigest()


def read_json(path):
    with Path(path).open("rb") as f: raw=f.read(4_000_001)
    m.need(0<len(raw)<=4_000_000,"Invalid JSON size: "+str(path))
    return m.parse(raw.decode("utf-8-sig")),raw


def write_json(path,data):
    raw=(json.dumps(data,indent=2,allow_nan=False)+"\n").encode()
    with Path(path).open("xb") as f:f.write(raw)


def live_pins():
    provenance=reuse.local_provenance()
    actual={"coordinator_sha256":h.fingerprint(h.__file__),
            "retrieval_sha256":h.fingerprint(retrieval.__file__),
            "wrapper_sha256":h.fingerprint(reuse.__file__),
            "repository_sha256":h.fingerprint(m.__file__)}
    m.need(actual==PINS,"Step 48/47 software provenance changed")
    return {**provenance,**actual}


def assignments():
    return [{"slot":i+1,"pair":i//2+1,"arm":arm} for i,arm in enumerate(ORDER)]


def init_cohort(cohort,manifest,evidence_root):
    memory=retrieval.read_manifest(manifest,evidence_root)
    # Verify exactly one frozen active source for this pilot.
    m.need(len(memory["entries"])==1,"This pilot requires exactly one prior active memory")
    raw=Path(manifest).read_bytes()
    m.need(digest(raw)==memory["sha256"],"Manifest changed during initialization")
    cohort=Path(cohort)
    cohort.mkdir(parents=True,exist_ok=False)
    with (cohort/"frozen_memory.json").open("xb") as f:f.write(raw)
    plan={"schema_version":1,"experiment":"step49a_camera_comparison_pilot",
          "cohort_id":uuid.uuid4().hex,"created_utc":datetime.now(timezone.utc).isoformat(),
          "manifest_sha256":memory["sha256"],"source_experience_id":memory["entries"][0]["experience_id"],
          "source_session":memory["entries"][0]["source_session"],
          "planned_trials":len(ORDER),"assignments":assignments(),
          "motion_commands":False,"autonomous_execution":False,"memory_updates":False,
          "provenance":{**m.PINNED,**PINS}}
    write_json(cohort/"plan.json",plan)
    return plan


def load_plan(cohort,evidence_root):
    plan,raw=read_json(Path(cohort)/"plan.json")
    m.check_flags(plan,schema_version=1,experiment="step49a_camera_comparison_pilot",
                  planned_trials=len(ORDER),motion_commands=False,autonomous_execution=False,memory_updates=False)
    m.need(m.hex_id(plan["cohort_id"]) and m.same(plan["assignments"],assignments()),"Plan mismatch")
    m.need(m.same(plan["provenance"],{**m.PINNED,**PINS}),"Plan provenance mismatch")
    memory=retrieval.read_manifest(Path(cohort)/"frozen_memory.json",evidence_root)
    m.need(memory["sha256"]==plan["manifest_sha256"] and len(memory["entries"])==1 and
           memory["entries"][0]["experience_id"]==plan["source_experience_id"] and
           memory["entries"][0]["source_session"]==plan["source_session"],"Frozen memory changed")
    return plan,digest(raw),memory


def slot_path(cohort,assignment):
    return Path(cohort)/("slot_%02d_%s"%(assignment["slot"],assignment["arm"]))


def metadata(plan,plan_hash,assignment):
    return {**assignment,"cohort_id":plan["cohort_id"],"plan_sha256":plan_hash,
            "manifest_sha256":plan["manifest_sha256"],"memory_updates":False}


def make_candidate(folder,result):
    # Keep this separate from the Step 47 admission filename during the frozen pilot.
    return {"experience_id":uuid.uuid4().hex,"schema_version":1,
            "record_type":"verified_supervised_controlled_camera_recovery",
            "eligible_for_autonomous_execution":False,"online_learning_performed":False,
            "operator_supervised":True,"source_run":folder.name,
            "skill_id":camera.SKILL_ID,"skill_version":camera.VERSION,
            "selection":result["selection"],"skill_result":result["skill"],
            "detector_resolutions":result["detector_resolutions"],
            "evidence_files":["events.jsonl","summary.json"]}


def validate_success(run):
    """Reuse Step 47's full validator without creating an admissible source in the cohort."""
    with tempfile.TemporaryDirectory() as d:
        projected=Path(d)/run.name
        projected.mkdir()
        for source,target in (("candidate_experience.json","verified_experience.json"),
                              ("summary.json","summary.json"),("events.jsonl","events.jsonl")):
            shutil.copyfile(run/source,projected/target)
        return m.validate(projected)


def audit_slot(cohort,plan,plan_hash,memory,a):
    out={**a,"status":"not_started"}
    path=slot_path(cohort,a)
    if not path.exists():return out
    out["status"]="incomplete"
    try:
        children=list(path.iterdir())
        m.need(len(children)==1 and children[0].is_dir(),"Missing or multiple trial directories")
        run=children[0]
        out["run"]=run.name
        if not (run/"summary.json").exists():
            out["reason"]="No completed summary"
            return out
        s,_=read_json(run/"summary.json")
        expected=metadata(plan,plan_hash,a)
        m.need(m.same(s["comparison_assignment"],expected),"Trial assignment mismatch")
        if s.get("status")!="verified":
            out.update(status="not_verified",reason=s.get("reason",s.get("status")),
                       fallback_attempted=s.get("fallback_attempted"),pause_attempted=s.get("pause_attempted"))
            return out
        v=validate_success(run); e=v["record"]; sel=e["selection"]; skill=e["skill_result"]
        with (run/"events.jsonl").open(encoding="utf-8-sig") as f:
            rows=[m.parse(line) for line in f]
        start=m.one(rows,"session_start")
        m.need(all(start[k]==val for k,val in plan["provenance"].items()),"Live pins differ")
        assignment=m.one(rows,"comparison_assignment")
        m.need(all(m.same(assignment[k],val) for k,val in expected.items()),"Assignment log mismatch")
        m.need(start["elapsed_sec"]<=assignment["elapsed_sec"]<=sel["fault_request_sec"],"Assignment not recorded before fault")
        m.need(sel["session_id"]!=plan["source_session"] and
               not set(sel["event_ids"].values())&memory["source_event_ids"],"Historical event reused as live")
        matches=[x for x in rows if x["event"]=="memory_match_retrieved"]
        dispatches=[x for x in rows if x["event"]=="memory_dispatch"]
        match=s.get("memory_match")
        retrieval_delay=None
        if a["arm"]=="memory":
            wanted=retrieval.retrieve(memory,sel,m.PINNED)
            m.need(wanted is not None and isinstance(match,dict),"No matching verified prior memory")
            m.need(all(m.same(match[k],val) for k,val in wanted.items()),"Recorded retrieval differs from required match")
            m.need(len(matches)==1 and len(dispatches)==1,"Expected one retrieval and dispatch")
            hit=matches[0]; dispatch=dispatches[0]
            m.need(all(m.same(hit[k],val) for k,val in wanted.items()),"Retrieval log mismatch")
            m.need(match["retrieved_at_sec"]==hit["elapsed_sec"] and
                   sel["selected_at_sec"]<=hit["elapsed_sec"]<=dispatch["elapsed_sec"]<=skill["resume_request_sec"],
                   "Memory dispatch timing mismatch")
            m.need(dispatch["experience_id"]==wanted["experience_id"] and
                   dispatch["skill_id"]==wanted["skill_id"] and
                   m.same(dispatch["live_event_ids"],sel["event_ids"]),"Dispatch trace mismatch")
            retrieval_delay=hit["elapsed_sec"]-sel["selected_at_sec"]
        else:
            m.need(match is None and not matches and not dispatches,"Fixed arm used memory")
        opened=max(t["opened_sec"] for t in e["detector_resolutions"])
        closed=max(t["time_sec"] for t in e["detector_resolutions"])
        out.update(status="verified",experience_id=e["experience_id"],session_id=sel["session_id"],
                   live_event_ids=sel["event_ids"],evidence_hashes=v["hashes"],
                   detection_latency_sec=opened-sel["fault_request_sec"],
                   recovery_verification_latency_sec=v["latency_sec"],
                   end_to_end_sec=max(closed,skill["verified_sec"])-sel["fault_request_sec"],
                   selection_to_memory_retrieval_sec=retrieval_delay,
                   memory_match_experience_id=None if match is None else match["experience_id"],
                   fallback_attempted=False)
        return out
    except (m.Rejected,KeyError,TypeError,ValueError,OSError) as exc:
        out.update(status="invalid_evidence",reason=str(exc))
        return out


def report(cohort,evidence_root):
    plan,ph,memory=load_plan(cohort,evidence_root)
    rows=[audit_slot(cohort,plan,ph,memory,a) for a in plan["assignments"]]
    seen_sessions=set();seen_experiences=set();seen_ids=set()
    for x in rows:
        if x["status"]!="verified":continue
        ids=set(x["live_event_ids"].values())
        if x["session_id"] in seen_sessions or x["experience_id"] in seen_experiences or ids&seen_ids:
            x.update(status="invalid_evidence",reason="Duplicate cohort identity")
        seen_sessions.add(x["session_id"]);seen_experiences.add(x["experience_id"]);seen_ids.update(ids)
    arms={}
    for arm in ("fixed","memory"):
        cohort_rows=[x for x in rows if x["arm"]==arm]
        good=[x for x in cohort_rows if x["status"]=="verified"]
        metrics={}
        for field in ("detection_latency_sec","recovery_verification_latency_sec","end_to_end_sec",
                      "selection_to_memory_retrieval_sec"):
            values=[x[field] for x in good if x[field] is not None]
            metrics[field]={"mean":statistics.mean(values),"min":min(values),"max":max(values)} if values else None
        arms[arm]={"planned":len(cohort_rows),"attempted":sum(x["status"]!="not_started" for x in cohort_rows),
                   "verified":len(good),"not_verified_or_incomplete":sum(x["status"] not in ("verified","not_started") for x in cohort_rows),
                   "metrics_verified_trials_only":metrics}
    pairs=[]
    for i in range(1,4):
        p=[x for x in rows if x["pair"]==i]
        if all(x["status"]=="verified" for x in p):
            f=next(x for x in p if x["arm"]=="fixed"); mem=next(x for x in p if x["arm"]=="memory")
            pairs.append({"pair":i,"memory_minus_fixed_end_to_end_sec":mem["end_to_end_sec"]-f["end_to_end_sec"],
                          "memory_minus_fixed_verification_sec":mem["recovery_verification_latency_sec"]-f["recovery_verification_latency_sec"]})
    return {"experiment":plan["experiment"],"cohort_id":plan["cohort_id"],"plan_sha256":ph,
            "complete_and_verified":all(x["status"]=="verified" for x in rows),
            "planned_trials":len(rows),"arms":arms,"paired_differences":pairs,"trials":rows,
            "interpretation":"Descriptive paired pilot; same recovery action in both arms; no learning or superiority claim."}


def run_next(cohort,evidence_root,slot,authorized):
    m.need(authorized,"Both operator authorization flags required")
    pins=live_pins()
    plan,ph,memory=load_plan(cohort,evidence_root)
    m.need(type(slot) is int and 1<=slot<=len(ORDER),"Invalid slot number")
    existing=report(cohort,evidence_root)
    m.need(all(x["status"]=="verified" for x in existing["trials"][:slot-1]),"Earlier slot incomplete or unverified; stop for review")
    m.need(all(x["status"]=="not_started" for x in existing["trials"][slot-1:]),"Slot already attempted or order invalid")
    a=plan["assignments"][slot-1]
    assignment=metadata(plan,ph,a)
    folder=slot_path(cohort,a)
    folder.mkdir(exist_ok=False) # irreversible attempt marker, prevents silent retries
    log=h.Evidence(folder,"trial")
    log.emit("session_start",mode="trial",operator_authorized=True,stationary_localization_checks=False,
             motion_commands=False,registry=h.validate_registry(),**pins)
    log.emit("comparison_assignment",**assignment)
    io=camera.RobotIO("127.0.0.1")
    config=load_config()
    observer=h.Observer(io.base,log,config)
    dispatch=reuse.MemoryDispatch(memory,m.PINNED,observer) if a["arm"]=="memory" else None
    observer.start()
    result={"status":"blocked","experience_eligible":False}
    try:
        result=h.run_trial(observer,io,log,config,authorized=True,
                           skill_run=dispatch if dispatch is not None else camera.run)
    except KeyboardInterrupt:
        result.update(status="aborted_by_operator",experience_eligible=False)
    except Exception as exc:
        result["reason"]=str(exc)
    finally:
        observer.close()
    final=observer.snapshot()
    result["detector_final"]=final
    result["comparison_assignment"]=assignment
    result["memory_match"]=dispatch.match if dispatch is not None else None
    result["admitted_to_memory"]=False
    if result.get("experience_eligible"):
        try:
            m.need(bool(h.verify_resolution(final,result["selection"])),"Final detector resolution failed")
            m.need(dispatch is None or dispatch.match is not None,"Memory match missing")
        except Exception as exc:
            result.update(status="blocked",experience_eligible=False,reason=str(exc))
    log.save("summary.json",result)
    if result.get("experience_eligible"):
        log.save("candidate_experience.json",make_candidate(log.folder,result))
    final_audit=audit_slot(cohort,plan,ph,memory,a)
    print("SLOT RESULT:",json.dumps(final_audit,allow_nan=False),flush=True)
    print("Saved:",log.folder,flush=True)
    if result.get("manual_restoration_required"):
        print("MANUAL CHECK REQUIRED: camera restoration could not be confirmed.",flush=True)
    return 0 if final_audit["status"]=="verified" else 1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort",type=Path,default=DEFAULT_COHORT)
    p.add_argument("--evidence-root",type=Path,default=DEFAULT_EVIDENCE)
    sub=p.add_subparsers(dest="action",required=True)
    i=sub.add_parser("init");i.add_argument("--manifest",required=True,type=Path)
    n=sub.add_parser("next");n.add_argument("--slot",required=True,type=int)
    n.add_argument("--confirm-stationary",action="store_true");n.add_argument("--authorize-camera-recovery",action="store_true")
    q=sub.add_parser("audit");q.add_argument("--output",type=Path)
    a=p.parse_args()
    try:
        if a.action=="init":
            live_pins()
            result=init_cohort(a.cohort,a.manifest,a.evidence_root)
        elif a.action=="next":
            return run_next(a.cohort,a.evidence_root,a.slot,a.confirm_stationary and a.authorize_camera_recovery)
        else:
            result=report(a.cohort,a.evidence_root)
            if a.output:
                a.output.parent.mkdir(parents=True,exist_ok=True)
                write_json(a.output,result)
        print(json.dumps(result,indent=2,allow_nan=False))
        return 0 if a.action=="init" or result["complete_and_verified"] else 1
    except (m.Rejected,h.Blocked,OSError,KeyError,TypeError,ValueError) as exc:
        print(json.dumps({"status":"blocked","reason":str(exc)}),file=sys.stderr)
        return 1


if __name__=="__main__":raise SystemExit(main())
