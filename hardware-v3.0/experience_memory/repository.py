"""Offline verified experience repository for the Step 46 camera experiment.

No ROS, networking, skill execution, or model updates. A retained record is
evidence for a controlled, supervised recovery, never authorization to act.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "runtime" / "experience_memory" / "verified_experiences.sqlite3"
CAPACITY = 100
FILES = ("verified_experience.json", "summary.json", "events.jsonl")
RULES = {"F02:camera", "F02:camera_jpeg"}
# Exactly the validated Step 46 versions deployed in the reported trial.
PINNED = {
    "detector_sha256": "75df2da1a9466f44126ae3956d505111b74479337335a721c8cb9f79aab3791a",
    "thresholds_sha256": "90084bbbea22e428bd26a2be6e105614ee03d2b030aa5a57516783fc530e6d2a",
    "skill_sha256": "b2a40626dc132ac04f1f0814b3e125fcb1f2496ec3a195a3f428078e13e596d0",
    "registry_sha256": "01f323c1ae69c6b8c3a47b23869dad9c0051793ce72db4c234fd538dd46aa946"
}


class Rejected(ValueError):
    pass


def need(condition, message):
    if not condition:
        raise Rejected(message)


def numeric(x):
    return type(x) in (int, float) and math.isfinite(x)


def hex_id(x):
    return isinstance(x,str) and re.fullmatch(r"[0-9a-f]{32}", x) is not None


def same(a,b):
    return json.dumps(a,sort_keys=True,allow_nan=False)==json.dumps(b,sort_keys=True,allow_nan=False)


def check_flags(d, **expected):
    for k, v in expected.items():
        need(k in d and (d[k] is v if isinstance(v,bool) else d[k]==v), "Flag mismatch: "+k)


def unique_json(pairs):
    d={}
    for k,v in pairs:
        need(k not in d,"Duplicate JSON key: "+k)
        d[k]=v
    return d


def reject_constant(s):
    raise Rejected("Nonfinite JSON: "+s)


def parse(raw):
    return json.loads(raw,object_pairs_hook=unique_json,parse_constant=reject_constant)


def observe_ok(s, stale):
    for channel in ("camera","jpeg"):
        age=s[channel+"_age"]
        count=s[channel+"_count"]
        need(numeric(age) and (age>1 if stale else 0<=age<=1), "Invalid "+channel+" age")
        need(s[channel+"_status"] in (("stale","receiving") if stale else ("receiving",)),
             "Invalid "+channel+" status")
        need(type(count) is int and count>=0, "Invalid frame counter")
    need(numeric(s["uptime"]) and s["uptime"]>=0, "Invalid uptime")
    need(type(s["jpeg_errors"]) is int and s["jpeg_errors"]>=0, "Invalid JPEG error count")


def one(rows, name):
    matched=[r for r in rows if r["event"]==name]
    need(len(matched)==1,"Expected one "+name)
    return matched[0]


def check_service(d, enabled):
    need(d["operation"]==("resume_capture" if enabled else "pause_capture"),"Wrong operation")
    need(type(d["returncode"]) is int and d["returncode"]==0,"Service return code")
    need(d["service_response_observed"] is True,"Service evidence missing")
    message="Start Capturing" if enabled else "Stop Capturing"
    need(d["expected_message"]==message and message in d["output"],"Unexpected service response")
    need(type(d["reported_success_flag"]) is bool,"Unrecognized service success flag")
    need(numeric(d["duration_sec"]) and d["duration_sec"]>=0,"Invalid service time")


def validate(folder):
    """Cross-check three original Step 46 artifacts and retain their byte hashes."""
    folder=Path(folder).resolve()
    try:
        need(re.fullmatch(r"step46_trial_[0-9]{8}T[0-9]{6}Z_[0-9a-f]{8}",folder.name)
             is not None, "Not a Step 46 controlled trial folder")
        raw={}
        for name in FILES:
            p=folder/name
            limit=50_000_000 if name=="events.jsonl" else 4_000_000
            with p.open("rb") as f: raw[name]=f.read(limit+1)
            need(0<len(raw[name])<=limit,"Invalid evidence size: "+name)
        hashes={k:hashlib.sha256(v).hexdigest() for k,v in raw.items()}
        e=parse(raw[FILES[0]].decode("utf-8-sig"))
        s=parse(raw[FILES[1]].decode("utf-8-sig"))
        rows=[parse(line) for line in raw[FILES[2]].decode("utf-8-sig").splitlines()]
        need(rows and all(isinstance(r,dict) for r in rows),"Empty or invalid event log")
        times=[r["elapsed_sec"] for r in rows]
        need(all(numeric(t) and t>=0 for t in times) and times==sorted(times),"Invalid log time order")
        start=one(rows,"session_start")
        need(start is rows[0],"Session start not first")
        check_flags(start,mode="trial",operator_authorized=True,motion_commands=False,
                    stationary_localization_checks=False)
        for k,v in PINNED.items(): need(start[k]==v,"Unapproved provenance: "+k)
        registry=start["registry"]
        check_flags(registry,skill_id="REACQUIRE_CAMERA",skill_version="0.1.0",
                    execution_scope="operator_authorized_controlled_trial_only",
                    motion_allowed=False,autonomous_execution=False,
                    experience_requires_independent_detector_resolution=True)
        need(set(registry["required_active_rules"])==RULES,"Registry rules")
        check_flags(e,schema_version=1,record_type="verified_supervised_controlled_camera_recovery",
                    source_run=folder.name,operator_supervised=True,
                    eligible_for_autonomous_execution=False,online_learning_performed=False,
                    skill_id="REACQUIRE_CAMERA",skill_version="0.1.0")
        need(type(e["schema_version"]) is int and hex_id(e["experience_id"]),"Invalid experience identity")
        need(e["evidence_files"]==["events.jsonl","summary.json"],"Evidence filenames")
        check_flags(s,status="verified",coordinator_version="0.1.0",experience_eligible=True,
                    operator_supervised=True,controlled_camera_interruption=True,
                    motion_commands=False,autonomous_execution=False,operator_authorized=True,
                    stationary_localization_checks=False,fallback_attempted=False,pause_attempted=True,
                    skill_id="REACQUIRE_CAMERA",skill_version="0.1.0")
        for k, sk in (("selection","selection"),("skill_result","skill"),
                     ("detector_resolutions","detector_resolutions")):
            need(same(e[k],s[sk]),"Experience/summary mismatch: "+k)
        selection=e["selection"]
        ids=selection["event_ids"]
        session=selection["session_id"]
        need(hex_id(session) and set(ids)==RULES and all(hex_id(v) for v in ids.values())
             and len(set(ids.values()))==2,"Invalid session or event IDs")
        need(s["probe"]["status"]=="healthy" and s["probe"]["probe"]["verified"] is True,
             "Baseline probe unverified")
        observe_ok(s["probe"]["probe"]["last"],False)
        baseline=one(rows,"baseline_verified")
        observe_ok(baseline["observation"],False)
        pause=one(rows,"controlled_fault_request")
        paused=one(rows,"controlled_fault_response")
        chosen=one(rows,"skill_selected")
        check_service(s["pause_response"],False)
        need(all(same(paused[k],v) for k,v in s["pause_response"].items()),"Pause response mismatch")
        need(numeric(selection["selected_at_sec"]) and numeric(selection["fault_request_sec"]),"Invalid selection timing")
        need(pause["operation"]=="pause_capture" and pause["elapsed_sec"]==selection["fault_request_sec"]
             and all(same(chosen[k],v) for k,v in selection.items()) and chosen["skill_id"]==e["skill_id"],
             "Fault/selection mismatch")
        skill=e["skill_result"]
        check_flags(skill,status="verified",mode="recover",skill_id=e["skill_id"],skill_version=e["skill_version"],
                    operator_supervised=True,motion_commands=False,autonomous_selection=False,
                    precondition_verified=True,verification_passed=True,command_sent=True,fallback_attempted=False)
        for key,stale in (("precondition",True),("verification",False)):
            v=skill[key]
            need(v["verified"] is True and numeric(v["window_sec"]) and v["window_sec"]>=2,"Unverified "+key)
            observe_ok(v["last"],stale)
        pre=skill["precondition"]["last"]
        post=skill["verification"]["last"]
        need(post["uptime"]>pre["uptime"] and post["camera_count"]>=pre["camera_count"]+2
             and post["jpeg_count"]>=pre["jpeg_count"]+2 and post["jpeg_errors"]==pre["jpeg_errors"],
             "Camera/JPEG counters did not recover cleanly")
        check_service(skill["resume_response"],True)
        prec=one(rows,"precondition_verified")
        req=one(rows,"recovery_request")
        resp=one(rows,"recovery_response")
        ver=one(rows,"recovery_verified")
        resolved=one(rows,"independent_resolution_verified")
        need(same(prec["last"],pre) and same(ver["last"],post),"Skill trace mismatch")
        need(req["operation"]=="resume_capture" and all(same(resp[k],v) for k,v in skill["resume_response"].items()),
             "Recovery request/response mismatch")
        for key,row in (("precondition_verified_sec",prec),("resume_request_sec",req),
                        ("resume_response_sec",resp),("verified_sec",ver)):
            need(skill[key]==row["elapsed_sec"],"Skill time mismatch: "+key)
        need(baseline["elapsed_sec"]<=pause["elapsed_sec"]<=paused["elapsed_sec"]
             <=chosen["elapsed_sec"]<=prec["elapsed_sec"]<=req["elapsed_sec"]
             <=resp["elapsed_sec"]<=ver["elapsed_sec"]<=resolved["elapsed_sec"],
             "Event order mismatch")
        need(numeric(skill["verification_latency_sec"]) and
             abs(skill["verification_latency_sec"]-(ver["elapsed_sec"]-req["elapsed_sec"]))<0.00001,
             "Incorrect verification latency")
        need(len([r for r in rows if r["event"]=="jpeg_probe"])==2,"Expected baseline and recovery JPEG probes")
        for r in [r for r in rows if r["event"]=="jpeg_probe"]:
            need(r["verified"] is True and r["valid_jpeg"] is True and numeric(r["age_sec"])
                 and 0<=r["age_sec"]<=1 and type(r["sequence"]) is int and r["sequence"]>=0
                 and type(r["size_bytes"]) is int and r["size_bytes"]>=4,"Unverified JPEG response")
        jpegs=[r for r in rows if r["event"]=="jpeg_probe"]
        need(jpegs[0]["elapsed_sec"]<=baseline["elapsed_sec"] and
             resp["elapsed_sec"]<=jpegs[1]["elapsed_sec"]<=ver["elapsed_sec"] and
             jpegs[1]["sequence"]>jpegs[0]["sequence"],"JPEG order/sequence mismatch")
        need(not any("fallback" in r["event"] or r["event"] in
                     ("trial_not_verified","detector_fatal") for r in rows),"Failed or fallback trace")
        detector=s["detector_final"]
        need(detector["fatal"] is None and detector["errors"]==[] and
             detector["samples"]==detector["successful"] and numeric(detector["age"])
             and 0<=detector["age"]<=1,"Detector integrity failure")
        need(detector["report"]["session_id"]==session and detector["report"]["active_events"]==[],
             "Detector session changed or active events remain")
        observe_ok(detector["sample"],False)
        samples=[r for r in rows if r["event"]=="detector_sample"]
        need(len(samples)==detector["samples"] and len(samples)>0 and
             all(r["errors"]==[] and isinstance(r["observation"],dict) for r in samples),
             "Detector sample evidence mismatch")
        # Recheck logged temporal continuity, not only the final success flags.
        prev=None
        for row in samples:
            current=row["observation"]
            for ch in ("camera","jpeg"):
                need(current[ch+"_status"] in ("receiving","stale") and
                     numeric(current[ch+"_age"]) and current[ch+"_age"]>=0 and
                     type(current[ch+"_count"]) is int and current[ch+"_count"]>=0,
                     "Invalid detector channel sample")
            need(numeric(current["uptime"]) and current["uptime"]>=0 and
                 type(current["jpeg_errors"]) is int and current["jpeg_errors"]>=0,"Invalid detector sample counters")
            need(numeric(row["t"]) and row["t"]>=0, "Invalid detector sample time")
            if prev is not None:
                a=prev["observation"]
                need(0 < row["t"]-prev["t"] <= 3 and 0 < current["uptime"]-a["uptime"] <= 3
                     and all(current[k]>=a[k] for k in ("camera_count","jpeg_count","jpeg_errors")),
                     "Detector sample discontinuity")
            prev=row
        need(same(samples[-1]["observation"],detector["sample"]),"Final detector sample mismatch")
        transitions=[r["transition"] for r in rows if r["event"]=="detector_transition"]
        need(len(transitions)==4 and same(transitions,detector["events"]),"Unexpected detector event history")
        closes=[]
        for rule in sorted(RULES):
            related=[t for t in transitions if t["rule"]==rule]
            need(len(related)==2 and [x["phase"] for x in related]==["opened","resolved"],"Invalid lifecycle: "+rule)
            a,b=related
            need(all(t["event_id"]==ids[rule] and t["session_id"]==session and
                     t["mode"]=="live_observation" and t["automatic_recovery"] is False for t in related),
                 "Mismatched lifecycle identity")
            need(all(numeric(t["time_sec"]) for t in related) and
                 pause["elapsed_sec"]<=a["time_sec"]<=selection["selected_at_sec"]<=req["elapsed_sec"]
                 <=b["time_sec"]<=resolved["elapsed_sec"],"Lifecycle timing mismatch")
            need(numeric(a["evidence"]["age_sec"]) and a["evidence"]["age_sec"]>1 and
                 b["evidence"]["status"]=="receiving" and numeric(b["evidence"]["age_sec"]) and
                 0<=b["evidence"]["age_sec"]<=1,"Lifecycle observation mismatch")
            closes.append(b)
        need(same(closes,sorted(e["detector_resolutions"],key=lambda x:x["rule"])) and
             same(resolved["transitions"],e["detector_resolutions"]),"Resolution trace mismatch")
        return {"record":e,"hashes":hashes,"provenance":PINNED.copy(),
                "source_path":str(folder),"latency_sec":skill["verification_latency_sec"],
                "failure_signature":"F02:camera+F02:camera_jpeg"}
    except (KeyError,TypeError,IndexError,AttributeError,OSError,UnicodeError,ValueError,OverflowError) as exc:
        if isinstance(exc,Rejected): raise
        raise Rejected("Invalid evidence: "+str(exc)) from exc


DDL = """
CREATE TABLE IF NOT EXISTS experiences (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    experience_id TEXT NOT NULL UNIQUE,
    source_run TEXT NOT NULL UNIQUE,
    session_id TEXT NOT NULL UNIQUE,
    source_path TEXT NOT NULL,
    hashes_json TEXT NOT NULL,
    provenance_json TEXT NOT NULL,
    failure_signature TEXT NOT NULL,
    skill_id TEXT NOT NULL,
    skill_version TEXT NOT NULL,
    latency_sec REAL NOT NULL,
    ingested_utc TEXT NOT NULL,
    record_json TEXT
);
CREATE TABLE IF NOT EXISTS repository_meta (
    id INTEGER PRIMARY KEY CHECK(id=1), schema_version INTEGER NOT NULL, capacity INTEGER NOT NULL
);
"""


def j(x): return json.dumps(x,sort_keys=True,allow_nan=False,ensure_ascii=False)


class Repository:
    """Transactional active set (latest 100 ingested) and durable deduplication ledger."""
    def __init__(self,path=DEFAULT_DB):
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(self.path,timeout=10)
        self.db.row_factory=sqlite3.Row
        self.db.executescript(DDL)
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO repository_meta VALUES(1,1,?)",(CAPACITY,))
        meta=self.db.execute("SELECT schema_version,capacity FROM repository_meta WHERE id=1").fetchone()
        need(tuple(meta)==(1,CAPACITY),"Unsupported repository format/capacity")

    def close(self): self.db.close()

    def ingest(self,folder):
        v=validate(folder); e=v["record"]
        # Transaction serializes competing ingests, deduplication and bounded retention.
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            matches=self.db.execute("SELECT * FROM experiences WHERE experience_id=? OR source_run=? OR session_id=?",
                                    (e["experience_id"],e["source_run"],e["selection"]["session_id"])).fetchall()
            if matches:
                need(len(matches)==1 and matches[0]["experience_id"]==e["experience_id"] and
                     matches[0]["source_run"]==e["source_run"] and matches[0]["session_id"]==e["selection"]["session_id"]
                     and matches[0]["hashes_json"]==j(v["hashes"]),"Duplicate identity conflicts with saved evidence")
                return {"status":"already_present","experience_id":e["experience_id"],
                        "retained":matches[0]["record_json"] is not None}
            self.db.execute("""INSERT INTO experiences(experience_id,source_run,session_id,source_path,
                hashes_json,provenance_json,failure_signature,skill_id,skill_version,latency_sec,ingested_utc,record_json)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",(e["experience_id"],e["source_run"],e["selection"]["session_id"],
                v["source_path"],j(v["hashes"]),j(v["provenance"]),v["failure_signature"],e["skill_id"],
                e["skill_version"],v["latency_sec"],datetime.now(timezone.utc).isoformat(),j(e)))
            # Keep deduplication metadata and hashes, but evict the full active record.
            removed=self.db.execute("""UPDATE experiences SET record_json=NULL
                WHERE record_json IS NOT NULL AND seq NOT IN (
                SELECT seq FROM experiences WHERE record_json IS NOT NULL ORDER BY seq DESC LIMIT ?)""",(CAPACITY,)).rowcount
        return {"status":"accepted","experience_id":e["experience_id"],"retained":True,
                "evicted_active_records":removed,"verification_latency_sec":v["latency_sec"]}

    def stats(self):
        rows=self.db.execute("SELECT * FROM experiences ORDER BY seq").fetchall()
        live=[r for r in rows if r["record_json"] is not None]
        times=[r["latency_sec"] for r in live]
        return {"schema_version":1,"capacity":CAPACITY,"active_records":len(live),
                "historical_imports":len(rows),"evicted_records":len(rows)-len(live),
                "active_skill_counts":{k:sum(r["skill_id"]==k for r in live) for k in sorted({r["skill_id"] for r in live})},
                "mean_active_verification_latency_sec":statistics.mean(times) if times else None,
                "autonomous_execution":False,"online_model_updates":False,
                "records":[{"experience_id":r["experience_id"],"source_run":r["source_run"],
                            "skill_id":r["skill_id"],"verification_latency_sec":r["latency_sec"]}
                           for r in live]}

    def audit(self):
        problems=[]
        rows=self.db.execute("SELECT * FROM experiences ORDER BY seq").fetchall()
        live=[r for r in rows if r["record_json"] is not None]
        if len(live)>CAPACITY or [r["seq"] for r in live]!=[r["seq"] for r in rows[-CAPACITY:]]:
            problems.append("Active retention order/capacity mismatch")
        for r in rows:
            try:
                v=validate(r["source_path"]); e=v["record"]
                expected=(e["experience_id"],e["source_run"],e["selection"]["session_id"],j(v["hashes"]),
                          j(v["provenance"]),v["failure_signature"],e["skill_id"],e["skill_version"],v["latency_sec"])
                actual=tuple(r[k] for k in ("experience_id","source_run","session_id","hashes_json",
                            "provenance_json","failure_signature","skill_id","skill_version","latency_sec"))
                need(expected==actual,"Ledger differs from validated source")
                need(r["record_json"] is None or r["record_json"]==j(e),"Active record differs from evidence")
            except Rejected as exc:
                problems.append(r["experience_id"]+": "+str(exc))
        return {"verified":not problems,"historical_imports_audited":len(rows),
                "active_records":len(live),"errors":problems,
                "scope":"local consistency and byte integrity, not authenticated hardware provenance"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db",type=Path,default=DEFAULT_DB)
    sub=p.add_subparsers(dest="action",required=True)
    q=sub.add_parser("ingest"); q.add_argument("--run",type=Path,required=True)
    sub.add_parser("status"); sub.add_parser("audit")
    args=p.parse_args()
    repo=None
    try:
        repo=Repository(args.db)
        if args.action=="ingest": result=repo.ingest(args.run)
        elif args.action=="status": result=repo.stats()
        else: result=repo.audit()
        print(json.dumps(result,indent=2,allow_nan=False))
        return 0 if result.get("verified",True) else 1
    except (Rejected,sqlite3.Error,OSError) as exc:
        print(json.dumps({"status":"rejected","reason":str(exc)},indent=2),file=sys.stderr)
        return 1
    finally:
        if repo: repo.close()


if __name__=="__main__": raise SystemExit(main())
