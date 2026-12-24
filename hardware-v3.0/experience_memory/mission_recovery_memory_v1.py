"""Separate synthetic-only mission memory. Reuse is advisory, never authority.

The existing verified camera repository is untouched. Each retained synthetic
trace is replayed before admission and before retrieval. No hardware evidence
may be admitted through this experimental API.
"""
import hashlib
import json
from pathlib import Path
import re

from experience_memory.repository import parse
from recovery.mission_recovery_v1 import MissionRecovery, Waypoint, require, SKILL, VERSION, SIGNATURE

METHODS = {"begin", "feedback", "native_result", "observe_route", "tick",
           "simulated_resume", "simulated_result"}
MAX_BYTES = 1_000_000
MAX_RECORDS = 100


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def replay(trace):
    require(isinstance(trace,dict) and set(trace)=={"kind","run_id","context","waypoints","events"},
            "invalid trace fields")
    require(trace["kind"]=="synthetic_mission_trace_v1", "synthetic traces only")
    key=trace["run_id"]
    require(isinstance(key,str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,64}",key) is not None, "invalid run identity")
    context=trace["context"]
    require(isinstance(context,dict) and set(context)=={"platform","map","policy","source"}
            and context["source"]=="synthetic" and context["policy"]=="mission_recovery_v1"
            and all(isinstance(v,str) and v.strip() for v in context.values()),"invalid synthetic provenance")
    require(isinstance(trace["waypoints"],list) and 2<=len(trace["waypoints"])<=100, "invalid waypoints")
    machine=MissionRecovery(key,[Waypoint(**w) for w in trace["waypoints"]],source="synthetic")
    events=trace["events"]
    require(isinstance(events,list) and 1<=len(events)<=2000, "invalid event sequence")
    views=[]
    for row in events:
        require(isinstance(row,dict) and set(row)=={"method","args"} and row["method"] in METHODS
                and isinstance(row["args"],dict), "unknown event")
        require(machine.state not in ("SIMULATED_MISSION_COMPLETE","NATIVE_SUCCEEDED","HOLD_UNVERIFIED"),
                "event after terminal decision")
        views.append(getattr(machine,row["method"])(**row["args"]))
    return {"final":machine.view(),"trace_sha256":hashlib.sha256(canonical(trace)).hexdigest(),"decisions":views}


def _record(trace):
    verified=replay(trace)
    require(verified["final"]["state"]=="SIMULATED_MISSION_COMPLETE"
            and verified["final"]["synthetic_verified"] is True, "synthetic recovery not verified")
    return {"kind":"synthetic_mission_memory_v1", "skill":SKILL, "skill_version":VERSION,
            "failure_signature":SIGNATURE,"trace_sha256":verified["trace_sha256"],
            "trace":trace,"physical_memory_eligible":False,"intervention_authorized":False}


def _read(path):
    with path.open("rb") as f:
        raw=f.read(MAX_BYTES+1)
    require(0<len(raw)<=MAX_BYTES, "invalid synthetic record size")
    record=parse(raw.decode("utf-8"))
    require(canonical(record)==canonical(_record(record["trace"])), "memory replay or hash mismatch")
    require(path.stem==record["trace"]["run_id"],"memory filename mismatch")
    return record


def _records(root):
    paths=sorted(Path(root).glob("*.json"))
    require(len(paths)<=MAX_RECORDS,"synthetic memory capacity exceeded")
    return [_read(path) for path in paths]


def admit(root, trace):
    record=_record(trace)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    records=_records(root)
    require(len(records)<MAX_RECORDS,"synthetic memory full; archive manually")
    require(not any(r["trace"]["run_id"]==trace["run_id"] for r in records),"duplicate run")
    # Exclusive create, never overwrite evidence. Single-process trial use only.
    path=root/(trace["run_id"]+".json")
    raw=canonical(record)
    require(len(raw)<=MAX_BYTES,"synthetic record too large")
    with path.open("xb") as f:
        f.write(raw)
    return {"run_id":trace["run_id"],"trace_sha256":record["trace_sha256"],"synthetic_only":True}


def retrieve(root, current_prefix):
    """Match only evidence available before recovery. Future result is forbidden."""
    live=replay(current_prefix)["final"]
    # A recommendation only after the live synthetic prefix has identified a
    # blocked destination; no result from the future can be used for matching.
    if live["state"]!="WAITING_FOR_CLEARANCE" or live["skill"]!=SKILL:
        return None
    require(not any(row["method"] in ("simulated_resume","simulated_result") for row in current_prefix["events"]),
            "retrieval must precede resume")
    matches=[]
    for record in _records(root):
        past=record["trace"]
        if past["run_id"]==current_prefix["run_id"]:
            continue
        if past["context"]!=current_prefix["context"]:
            continue
        # Exact fault and skill version; no saved coordinate transfer.
        if record["failure_signature"]!=SIGNATURE or record["skill_version"]!=VERSION:
            continue
        matches.append(record)
    if not matches:
        return None
    chosen=sorted(matches,key=lambda r:r["trace"]["run_id"])[0]
    return {"source_run":chosen["trace"]["run_id"],"trace_sha256":chosen["trace_sha256"],
            "recommended_skill":SKILL,"skill_version":VERSION,"match_count":len(matches),
            "match_type":"exact_synthetic_context_and_fault_signature",
            "requires_fresh_verification":True,"intervention_authorized":False,"synthetic_only":True}
