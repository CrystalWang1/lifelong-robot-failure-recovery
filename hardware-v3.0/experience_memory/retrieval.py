"""Step 48: export and retrieve verified supervised camera memories.

A manifest is a portable, auditable snapshot of the active memory, not a
permission token. No executable instructions are read from experiences.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys

from experience_memory import repository as m

SCOPE="operator_authorized_controlled_trial_only"
SIGNATURE="F02:camera+F02:camera_jpeg"
SKILL="REACQUIRE_CAMERA"
VERSION="0.1.0"
MAX_BYTES=500_000
RUN_PATTERN=r"step46_trial_[0-9]{8}T[0-9]{6}Z_[0-9a-f]{8}"


def row_entry(row):
    return {"sequence":row["seq"],"experience_id":row["experience_id"],
            "source_run":row["source_run"],"source_session":row["session_id"],
            "evidence_hashes":json.loads(row["hashes_json"]),
            "provenance":json.loads(row["provenance_json"]),
            "failure_signature":row["failure_signature"],"rules":sorted(m.RULES),
            "skill_id":row["skill_id"],"skill_version":row["skill_version"],
            "prior_verification_latency_sec":row["latency_sec"]}


def export_manifest(db, output):
    """Audit and export the active set from a single SQLite read transaction."""
    db=Path(db).resolve()
    m.need(db.is_file(),"Existing Step 47 repository required")
    # No writes to the source repository; use the existing audit on a read-only connection.
    repo=m.Repository.__new__(m.Repository)
    repo.path=db
    repo.db=sqlite3.connect(db.as_uri()+"?mode=ro",uri=True,timeout=10)
    repo.db.row_factory=sqlite3.Row
    try:
        repo.db.execute("BEGIN")
        meta=repo.db.execute("SELECT schema_version,capacity FROM repository_meta WHERE id=1").fetchone()
        m.need(meta is not None and tuple(meta)==(1,m.CAPACITY),"Unsupported repository")
        audit=repo.audit()
        m.need(audit["verified"],"Repository audit failed: "+str(audit["errors"]))
        rows=repo.db.execute("SELECT * FROM experiences WHERE record_json IS NOT NULL ORDER BY seq").fetchall()
        m.need(0<len(rows)<=m.CAPACITY,"No active verified memories to export")
        manifest={"schema_version":1,"kind":"step48_active_memory_snapshot",
                  "exported_utc":datetime.now(timezone.utc).isoformat(),
                  "capacity":m.CAPACITY,"scope":SCOPE,"autonomous_execution":False,
                  "online_model_updates":False,"audit":audit,"entries":[row_entry(r) for r in rows]}
        output=Path(output)
        m.need(output.resolve()!=db,"Output must not overwrite the repository")
        output.parent.mkdir(parents=True,exist_ok=True)
        raw=(json.dumps(manifest,indent=2,allow_nan=False)+"\n").encode("utf-8")
        m.need(len(raw)<=MAX_BYTES,"Manifest too large")
        # New export only; avoids accidental overwrite of archived evidence.
        with output.open("xb") as f:f.write(raw)
        return {"status":"exported","active_records":len(rows),"manifest_sha256":hashlib.sha256(raw).hexdigest(),
                "file":str(output.resolve()),"experience_ids":[r["experience_id"] for r in rows]}
    finally:
        repo.close()


def read_manifest(path, evidence_root):
    """Check all entries against the original local Step 46 archives and their hashes."""
    try:
        with Path(path).open("rb") as f: raw=f.read(MAX_BYTES+1)
        m.need(0<len(raw)<=MAX_BYTES,"Invalid manifest size")
        bundle=m.parse(raw.decode("utf-8-sig"))
        m.check_flags(bundle,schema_version=1,kind="step48_active_memory_snapshot",
                      capacity=m.CAPACITY,scope=SCOPE,autonomous_execution=False,online_model_updates=False)
        m.need(type(bundle["schema_version"]) is int,"Invalid manifest schema")
        m.need(bundle["audit"]["verified"] is True and bundle["audit"]["errors"]==[],"Export audit failed")
        entries=bundle["entries"]
        m.need(isinstance(entries,list) and 0<len(entries)<=m.CAPACITY
               and bundle["audit"]["active_records"]==len(entries),"Invalid active memory count")
        seq=[]; identities=[]; sources=[]; sessions=[]; event_ids=set()
        evidence_root=Path(evidence_root).resolve()
        for entry in entries:
            m.need(type(entry["sequence"]) is int and entry["sequence"]>0,"Invalid sequence")
            m.need(m.hex_id(entry["experience_id"]) and m.hex_id(entry["source_session"]),"Invalid identity")
            m.need(isinstance(entry["source_run"],str) and re.fullmatch(RUN_PATTERN,entry["source_run"]) is not None,
                   "Invalid evidence directory")
            m.check_flags(entry,failure_signature=SIGNATURE,skill_id=SKILL,skill_version=VERSION,
                          rules=sorted(m.RULES))
            v=m.validate(evidence_root/entry["source_run"])
            e=v["record"]
            m.need(entry["experience_id"]==e["experience_id"] and entry["source_session"]==e["selection"]["session_id"]
                   and m.same(entry["evidence_hashes"],v["hashes"]) and m.same(entry["provenance"],v["provenance"])
                   and m.same(entry["prior_verification_latency_sec"],v["latency_sec"]),
                   "Manifest differs from local evidence")
            ids=set(e["selection"]["event_ids"].values())
            m.need(not ids&event_ids,"Duplicate historical detector event identity")
            event_ids.update(ids)
            seq.append(entry["sequence"]); identities.append(entry["experience_id"])
            sources.append(entry["source_run"]); sessions.append(entry["source_session"])
        m.need(seq==sorted(seq) and len(set(seq))==len(entries) and
               all(len(set(x))==len(entries) for x in (identities,sources,sessions)),"Duplicate or unsorted memory entries")
        return {"sha256":hashlib.sha256(raw).hexdigest(),"entries":entries,
                "source_event_ids":event_ids}
    except (KeyError,IndexError,TypeError,ValueError,OSError,UnicodeError) as exc:
        if isinstance(exc,m.Rejected): raise
        raise m.Rejected("Invalid manifest: "+str(exc)) from exc


def retrieve(memory, selection, provenance):
    """Exact fault signature and version match; newest retained admission first."""
    m.need(isinstance(selection,dict) and m.hex_id(selection.get("session_id")),"Invalid live detector session")
    ids=selection.get("event_ids")
    m.need(isinstance(ids,dict) and all(m.hex_id(v) for v in ids.values())
           and len(set(ids.values()))==len(ids),"Invalid live event identities")
    if set(ids)!=m.RULES:
        return None
    if not m.same(provenance,m.PINNED):
        return None
    if set(ids.values())&memory["source_event_ids"]:
        return None
    if any(e["source_session"]==selection["session_id"] for e in memory["entries"]):
        return None
    eligible=[e for e in memory["entries"] if e["rules"]==sorted(ids)
              and e["failure_signature"]==SIGNATURE and e["skill_id"]==SKILL and e["skill_version"]==VERSION
              and m.same(e["provenance"],provenance)]
    if not eligible:
        return None
    e=max(eligible,key=lambda x:x["sequence"])
    return {"experience_id":e["experience_id"],"source_run":e["source_run"],
            "source_session":e["source_session"],"skill_id":e["skill_id"],"skill_version":e["skill_version"],
            "prior_verification_latency_sec":e["prior_verification_latency_sec"],
            "matched_rules":sorted(ids),"match_type":"exact_fault_signature_and_pinned_provenance",
            "eligible_candidate_count":len(eligible),"ranking":"latest_active_admission",
            "live_session":selection["session_id"],"live_event_ids":ids.copy(),
            "manifest_sha256":memory["sha256"],"autonomous_execution":False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    e=sub.add_parser("export"); e.add_argument("--db",type=Path,default=m.DEFAULT_DB)
    e.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    try:
        print(json.dumps(export_manifest(a.db,a.output),indent=2,allow_nan=False))
        return 0
    except (m.Rejected,OSError,sqlite3.Error) as exc:
        print(json.dumps({"status":"rejected","reason":str(exc)}),file=sys.stderr)
        return 1


if __name__=="__main__": raise SystemExit(main())
