"""One operator-authorized, camera-only memory reuse trial on MentorPi.

Step 46 detector, guarded camera service and verification are unchanged.
The wrapper makes an audited historical match mandatory at skill dispatch.
A safe restoration fallback is not counted as a successful reuse.
"""
import argparse
import json
from pathlib import Path
import sys
import time

from detection.failure_detector import load_config, DEFAULT_CONFIG
from experience_memory import repository as m
from experience_memory import retrieval as r
from recovery import hardware_coordinator as h
from recovery import camera_recovery as camera

ROOT=Path(__file__).resolve().parents[1]
COORDINATOR_SHA256="081c6d01b0cc11d833953d04799312e322135e4d1d718276d586cc701cc90217"


def local_provenance():
    hashes={"detector_sha256":h.fingerprint(ROOT/"detection"/"failure_detector.py"),
            "thresholds_sha256":h.fingerprint(DEFAULT_CONFIG),
            "skill_sha256":h.fingerprint(camera.__file__),
            "registry_sha256":h.fingerprint(h.REGISTRY)}
    m.need(hashes==m.PINNED,"Live code/configuration does not match admitted memory")
    m.need(h.fingerprint(h.__file__)==COORDINATOR_SHA256,"Unexpected Step 46 coordinator")
    h.validate_registry()
    return hashes


class MemoryDispatch:
    """The existing coordinator proposes an allowlisted skill; memory gates actual dispatch."""
    def __init__(self,memory,provenance,observer,skill=camera.run):
        self.memory=memory; self.provenance=provenance; self.observer=observer
        self.skill=skill; self.match=None

    def __call__(self,mode,io,log,clock,sleep):
        if mode=="probe":
            return self.skill(mode,io,log,clock,sleep)
        m.need(mode=="recover" and isinstance(io,h.GuardedIO),"Unsupported invocation")
        m.need(self.match is None,"Repeated memory dispatch refused")
        selected=io.selected
        current=h.select(self.observer.snapshot(),selected["fault_request_sec"])
        m.need(current is not None and current["session_id"]==selected["session_id"]
               and current["event_ids"]==selected["event_ids"],"Live detector selection changed")
        match=r.retrieve(self.memory,current,self.provenance)
        m.need(match is not None,"No compatible historical memory; recovery dispatch refused")
        # Never load code, commands, shell arguments, or authorization from a memory.
        m.need(match["skill_id"]==camera.SKILL_ID and match["skill_version"]==camera.VERSION,
               "Selected skill not allowlisted")
        match["retrieved_at_sec"]=log.emit("memory_match_retrieved",**match)
        self.match=match
        log.emit("memory_dispatch",experience_id=match["experience_id"],
                 skill_id=camera.SKILL_ID,live_event_ids=current["event_ids"])
        return self.skill("recover",io,log,clock,sleep)


def execute(observer,io,log,config,memory,provenance,*,authorized=False,
            skill=camera.run,clock=time.monotonic,sleep=time.sleep):
    m.need(authorized,"Operator authorization required")
    m.need(memory["entries"],"No memory; refusing controlled interruption")
    dispatch=MemoryDispatch(memory,provenance,observer,skill)
    result=h.run_trial(observer,io,log,config,authorized=authorized,
                       skill_run=dispatch,clock=clock,sleep=sleep)
    result["memory_match"]=dispatch.match
    result["memory_reuse_verified"]=bool(result.get("status")=="verified" and
         result.get("experience_eligible") is True and dispatch.match is not None and
         result.get("fallback_attempted") is False)
    # A Step 48 result is not a Step 46 admission. Do not write verified_experience.json.
    result["experience_eligible"]=False
    result["admitted_to_memory"]=False
    result["experiment"]="step48_supervised_controlled_memory_reuse"
    result["online_model_updates"]=False
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("probe","trial"),default="probe")
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--evidence-root",type=Path,default=ROOT/"coordinator_evidence")
    p.add_argument("--confirm-stationary",action="store_true")
    p.add_argument("--authorize-camera-recovery",action="store_true")
    args=p.parse_args()
    authorized=args.confirm_stationary and args.authorize_camera_recovery
    if args.mode=="trial" and not authorized:
        p.error("Trial requires both operator authorization flags")
    try:
        provenance=local_provenance()
        memory=r.read_manifest(args.manifest,args.evidence_root)
        print(json.dumps({"status":"memory_preflight_verified","active_records":len(memory["entries"]),
              "manifest_sha256":memory["sha256"],"experience_ids":[e["experience_id"] for e in memory["entries"]],
              "motion_commands":False,"autonomous_execution":False}),flush=True)
        if args.mode=="probe":
            return 0
        config=load_config()
        log=h.Evidence(ROOT/"memory_reuse_evidence","reuse")
        log.emit("memory_reuse_session_start",operator_authorized=authorized,
                 manifest_sha256=memory["sha256"],active_records=len(memory["entries"]),
                 motion_commands=False,autonomous_execution=False,**provenance,
                 coordinator_sha256=COORDINATOR_SHA256,retrieval_sha256=h.fingerprint(r.__file__),
                 wrapper_sha256=h.fingerprint(__file__),repository_sha256=h.fingerprint(m.__file__))
        io=camera.RobotIO("127.0.0.1")
        observer=h.Observer(io.base,log,config)
        observer.start()
        result={"status":"blocked","memory_reuse_verified":False,"admitted_to_memory":False}
        try:
            result=execute(observer,io,log,config,memory,provenance,authorized=authorized)
        except KeyboardInterrupt:
            result["status"]="aborted_by_operator"
        except Exception as exc:
            result["reason"]=str(exc)
        finally:
            observer.close()
        final=observer.snapshot()
        result["detector_final"]=final
        if result["memory_reuse_verified"]:
            try:
                m.need(bool(h.verify_resolution(final,result["selection"])),"Final detector proof failed")
                m.need(result["memory_match"]["live_event_ids"]==result["selection"]["event_ids"],
                       "Live event IDs changed after retrieval")
            except Exception as exc:
                result.update(status="blocked",memory_reuse_verified=False,reason=str(exc))
        result["manifest_sha256"]=memory["sha256"]
        path=log.save("summary.json",result)
        if result["memory_reuse_verified"]:
            log.save("verified_reuse.json",{"record_type":"verified_supervised_memory_reuse",
                  "source_run":log.folder.name,"memory_match":result["memory_match"],
                  "selection":result["selection"],"skill_result":result["skill"],
                  "detector_resolutions":result["detector_resolutions"],
                  "eligible_for_autonomous_execution":False,"admitted_to_memory":False,
                  "online_learning_performed":False,"operator_supervised":True})
        print("RESULT:",result["status"],"| memory reuse verified:",result["memory_reuse_verified"],flush=True)
        if result.get("manual_restoration_required"):
            print("MANUAL CHECK REQUIRED: camera restoration could not be confirmed.",flush=True)
        print("Saved:",path,flush=True)
        return 0 if result["memory_reuse_verified"] else 1
    except (m.Rejected,h.Blocked,OSError,ValueError) as exc:
        print(json.dumps({"status":"blocked","reason":str(exc)}),file=sys.stderr)
        return 1


if __name__=="__main__": raise SystemExit(main())
