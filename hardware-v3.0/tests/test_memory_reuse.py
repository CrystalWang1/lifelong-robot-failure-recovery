import copy
import json
from pathlib import Path
import tempfile
import unittest

from experience_memory import repository as m
from experience_memory import retrieval as r
from recovery import memory_reuse_trial as trial
from recovery import hardware_coordinator as h
from recovery import camera_recovery as camera
from detection.failure_detector import FailureDetector
from test_experience_repository import fixture
from test_hardware_coordinator import Clock, Log, IO, FakeObserver, fake_skill, CFG
from test_failure_detector import frame

LIVE_SESSION="a"*32
LIVE_IDS={name:f"{100+i:032x}" for i,name in enumerate(sorted(m.RULES))}


def live_selection():
    return {"session_id":LIVE_SESSION,"event_ids":dict(LIVE_IDS),"fault_request_sec":10.,"selected_at_sec":12.}


class LiveObserver(FakeObserver):
    def snapshot(self):
        s=super().snapshot()
        s["report"]["session_id"]=LIVE_SESSION
        for e in s["report"]["active_events"]:
            e["event_id"]=LIVE_IDS[e["rule"]]
        for e in s["events"]:
            e["event_id"]=LIVE_IDS[e["rule"]]; e["session_id"]=LIVE_SESSION
        return s


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.run=fixture(self.root)
        self.db=self.root/"memory.sqlite3"
        self.repo=m.Repository(self.db)
        self.repo.ingest(self.run)
        self.manifest=self.root/"manifest.json"
        self.export=r.export_manifest(self.db,self.manifest)
        self.memory=r.read_manifest(self.manifest,self.root)

    def tearDown(self):
        self.repo.close()
        self.tmp.cleanup()

    def modify(self,fn):
        d=json.loads(self.manifest.read_text())
        fn(d)
        self.manifest.write_text(json.dumps(d))

    def test_export_read_only(self):
        self.assertEqual(self.export["active_records"],1)
        self.assertEqual(self.memory["sha256"],self.export["manifest_sha256"])
        self.assertEqual(self.repo.stats()["active_records"],1)

    def test_export_empty(self):
        db=self.root/"empty.sqlite3"; repo=m.Repository(db); repo.close()
        with self.assertRaises(m.Rejected):r.export_manifest(db,self.root/"empty.json")

    def test_export_bad_audit(self):
        p=self.run/"events.jsonl"; p.write_text(p.read_text()+"\n")
        with self.assertRaises(m.Rejected):r.export_manifest(self.db,self.root/"bad.json")

    def test_original_bytes_required_on_robot(self):
        p=self.run/"events.jsonl"; p.write_text(p.read_text()+"\n")
        with self.assertRaises(m.Rejected):r.read_manifest(self.manifest,self.root)

    def test_reject_injected_skill(self):
        self.modify(lambda d:d["entries"][0].update(skill_id="OTHER"))
        with self.assertRaises(m.Rejected):r.read_manifest(self.manifest,self.root)

    def test_reject_autonomous_claim(self):
        self.modify(lambda d:d.update(autonomous_execution=True))
        with self.assertRaises(m.Rejected):r.read_manifest(self.manifest,self.root)

    def test_reject_traversal(self):
        self.modify(lambda d:d["entries"][0].update(source_run="../outside"))
        with self.assertRaises(m.Rejected):r.read_manifest(self.manifest,self.root)

    def test_exact_match(self):
        hit=r.retrieve(self.memory,live_selection(),m.PINNED)
        self.assertEqual(hit["experience_id"],self.memory["entries"][0]["experience_id"])
        self.assertEqual(hit["live_event_ids"],LIVE_IDS)

    def test_unsupported_fault(self):
        x=live_selection();x["event_ids"].pop("F02:camera")
        self.assertIsNone(r.retrieve(self.memory,x,m.PINNED))

    def test_wrong_provenance(self):
        self.assertIsNone(r.retrieve(self.memory,live_selection(),{}))

    def test_reject_same_session_and_event(self):
        s=live_selection();s["session_id"]=self.memory["entries"][0]["source_session"]
        self.assertIsNone(r.retrieve(self.memory,s,m.PINNED))
        s=live_selection();s["event_ids"]["F02:camera"]=next(iter(self.memory["source_event_ids"]))
        self.assertIsNone(r.retrieve(self.memory,s,m.PINNED))

    def test_latest_active_candidate(self):
        other=fixture(self.root,2); self.repo.ingest(other)
        p=self.root/"another.json";r.export_manifest(self.db,p)
        mem=r.read_manifest(p,self.root)
        hit=r.retrieve(mem,live_selection(),m.PINNED)
        self.assertEqual(hit["eligible_candidate_count"],2)
        self.assertEqual(hit["experience_id"],mem["entries"][-1]["experience_id"])

    def test_local_pins(self):
        self.assertEqual(trial.local_provenance(),m.PINNED)

    def execute(self,memory=None,authorized=True,provenance=None,skill=fake_skill):
        c=Clock();obs=LiveObserver(c);io=IO(obs);log=Log(c)
        result=trial.execute(obs,io,log,CFG,self.memory if memory is None else memory,
                             m.PINNED if provenance is None else provenance,
                             authorized=authorized,skill=skill,clock=c.now,sleep=c.sleep)
        return result,io,log

    def test_successful_dispatch(self):
        result,io,log=self.execute()
        self.assertTrue(result["memory_reuse_verified"],result)
        self.assertFalse(result["experience_eligible"])
        self.assertFalse(result["admitted_to_memory"])
        self.assertEqual(io.calls,[False,True])
        self.assertEqual([n for n,_ in log.events].count("memory_dispatch"),1)

    def test_empty_memory_blocks_before_pause(self):
        with self.assertRaises(m.Rejected): self.execute(memory={"entries":[]})

    def test_unauthorized(self):
        with self.assertRaises(m.Rejected):self.execute(authorized=False)

    def test_miss_fallback_is_not_reuse(self):
        mem=copy.deepcopy(self.memory);mem["source_event_ids"].update(LIVE_IDS.values())
        result,io,log=self.execute(memory=mem)
        self.assertFalse(result["memory_reuse_verified"])
        self.assertTrue(result["fallback_attempted"])
        self.assertEqual(io.calls,[False,True])
        self.assertFalse(any(n=="memory_dispatch" for n,_ in log.events))

    def test_real_detector_and_skill_and_memory(self):
        # Virtual time and simulated camera transport; all decision logic is real.
        class Rig:
            def __init__(self):
                self.t=0.; self.d=FailureDetector(CFG,stationary=False)
                self.paused_at=None;self.counter=100;self.events=[];self.calls=[]
                self.tick()
            def now(self):return self.t
            def raw(self):
                d=frame(self.t+100.)
                age=.01 if self.paused_at is None else self.t-self.paused_at
                status="stale" if age>1 else "receiving"
                d["sensors"]["camera"].update(status=status,age_sec=age,message_count=self.counter)
                d["camera_jpeg"].update(status=status,age_sec=age,encoded_count=self.counter)
                return d
            def tick(self):self.events.extend(self.d.step(self.t,self.raw()))
            def sleep(self,dt):
                self.t+=dt
                if self.paused_at is None:self.counter+=3
                self.tick()
            def telemetry(self):return camera.parse(self.raw())
            def jpeg(self):
                return {"valid_jpeg":self.paused_at is None,"sequence":self.counter,"age_sec":.01,"size_bytes":20000}
            def capture(self,enabled):
                self.calls.append(enabled)
                self.paused_at=None if enabled else self.t
                self.sleep(.5)
                return {"service_response_observed":True,"reported_success_flag":False}
            def snapshot(self):
                return {"report":copy.deepcopy(self.d.report()),"events":copy.deepcopy(self.events),
                        "errors":[],"fatal":None,"sample":self.telemetry(),"age":0.,"elapsed":self.t}
        rig=Rig();log=Log(rig)
        result=trial.execute(rig,rig,log,CFG,self.memory,m.PINNED,authorized=True,clock=rig.now,sleep=rig.sleep)
        self.assertTrue(result["memory_reuse_verified"],result)
        self.assertEqual(rig.calls,[False,True])
        self.assertEqual(len(result["detector_resolutions"]),2)


if __name__=="__main__":unittest.main()
