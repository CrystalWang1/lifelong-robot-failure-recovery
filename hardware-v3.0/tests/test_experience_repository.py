import copy
import json
from pathlib import Path
import tempfile
import unittest
from experience_memory import repository as m


def dump(p,x):
    p.write_text(json.dumps(x),encoding="utf-8")


def fixture(root,n=1):
    """Synthetic schema-faithful Step 46 evidence, not robot data."""
    run=Path(root)/("step46_trial_20261222T210000Z_"+f"{n:08x}")
    run.mkdir()
    session=f"{n+10000:032x}"
    ids={r:f"{n*10+i+20000:032x}" for i,r in enumerate(sorted(m.RULES))}
    selection={"session_id":session,"event_ids":ids,"selected_at_sec":12.1,"fault_request_sec":7.}
    def obs(stale=False,count=100,uptime=100):
        return {"uptime":uptime,"camera_status":"stale" if stale else "receiving",
                "camera_age":3.1 if stale else .02,"camera_count":count,"camera_rate":0 if stale else 15,
                "jpeg_status":"stale" if stale else "receiving","jpeg_age":3.1 if stale else .02,
                "jpeg_count":count,"jpeg_rate":0 if stale else 8,"jpeg_errors":0}
    baseline=obs(False,100,100)
    pre=obs(True,110,106)
    post=obs(False,130,110)
    def service(enabled):
        name="Start Capturing" if enabled else "Stop Capturing"
        return {"operation":"resume_capture" if enabled else "pause_capture","returncode":0,
                "service_response_observed":True,"reported_success_flag":False,
                "expected_message":name,"output":name,"duration_sec":.9}
    def trans(rule,phase):
        opening=phase=="opened"
        return {"session_id":session,"event_id":ids[rule],"code":"F02","rule":rule,"phase":phase,
                "time_sec":12. if opening else 17.,"opened_sec":12.,
                "duration_sec":0 if opening else 5.,"severity":"warning",
                "evidence":{"age_sec":3.1 if opening else .02,"max_age_sec":1,
                            "status":"stale" if opening else "receiving"},
                "mode":"live_observation","automatic_recovery":False}
    opens=[trans(r,"opened") for r in sorted(m.RULES)]
    closes=[trans(r,"resolved") for r in sorted(m.RULES)]
    transitions=opens+closes
    skill={"skill_id":"REACQUIRE_CAMERA","skill_version":"0.1.0","mode":"recover",
           "operator_supervised":True,"motion_commands":False,"autonomous_selection":False,
           "status":"verified","precondition_verified":True,"verification_passed":True,"command_sent":True,
           "fallback_attempted":False,"precondition":{"verified":True,"window_sec":2.05,"last":pre},
           "verification":{"verified":True,"window_sec":2.03,"last":post},
           "precondition_verified_sec":13.9,"resume_request_sec":14.,"resume_response_sec":15.,
           "resume_response":service(True),"verified_sec":17.3,"verification_latency_sec":3.3}
    experience={"experience_id":f"{n:032x}","schema_version":1,
        "record_type":"verified_supervised_controlled_camera_recovery","eligible_for_autonomous_execution":False,
        "online_learning_performed":False,"operator_supervised":True,"source_run":run.name,
        "skill_id":"REACQUIRE_CAMERA","skill_version":"0.1.0","selection":selection,
        "skill_result":skill,"detector_resolutions":closes,"evidence_files":["events.jsonl","summary.json"]}
    summary={"status":"verified","coordinator_version":"0.1.0","experience_eligible":True,"skill_id":"REACQUIRE_CAMERA",
             "skill_version":"0.1.0","operator_supervised":True,"controlled_camera_interruption":True,"motion_commands":False,
             "autonomous_execution":False,"stationary_localization_checks":False,"operator_authorized":True,
             "fallback_attempted":False,"pause_attempted":True,"probe":{"status":"healthy","probe":{"verified":True,"last":baseline}},
             "pause_response":service(False),"selection":selection,"skill":skill,"detector_resolutions":closes,
             "detector_final":{"report":{"session_id":session,"active_events":[]},"events":transitions,"errors":[],
                               "fatal":None,"sample":post,"samples":3,"successful":3,"age":.03}}
    rows=[]
    def add(elapsed,event,**data):
        rows.append({"event":event,"utc":"2026-12-22T21:00:00Z","elapsed_sec":elapsed,**data})
    add(0,"session_start",mode="trial",operator_authorized=True,stationary_localization_checks=False,
        motion_commands=False,registry={"skill_id":"REACQUIRE_CAMERA","skill_version":"0.1.0",
          "required_active_rules":sorted(m.RULES),"execution_scope":"operator_authorized_controlled_trial_only",
          "motion_allowed":False,"autonomous_execution":False,"experience_requires_independent_detector_resolution":True},**m.PINNED)
    add(2,"jpeg_probe",verified=True,valid_jpeg=True,sequence=100,age_sec=.02,size_bytes=20000)
    add(6.9,"baseline_verified",observation=baseline)
    add(7,"controlled_fault_request",operation="pause_capture")
    add(8,"controlled_fault_response",**service(False))
    for t in opens: add(12,"detector_transition",transition=t)
    add(12.2,"skill_selected",skill_id="REACQUIRE_CAMERA",**selection)
    add(13.9,"precondition_verified",last=pre)
    add(14,"recovery_request",operation="resume_capture")
    add(15,"recovery_response",**service(True))
    for t in closes: add(17,"detector_transition",transition=t)
    add(17.2,"jpeg_probe",verified=True,valid_jpeg=True,sequence=130,age_sec=.02,size_bytes=20000)
    add(17.3,"recovery_verified",last=post)
    add(17.4,"independent_resolution_verified",transitions=closes)
    for i in range(88):
        t=i*.2
        o=obs(False,100+min(10,i//3),100+t) if t<7 else obs(True,110,100+t) if t<14 else obs(False,110+min(20,(i-70)*2),100+t)
        if i==87: o=post
        # Final synthetic post uptime must track the sample timestamps.
        o=copy.deepcopy(o); o["uptime"]=100+t
        add(t+.001,"detector_sample",t=t,observation=o,errors=[])
    rows.sort(key=lambda r:r["elapsed_sec"])
    final_sample=[r["observation"] for r in rows if r["event"]=="detector_sample"][-1]
    summary["detector_final"].update(samples=88,successful=88,sample=final_sample)
    dump(run/"verified_experience.json",experience); dump(run/"summary.json",summary)
    (run/"events.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf-8")
    return run


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.run=fixture(self.root)
        self.repo=m.Repository(self.root/"memory.sqlite3")

    def tearDown(self):
        self.repo.close()
        self.tmp.cleanup()

    def change(self,name,fn):
        p=self.run/name
        x=json.loads(p.read_text())
        fn(x)
        dump(p,x)

    def log_change(self,fn):
        p=self.run/"events.jsonl"
        x=[json.loads(l) for l in p.read_text().splitlines()]
        fn(x)
        p.write_text("".join(json.dumps(r)+"\n" for r in x))

    def rejected(self):
        with self.assertRaises(m.Rejected): self.repo.ingest(self.run)
        self.assertEqual(self.repo.stats()["active_records"],0)

    def test_admit_and_audit(self):
        self.assertEqual(self.repo.ingest(self.run)["status"],"accepted")
        self.assertEqual(self.repo.stats()["active_records"],1)
        self.assertTrue(self.repo.audit()["verified"])

    def test_duplicate_and_restart(self):
        self.repo.ingest(self.run)
        self.repo.close()
        self.repo=m.Repository(self.root/"memory.sqlite3")
        self.assertEqual(self.repo.ingest(self.run)["status"],"already_present")
        self.assertEqual(self.repo.stats()["active_records"],1)

    def test_conflicting_identity(self):
        self.repo.ingest(self.run)
        self.change("verified_experience.json",lambda e:e.update(experience_id="f"*32))
        with self.assertRaises(m.Rejected): self.repo.ingest(self.run)
        self.assertEqual(self.repo.stats()["active_records"],1)

    def test_missing_evidence(self):
        (self.run/"events.jsonl").unlink()
        self.rejected()

    def test_unverified(self):
        self.change("summary.json",lambda e:e.update(status="blocked"))
        self.rejected()

    def test_autonomous_scope(self):
        self.change("verified_experience.json",lambda e:e.update(eligible_for_autonomous_execution=True))
        self.rejected()

    def test_mismatched_resolution(self):
        self.change("verified_experience.json",lambda e:e["detector_resolutions"][0].update(event_id="e"*32))
        self.rejected()

    def test_unapproved_hash(self):
        self.log_change(lambda x:x[0].update(skill_sha256="f"*64))
        self.rejected()

    def test_fallback_trace(self):
        self.log_change(lambda x:x.append({"event":"safety_fallback_request","elapsed_sec":18}))
        self.rejected()

    def test_missing_transition(self):
        self.log_change(lambda x:x.remove(next(r for r in x if r["event"]=="detector_transition")))
        self.rejected()

    def test_unverified_jpeg(self):
        self.log_change(lambda x:next(r for r in x if r["event"]=="jpeg_probe").update(verified=False))
        self.rejected()

    def test_service_false_flag_is_observed(self):
        v=m.validate(self.run)
        self.assertFalse(v["record"]["skill_result"]["resume_response"]["reported_success_flag"])
        self.assertEqual(self.repo.ingest(self.run)["status"],"accepted")

    def test_counter_regression(self):
        for file,field in (("summary.json","skill"),("verified_experience.json","skill_result")):
            self.change(file,lambda e:e[field]["verification"]["last"].update(camera_count=1))
        self.rejected()

    def test_audit_detects_bytes_changed(self):
        self.repo.ingest(self.run)
        p=self.run/"events.jsonl"
        p.write_text(p.read_text()+"\n")
        self.assertFalse(self.repo.audit()["verified"])

    def test_audit_detects_database_change(self):
        self.repo.ingest(self.run)
        with self.repo.db:self.repo.db.execute("UPDATE experiences SET latency_sec=999")
        self.assertFalse(self.repo.audit()["verified"])

    def test_bounded_memory_and_evicted_dedup(self):
        self.repo.ingest(self.run)
        for i in range(2,102): self.repo.ingest(fixture(self.root,i))
        s=self.repo.stats()
        self.assertEqual((s["active_records"],s["historical_imports"],s["evicted_records"]),(100,101,1))
        self.assertFalse(self.repo.ingest(self.run)["retained"])
        self.assertTrue(self.repo.audit()["verified"])

    def test_no_learning_or_motion(self):
        self.repo.ingest(self.run)
        s=self.repo.stats()
        self.assertFalse(s["autonomous_execution"])
        self.assertFalse(s["online_model_updates"])


if __name__=="__main__": unittest.main()
