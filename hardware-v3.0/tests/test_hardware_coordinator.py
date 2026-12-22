import copy
import tempfile
import unittest
from pathlib import Path
from recovery import hardware_coordinator as h
from detection.failure_detector import load_config
from recovery import camera_recovery as camera

RULES = sorted(h.TARGET)
SESSION = "session-test"
CFG = load_config()


class Clock:
    def __init__(self): self.t = 10.
    def now(self): return self.t
    def sleep(self, seconds): self.t += seconds


def sample(stale=False):
    return {"uptime": 100., "camera_status": "stale" if stale else "receiving",
            "camera_age": 3. if stale else .01, "camera_count": 100,
            "camera_rate": 15, "jpeg_status": "stale" if stale else "receiving",
            "jpeg_age": 3. if stale else .02, "jpeg_count": 100,
            "jpeg_rate": 8, "jpeg_errors": 0}


def event(rule, phase="opened", event_id=None, t=12.):
    return {"rule": rule, "event_id": event_id or rule+"-id", "phase": phase,
            "time_sec": t, "session_id": SESSION}


def snapshot(state="baseline", **overrides):
    opened = [event(r) for r in RULES]
    active = [{"rule": r, "event_id": r+"-id", "opened_sec": 12.} for r in RULES]
    result = {"report": {"session_id": SESSION,
        "active_events": active if state=="fault" else [],
        "rule_coverage": {r: {"evaluated": 15} for r in RULES}},
        "events": [] if state=="baseline" else opened + (
            [event(r, "resolved", t=18.) for r in RULES] if state=="resolved" else []),
        "age": .01, "elapsed": 14., "fatal": None, "errors": [],
        "sample": sample(state=="fault"), "samples": 30, "successful": 30}
    result.update(overrides)
    return result


class Log:
    def __init__(self, clock): self.clock = clock; self.events = []
    def emit(self, name, **data): self.events.append((name, data)); return self.clock.now()


class FakeObserver:
    def __init__(self, clock): self.clock = clock; self.state = "baseline"; self.modify = None
    def snapshot(self):
        s = snapshot(self.state)
        s["elapsed"] = self.clock.now()
        return self.modify(s) if self.modify else s


class IO:
    def __init__(self, obs, pause_ack=True):
        self.obs = obs; self.calls = []; self.pause_ack = pause_ack
    def capture(self, enabled):
        self.calls.append(enabled)
        self.obs.state = "resolved" if enabled else "fault"
        return {"service_response_observed": True if enabled else self.pause_ack}


def fake_skill(mode, io, log, clock, sleep):
    if mode == "probe": return {"status": "healthy"}
    io.capture(True)
    return {"status": "verified", "precondition_verified": True, "verification_passed": True,
            "command_sent": True, "fallback_attempted": False}


class CoordinatorTests(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(h.validate_registry()["skill_id"], camera.SKILL_ID)
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"registry.json"
            f.write_text('{"registry_version":1,"skills":[]}')
            with self.assertRaises(h.Blocked): h.validate_registry(f)

    def test_baseline(self):
        self.assertTrue(h.baseline_ready(snapshot(), CFG))
        self.assertFalse(h.baseline_ready(snapshot(elapsed=2), CFG))
        self.assertFalse(h.baseline_ready(snapshot("fault"), CFG))

    def test_selection_exact_pair(self):
        s=snapshot("fault")
        self.assertEqual(set(h.select(s, 10)["event_ids"]), h.TARGET)
        s["report"]["active_events"].pop()
        self.assertIsNone(h.select(s, 10))

    def test_selection_rejects_unrelated(self):
        s=snapshot("fault")
        s["report"]["active_events"].append({"rule":"F12:connection","event_id":"other"})
        with self.assertRaises(h.Blocked): h.select(s, 10)

    def test_selection_rejects_prior_warning(self):
        with self.assertRaises(h.Blocked): h.select(snapshot("fault"), 13)

    def test_selection_rejects_discontinuity(self):
        with self.assertRaises(h.Blocked): h.select(snapshot("fault",errors=["restart"]), 10)
        self.assertIsNone(h.select(snapshot("fault",age=2), 10))

    def test_selection_rejects_reopened_warning(self):
        s=snapshot("fault")
        s["events"].insert(0,event(RULES[0],event_id="previous-id"))
        with self.assertRaises(h.Blocked): h.select(s, 10)

    def test_resolution_exact_ids(self):
        selected=h.select(snapshot("fault"),10)
        self.assertEqual(len(h.verify_resolution(snapshot("resolved"),selected)),2)
        s=snapshot("resolved")
        s["events"][-1]["event_id"]="new-id"
        with self.assertRaises(h.Blocked): h.verify_resolution(s,selected)

    def test_resolution_interrupted(self):
        selected=h.select(snapshot("fault"),10)
        s=snapshot("resolved")
        s["events"][-1]["phase"]="interrupted"
        with self.assertRaises(h.Blocked): h.verify_resolution(s,selected)

    def test_resolution_requires_all_and_freshness(self):
        selected=h.select(snapshot("fault"),10)
        s=snapshot("resolved")
        s["events"].pop()
        self.assertIsNone(h.verify_resolution(s,selected))
        self.assertIsNone(h.verify_resolution(snapshot("resolved",age=2),selected))

    def test_guard(self):
        c=Clock(); obs=FakeObserver(c); io=IO(obs)
        obs.state="fault"
        guarded=h.GuardedIO(io,obs,h.select(snapshot("fault"),10))
        with self.assertRaises(h.Blocked): guarded.capture(False)
        obs.state="baseline"
        with self.assertRaises(h.Blocked): guarded.capture(True)
        self.assertEqual(io.calls,[])

    def execute(self, authorized=True, pause_ack=True, skill=fake_skill, modify=None):
        c=Clock(); obs=FakeObserver(c); obs.modify=modify
        io=IO(obs,pause_ack); log=Log(c)
        result=h.run_trial(obs,io,log,CFG,authorized=authorized,skill_run=skill,
                           clock=c.now,sleep=c.sleep)
        return result, io

    def test_complete_trial(self):
        r,io=self.execute()
        self.assertEqual(r["status"],"verified",r)
        self.assertTrue(r["experience_eligible"])
        self.assertEqual(io.calls,[False,True])
        self.assertFalse(r["fallback_attempted"])

    def test_no_authorization(self):
        r,io=self.execute(authorized=False)
        self.assertFalse(r["experience_eligible"])
        self.assertEqual(io.calls,[])

    def test_unconfirmed_pause_restored_no_experience(self):
        r,io=self.execute(pause_ack=False)
        self.assertFalse(r["experience_eligible"])
        self.assertTrue(r["fallback_attempted"])
        self.assertEqual(io.calls,[False,True])

    def test_failed_skill_restored_no_experience(self):
        def bad(mode,io,log,clock,sleep):
            if mode=="probe": return {"status":"healthy"}
            return {"status":"precondition_not_verified","verification_passed":False}
        r,io=self.execute(skill=bad)
        self.assertFalse(r["experience_eligible"])
        self.assertEqual(io.calls,[False,True])
        self.assertTrue(r["fallback_attempted"])

    def test_detector_resolution_required(self):
        def no_resolution(s):
            if s["events"] and not s["report"]["active_events"]:
                s["events"]=s["events"][:2]
            return s
        r,io=self.execute(modify=no_resolution)
        self.assertFalse(r["experience_eligible"])
        self.assertEqual(io.calls,[False,True])
        self.assertFalse(r["fallback_attempted"])

    def test_uncertain_skill_response_no_experience(self):
        def uncertain(mode,io,log,clock,sleep):
            r=fake_skill(mode,io,log,clock,sleep)
            if mode=="recover": r["status"]="restored_action_unconfirmed"
            return r
        r,io=self.execute(skill=uncertain)
        self.assertFalse(r["experience_eligible"])
        self.assertFalse(r["fallback_attempted"])


    def test_real_detector_and_real_skill_together(self):
        # Virtual time + synthetic ROS camera transport, not real hardware.
        from test_failure_detector import frame
        from detection.failure_detector import FailureDetector
        class Rig:
            def __init__(self):
                self.t=0.; self.d=FailureDetector(CFG, stationary=False)
                self.paused_at=None; self.counter=100; self.events=[]; self.calls=[]
                self.tick()
            def now(self): return self.t
            def raw(self):
                d=frame(self.t+100.)
                age=.01 if self.paused_at is None else self.t-self.paused_at
                status="stale" if age>1 else "receiving"
                d["sensors"]["camera"].update(status=status,age_sec=age,message_count=self.counter)
                d["camera_jpeg"].update(status=status,age_sec=age,encoded_count=self.counter)
                return d
            def tick(self):
                self.events.extend(self.d.step(self.t,self.raw()))
            def sleep(self,dt):
                self.t+=dt
                if self.paused_at is None: self.counter+=3
                self.tick()
            def telemetry(self): return camera.parse(self.raw())
            def jpeg(self):
                return {"valid_jpeg": self.paused_at is None,"sequence":self.counter,
                        "age_sec":.01,"size_bytes":20000}
            def capture(self, enabled):
                self.calls.append(enabled)
                self.paused_at=None if enabled else self.t
                self.sleep(.5)
                return {"service_response_observed":True,"reported_success_flag":False}
            def snapshot(self):
                return {"report":copy.deepcopy(self.d.report()), "events":copy.deepcopy(self.events),
                        "errors":[],"fatal":None,"sample":self.telemetry(),"age":0.,
                        "elapsed":self.t}
        rig=Rig()
        log=Log(rig)
        r=h.run_trial(rig,rig,log,CFG,authorized=True,clock=rig.now,sleep=rig.sleep)
        self.assertEqual(r["status"],"verified",r)
        self.assertEqual(rig.calls,[False,True])
        self.assertEqual(len(r["detector_resolutions"]),2)
        self.assertTrue(r["experience_eligible"])


if __name__ == "__main__":
    unittest.main()
