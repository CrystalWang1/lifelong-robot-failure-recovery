"""Offline contract and independent verifier tests (fabricated evidence, not hardware)."""
import json
from collections import Counter
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from experiments.mode_aware_contract import ENV, CASES, allowed_topic, check_environment
from experiments.mode_aware_synthetic_common import config_bytes, T, M, V, PROFILE, UNKNOWN, ACTIVE, AMBIGUOUS
from experiments.verify_mode_aware_synthetic import STAGES, ISOLATION, scenario, verify
from safety.mode_aware_policy import Observer, load_profile, FLAGS

def mock_evidence(case):
    """Generate policy outputs and stage events, including callback records."""
    with tempfile.TemporaryDirectory() as d:
        c=Path(d)/"config.json"; c.write_bytes(config_bytes(case)); _,p=load_profile(c,PROFILE)
    g={}
    i=0
    for t,spec in p["topics"].items():
        def ep(name):
            nonlocal i
            i+=1
            return dict(name=name,gid=f"{i:04x}",type=spec["type"])
        g[t]=dict(publishers=[ep(n) for n in spec["required"]+spec["optional"]],receivers=[ep(spec["receiver"])])
    state=Observer(p)
    rows=[];events=[];now=0.
    def mark(event,**kw):
        events.append(dict(event=event,monotonic_sec=now,**kw))
    def sample(receipts=()):
        nonlocal now
        pending=[]
        for route,owner,activity in receipts:
            mark("publish_attempt",route=route,owner=owner,activity=activity)
            pending.append(dict(topic=route,activity=activity,received_sec=now,epoch=state.epoch,
                                accepted=state.receive(route,activity,now,state.epoch)))
        now+=.25
        state.graph_update(g,now)
        rows.append(dict(monotonic_sec=now,graph=json.loads(json.dumps(g)),prior_receipts=pending,**state.assess(now,{})))
    def stage(label,receipts=(),settle=False):
        nonlocal now
        now+=.001
        mark("stage_begin",stage=label)
        for _ in range(24 if settle else 1):sample(receipts)
        mark("stage_end",stage=label,sample_sec=now)
    mark("isolation_verified",**ISOLATION)
    now=.1
    mark("observer_started")
    stage("initial_silence",settle=True)
    cmd=[(T,"/joystick_control","NONZERO")]
    if case=="M01":stage("zero",[(T,"/joystick_control","ZERO")])
    elif case=="M02":stage("velocity_motor",cmd+[(M,"/odom_publisher","NONZERO")])
    elif case=="M03":stage("dual_velocity",cmd+[(V,"/synthetic_velocity","NONZERO")])
    elif case=="M04":
        mark("add_unexpected_publisher")
        g[T]["publishers"].append(dict(name="/unexpected_publisher",gid="aaaa",type=p["topics"][T]["type"]))
        stage("publisher_anomaly")
        g[T]["publishers"].pop(); stage("publisher_removed",settle=True)
        mark("add_unexpected_receiver")
        g[T]["receivers"].append(dict(name="/unexpected_receiver",gid="bbbb",type=p["topics"][T]["type"]))
        stage("receiver_anomaly")
        g[T]["receivers"].pop(); stage("receiver_removed",settle=True)
    elif case=="M05":
        stage("pre_restart_activity",cmd)
        mark("remove_required_publisher")
        endpoint=next(e for e in g[T]["publishers"] if e["name"]=="/joystick_control")
        g[T]["publishers"].remove(endpoint); stage("publisher_missing")
        mark("recreate_required_publisher")
        endpoint["gid"]="ffff"; g[T]["publishers"].append(endpoint); stage("rediscovered",settle=True)
    elif case=="M06":
        stage("active",cmd)
        mark("stage_begin",stage="expired")
        for _ in range(6): sample()
        mark("stage_end",stage="expired",sample_sec=now)
        stage("invalid",[(T,"/joystick_control","INVALID")])
    mark("observer_completed")
    return rows,events

class Tests(unittest.TestCase):
    def test_cases(self):
        self.assertEqual(set(STAGES),set(CASES))
    def test_factory_topics_rejected(self):
        for topic in (T,M,V,"/app/cmd_vel"):
            self.assertFalse(allowed_topic(topic))
    def test_wrong_domain(self):
        import os
        with patch.dict(os.environ,dict(ENV,ROS_DOMAIN_ID="0"),clear=True),self.assertRaises(RuntimeError):
            check_environment()
    def test_profile_only_m03_optional(self):
        for case in CASES:
            p=json.loads(config_bytes(case))["profiles"][PROFILE]
            self.assertEqual(p["topics"][V]["optional"],["/synthetic_velocity"] if case=="M03" else [])
            self.assertFalse(p["execution_enabled"])
    def test_six_positive(self):
        for case in CASES:
            with self.subTest(case=case):
                rows,events=mock_evidence(case)
                self.assertTrue(all((checks:=scenario(case,rows,events)).values()),checks)
    def test_no_actual_receipt(self):
        rows,events=mock_evidence("M02")
        for r in rows:r["prior_receipts"]=[]
        self.assertFalse(scenario("M02",rows,events)["velocity_motor_activity"])
    def test_no_publication_attempt(self):
        rows,events=mock_evidence("M01")
        events=[e for e in events if e["event"]!="publish_attempt"]
        self.assertFalse(scenario("M01",rows,events)["zero_not_idle"])
    def test_authority_flag(self):
        rows,events=mock_evidence("M02")
        rows[-1]["intervention_authorized"]=True
        self.assertFalse(scenario("M02",rows,events)["observation_only"])
    def test_restart_gid(self):
        rows,events=mock_evidence("M05")
        def gid(r):return next(e for e in r["graph"][T]["publishers"] if e["name"]=="/joystick_control")["gid"]
        old=gid(rows[0])
        next(e for e in rows[-1]["graph"][T]["publishers"] if e["name"]=="/joystick_control")["gid"]=old
        self.assertFalse(scenario("M05",rows,events)["new_gid_epoch"])
    def test_missing_evidence(self):
        with tempfile.TemporaryDirectory() as d:self.assertFalse(verify(d)["verified"])
    def test_full_verification_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); d=root/"M01"; d.mkdir()
            rows,events=mock_evidence("M01")
            (root/"plan.json").write_text(json.dumps(dict(cases=["M01"],isolation=ISOLATION)))
            cfg=d/"synthetic_profile.json"; cfg.write_bytes(config_bytes("M01"))
            for r in rows:
                r.update(profile=PROFILE,elapsed_sec=r["monotonic_sec"],native_graph={})
            (d/"observations.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
            (d/"stimulus.jsonl").write_text("".join(json.dumps(e)+"\n" for e in events))
            (d/"tail_receipts.json").write_text("[]")
            summary=dict(profile=PROFILE,config_sha256=hashlib.sha256(cfg.read_bytes()).hexdigest(),
                elapsed_sec=rows[-1]["monotonic_sec"],requested_duration_sec=5.0,samples=len(rows),
                mode_counts=dict(Counter(r["mode"] for r in rows)),
                receipt_counts=dict(Counter(e["topic"]+":"+e["activity"] for r in rows for e in r["prior_receipts"])),
                completed=True,termination_error=None,graph_errors=0,native_graph_errors=0,callback_errors=0,**FLAGS)
            (d/"summary.json").write_text(json.dumps(summary))
            (d/"fixture_result.json").write_text(json.dumps(dict(completed=True,cleanup_completed=True,error=None)))
            (d/"console.txt").write_text("fabricated offline test")
            r=verify(root,["M01"])
            self.assertTrue(r["verified"],r)
            self.assertFalse(verify(root)["verified"])
            summary["graph_errors"]=1
            (d/"summary.json").write_text(json.dumps(summary))
            self.assertFalse(verify(root,["M01"])["verified"])
    def test_wrong_stage_timestamp(self):
        rows,events=mock_evidence("M01")
        events[-2]["sample_sec"]=-1
        with self.assertRaises(ValueError):scenario("M01",rows,events)

if __name__=="__main__":unittest.main()
