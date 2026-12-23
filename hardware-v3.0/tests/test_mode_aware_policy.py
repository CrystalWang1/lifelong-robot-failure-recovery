import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from safety.mode_aware_policy import DEFAULT, FLAGS, MOTOR, TWIST, Observer, check_graph, decode_values, load_profile
from safety.verify_mode_aware import audit
import hashlib

class Tests(unittest.TestCase):
    def setUp(self):
        self.name,self.p=load_profile()
        self.g={}
        i=0
        for t,s in self.p["topics"].items():
            def ep(n):
                nonlocal i
                i+=1
                return dict(name=n,gid=f"{i:04x}",type=s["type"])
            self.g[t]=dict(publishers=[ep(n) for n in s["required"]],receivers=[ep(s["receiver"])])
        self.o=Observer(self.p)
        self.t="/controller/cmd_vel"
        self.m="/ros_robot_controller/set_motor"
    def stable(self):
        for n in range(6):self.o.graph_update(self.g,n)
        self.assertTrue(self.o.current(5))
    def test_expected_native_graph(self):
        self.assertEqual(set(check_graph(self.g,self.p).values()),{"EXPECTED"})
    def test_startup(self):
        self.o.graph_update(self.g,0)
        self.assertFalse(self.o.assess(0)["graph_stable"])
    def test_silent_not_idle(self):
        self.stable()
        self.assertEqual(self.o.assess(5)["mode"],"NATIVE_MODE_UNKNOWN")
    def test_zero_not_idle(self):
        self.stable(); self.o.receive(self.t,"ZERO",5,self.o.epoch)
        self.assertEqual(self.o.assess(5)["mode"],"NATIVE_MODE_UNKNOWN")
    def test_nonzero_unknown_source(self):
        self.stable();self.o.receive(self.t,"NONZERO",5,self.o.epoch)
        r=self.o.assess(5)
        self.assertEqual(r["mode"],"NATIVE_COMMAND_ACTIVITY_UNATTRIBUTED")
        self.assertEqual(r["routes"][self.t]["source_attribution"],"UNAVAILABLE")
    def test_zero_does_not_erase_recent_nonzero(self):
        self.stable();self.o.receive(self.t,"NONZERO",5,self.o.epoch);self.o.receive(self.t,"ZERO",5.1,self.o.epoch)
        self.assertEqual(self.o.assess(5.2)["routes"][self.t]["activity"],"NONZERO_OBSERVED")
    def test_receipt_expiry(self):
        self.stable();self.o.receive(self.t,"NONZERO",5,self.o.epoch)
        self.assertEqual(self.o.assess(6.1)["routes"][self.t]["activity"],"UNKNOWN")
    def test_gap(self):
        self.stable();self.assertFalse(self.o.assess(7.1)["graph_stable"])
    def test_epoch_change(self):
        self.stable();e=self.o.epoch;self.o.receive(self.t,"NONZERO",5,e)
        self.g[self.t]["publishers"][0]["gid"]="abcd"
        self.o.graph_update(self.g,6)
        self.assertNotEqual(self.o.epoch,e)
        self.assertFalse(self.o.receive(self.t,"NONZERO",6,e))
        self.assertEqual(self.o.assess(6)["routes"][self.t]["activity"],"UNKNOWN")
    def test_unexpected(self):
        self.g[self.t]["publishers"][0]["name"]="/unrecognized"
        self.assertEqual(check_graph(self.g,self.p)[self.t],"FAIL")
    def test_duplicate(self):
        self.g[self.t]["publishers"].append(copy.deepcopy(self.g[self.t]["publishers"][0]))
        self.assertEqual(check_graph(self.g,self.p)[self.t],"FAIL")
    def test_duplicate_gid(self):
        self.g[self.t]["publishers"][1]["gid"]=self.g[self.t]["publishers"][0]["gid"]
        self.assertEqual(check_graph(self.g,self.p)[self.t],"FAIL")
    def test_missing(self):
        self.g[self.t]["publishers"].pop()
        self.assertEqual(check_graph(self.g,self.p)[self.t],"UNKNOWN")
    def test_receiver(self):
        self.g[self.t]["receivers"]=[]
        self.assertEqual(check_graph(self.g,self.p)[self.t],"FAIL")
    def test_unknown(self):
        self.g[self.t]["publishers"][0]["name"]="UNKNOWN"
        self.assertEqual(check_graph(self.g,self.p)[self.t],"UNKNOWN")
    def test_bad_gid(self):
        self.g[self.t]["publishers"][0]["gid"]="0000"
        self.assertEqual(check_graph(self.g,self.p)[self.t],"UNKNOWN")
    def test_bad_type(self):
        self.g[self.t]["publishers"][0]["type"]="foo"
        self.assertEqual(check_graph(self.g,self.p)[self.t],"UNKNOWN")
    def test_invalid_activity(self):
        self.stable();self.o.receive(self.t,"INVALID",5,self.o.epoch)
        self.assertEqual(self.o.assess(5)["mode"],"UNKNOWN_OR_CONFLICTING_CONTROL")
    def test_motor_only(self):
        self.stable();self.o.receive(self.m,"NONZERO",5,self.o.epoch)
        self.assertEqual(self.o.assess(5)["mode"],"NATIVE_COMMAND_ACTIVITY_UNATTRIBUTED")
    def test_velocity_and_motor_not_automatically_conflict(self):
        self.stable()
        for t in (self.t,self.m):self.o.receive(t,"NONZERO",5,self.o.epoch)
        self.assertEqual(self.o.assess(5)["mode"],"NATIVE_COMMAND_ACTIVITY_UNATTRIBUTED")
    def test_multiple_velocity_routes(self):
        self.p["topics"]["/cmd_vel"]["optional"]=["/app"]
        self.g["/cmd_vel"]["publishers"]=[dict(name="/app",gid="abcd",type=TWIST)]
        self.stable()
        for t in (self.t,"/cmd_vel"):self.o.receive(t,"NONZERO",5,self.o.epoch)
        self.assertEqual(self.o.assess(5)["reason"],"multiple_velocity_routes_observed")
    def test_native_capability_not_recovery(self):
        self.stable();r=self.o.assess(5,dict(healthy=True,actions={"a":{"state":"present"}}))
        self.assertEqual(r["native_navigation_capability"],"NAVIGATION_CAPABILITY_DISCOVERED")
        self.assertEqual(r["native_recovery_status"],"UNKNOWN")
    def test_native_absent_not_idle(self):
        self.stable();r=self.o.assess(5,dict(healthy=True,actions={"a":{"state":"absent"}}))
        self.assertEqual(r["native_navigation_capability"],"CONFIGURED_ACTIONS_NOT_DISCOVERED")
        self.assertEqual(r["mode"],"NATIVE_MODE_UNKNOWN")
    def test_flags(self):
        self.stable()
        for status in ("ZERO","NONZERO","INVALID"):
            self.o.receive(self.t,status,5,self.o.epoch)
            self.assertTrue(all(self.o.assess(5)[k] is v for k,v in FLAGS.items()))
    def test_nan(self):
        v=NS(x=float("nan"),y=0.,z=0.)
        self.assertEqual(decode_values(TWIST,NS(linear=v,angular=v)),"INVALID")
    def test_twist_zero(self):
        v=NS(x=0.,y=0.,z=0.)
        self.assertEqual(decode_values(TWIST,NS(linear=v,angular=v)),"ZERO")
    def test_motor_empty(self):
        self.assertEqual(decode_values(MOTOR,NS(data=[])),"INVALID")
    def test_motor_nonzero(self):
        self.assertEqual(decode_values(MOTOR,NS(data=[NS(rps=-1.)])),"NONZERO")
    def test_config_locked(self):
        raw=json.loads(DEFAULT.read_text());raw["profiles"][self.name]["execution_enabled"]=True
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"cfg.json";p.write_text(json.dumps(raw))
            with self.assertRaises(ValueError):load_profile(p)
    def test_config_missing_route(self):
        raw=json.loads(DEFAULT.read_text());del raw["profiles"][self.name]["topics"][self.m]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"cfg.json";p.write_text(json.dumps(raw))
            with self.assertRaises(ValueError):load_profile(p)
    def test_replay_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            rows=[]
            for n in range(6):
                self.o.graph_update(self.g,n)
                rows.append(dict(profile=self.name,monotonic_sec=n,elapsed_sec=n,
                                 graph=self.g,native_graph={},prior_receipts=[],**self.o.assess(n)))
            receipt=dict(topic=self.t,activity="NONZERO",received_sec=5.1,epoch=self.o.epoch,accepted=True)
            self.o.receive(self.t,"NONZERO",5.1,self.o.epoch)
            self.o.graph_update(self.g,6)
            rows.append(dict(profile=self.name,monotonic_sec=6,elapsed_sec=6,graph=self.g,
                             native_graph={},prior_receipts=[receipt],**self.o.assess(6)))
            f=p/"observations.jsonl"
            f.write_text("".join(json.dumps(r)+"\n" for r in rows))
            (p/"tail_receipts.json").write_text("[]")
            from collections import Counter
            (p/"summary.json").write_text(json.dumps(dict(profile=self.name,config_sha256=hashlib.sha256(DEFAULT.read_bytes()).hexdigest(),
                         completed=True,termination_error=None,elapsed_sec=7,requested_duration_sec=7,
                         samples=7,mode_counts=dict(Counter(r["mode"] for r in rows)),receipt_counts={self.t+":NONZERO":1},
                         graph_errors=0,native_graph_errors=0,callback_errors=0,**FLAGS)))
            self.assertTrue(audit(p)["verified"])
            rows[-1]["intervention_authorized"]=True
            f.write_text("".join(json.dumps(r)+"\n" for r in rows))
            with self.assertRaises(ValueError):audit(p)

if __name__=="__main__": unittest.main()
