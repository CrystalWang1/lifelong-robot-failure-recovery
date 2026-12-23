"""Offline verifier tests: fixtures below are fabricated test inputs, not live evidence."""
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from experiments.native_lifecycle_contract import A,B,BT,CASES,CONFIG,ENV,FLAGS,PROFILE,allowed_topic,check_environment,check_pins,check_profile,safe_rows
from experiments.verify_native_lifecycle import check_case,verify,U,I,E,S,F,C,K

class ContractTests(unittest.TestCase):
    def test_pins(self):check_pins()
    def test_profile(self):
        p=check_profile()
        self.assertEqual(set(p["actions"]),{A,B})
        self.assertTrue(all(a.startswith("/mlcarp_s50c/") for a in p["actions"]))
    def test_environment(self):
        with patch.dict(os.environ,ENV,clear=True):check_environment()
    def test_wrong_domain(self):
        with patch.dict(os.environ,dict(ENV,ROS_DOMAIN_ID="0"),clear=True),self.assertRaises(RuntimeError):check_environment()
    def test_wrong_localhost(self):
        with patch.dict(os.environ,dict(ENV,ROS_LOCALHOST_ONLY="0"),clear=True),self.assertRaises(RuntimeError):check_environment()
    def test_missing_env(self):
        with patch.dict(os.environ,{},clear=True),self.assertRaises(RuntimeError):check_environment()
    def test_discovery_override(self):
        with patch.dict(os.environ,dict(ENV,ROS_DISCOVERY_SERVER="127.0.0.1:11811"),clear=True),self.assertRaises(RuntimeError):check_environment()
    def test_topic_allowlist(self):
        for x in ("/cmd_vel","/controller/cmd_vel","/ros_robot_controller/set_motor","/navigate_to_pose/_action/status","/mlcarp_s50c/cmd_vel"):
            self.assertFalse(allowed_topic(x))
        for x in (BT,A+"/_action/status",B+"/_action/feedback"):self.assertTrue(allowed_topic(x))
    def test_partial_jsonline(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"a";p.write_bytes(b'{"a":1}\n{"a":')
            self.assertEqual(safe_rows(p),[{"a":1}])
    def test_missing_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(verify(d)["verified"])
    def test_case_count(self):self.assertEqual(len(CASES),18)

def event(name,t,**kw):return dict(event=name,monotonic_sec=t,**kw)

def row(t,state=U,a=U,b=I,stable=True,goal=None,bgoal=None,**extra):
    def v(s,g):
        return dict(state=s,goal_id=g,reason="none",recovery_counter=0,recovery_counter_increase=0,terminal_received_sec=None,feedback_received_sec=t,conflict=None)
    r=dict(monotonic_sec=t,navigation_status=state,graph_stable=stable,graph_epoch=1,profile=PROFILE,
           observation_only=True,behavior_tree_evidence=None,
           graph=dict(healthy=stable,required_nodes={"/mlcarp_s50c/infra_a":1,"/mlcarp_s50c/infra_b":1,"/mlcarp_s50c/infra_c":1},actions={A:dict(state="present",identity=["old"]),B:dict(state="absent",identity=None)}),
           actions={A:v(a,goal),B:v(b,bgoal)},**{k:False for k in FLAGS})
    r.update(extra)
    return r

def evidence(case):
    n=int(case[1:])
    events=[event("isolation_verified",0,environment=ENV),event("observer_started",1),event("stable_observed",5)]
    rows=[row(1,stable=False),row(2,stable=False),row(3,stable=False),row(4,stable=False),row(5)]
    if n==1:
        for r in rows:
            r["graph"]["required_nodes"]["/mlcarp_s50c/infra_c"]=0
            r["graph_stable"]=False;r["graph"]["healthy"]=False
    elif n==2:
        r=row(6,I,I,I)
        r["graph"]["actions"]={a:dict(state="absent") for a in (A,B)}
        rows.append(r)
    elif n==3:
        r=row(6,U,U,U);r["graph"]["actions"][B]["state"]="present";rows.append(r)
    elif n==9:
        events=[events[0],event("goal_accepted",.1,label="historical",goal_id="dead"),
                event("terminal_done",.2,label="historical",status=6),*events[1:]]
        for t in (6,7,8):
            events.extend([event("status_republished",t,label="historical"),event("wire_status",t+.1,action=A,entries=[["dead",6]])])
    elif n==13:
        events.append(event("duplicate_confirmed",6,owners=["duplicate","server_a"]))
        r=row(7);r["graph"]["actions"][A]["state"]="unknown";rows.append(r)
    else:
        events.extend([event("goal_request",6,label="a"),event("goal_accepted",6.1,label="a",goal_id="g")])
        rows.append(row(7,U if n==12 else E,E,U if n==12 else I,goal="g"))
        if n==5:
            events.append(event("counter_increase",8))
            r=row(9,E,E,goal="g");r["actions"][A].update(recovery_counter=3,recovery_counter_increase=3);rows.append(r)
        elif n==6:
            events.append(event("bt_begin",8))
            rows.append(row(9,E,E,goal="g",behavior_tree_evidence={"goal_attribution":"unavailable","events":[{"node_name":"synthetic_recovery","current_status":"RUNNING"}]}))
        elif n in (7,8,11,18):
            if n==11:
                events.append(event("cancel_request",8));rows.append(row(9,K,K,goal="g"))
            target,code={7:(S,4),8:(F,6),11:(C,5),18:(S,4)}[n]
            events.extend([event("terminal_request",10,label="a"),event("terminal_done",10.1,label="a",status=code)])
            r=row(11,target,target,goal="g");r["actions"][A]["terminal_received_sec"]=10.2;rows.append(r)
            if n==18:
                for t in (11.1,12.1,13.1,14.1):
                    events.extend([event("status_republished",t,label="a"),event("wire_status",t+.1,action=A,entries=[["g",4]])])
                r=row(14,U,U,goal="g");r["actions"][A].update(terminal_received_sec=10.2,reason="terminal_evidence_expired");rows.append(r)
        elif n==10:
            events.extend([event("cancel_request",8),event("cancel_accepted",8.1)])
            rows.append(row(9,K,K,goal="g"))
        elif n==12:
            events.extend([event("goal_request",8,label="b"),event("goal_accepted",8.1,label="b",goal_id="h")])
            r=row(9,U,E,E,goal="g",bgoal="h");r["graph"]["actions"][B]["state"]="present";rows.append(r)
        elif n==14:
            events.extend([event("restart_begin",8),event("restart_created",9)])
            r=row(15,graph_epoch=2);r["graph"]["actions"][A]["identity"]=["new"];rows.append(r)
        elif n==15:
            events.append(event("feedback_paused",8))
            r=row(11,U,U,goal="g");r["actions"][A].update(reason="active_goal_without_fresh_execution_evidence",feedback_received_sec=8);rows.append(r)
        elif n==16:
            events.append(event("counter_regressed",8))
            r=row(9,U,U,goal="g");r["actions"][A]["conflict"]="invalid_or_regressing_recovery_counter";rows.append(r)
        elif n==17:
            events.extend([event("observer_pause",8),event("observer_resume",11.5)])
            rows.append(row(12,U,stable=False,graph_epoch=2))
    events.append(event("observer_completed",40,returncode=0))
    from collections import Counter
    summary=dict(completed=True,termination_error=None,graph_errors=0,callback_errors=0,elapsed_sec=40,requested_duration_sec=40,samples=len(rows),navigation_status_counts=dict(Counter(r["navigation_status"] for r in rows)),profile=PROFILE,config_sha256=hashlib.sha256(CONFIG.read_bytes()).hexdigest(),observation_only=True,**{k:False for k in ("intervention_authorized","physical_motion_enabled","motion_commands","autonomous_execution")})
    return rows,summary,events

class VerifierTests(unittest.TestCase):
    def test_all_scenarios_positive(self):
        for case in CASES:
            with self.subTest(case=case):
                checks=check_case(case,*evidence(case))
                self.assertTrue(all(checks.values()),checks)
    def test_all_scenarios_reject_no_specific_evidence(self):
        for case in CASES:
            with self.subTest(case=case):
                rows,s,e=evidence(case)
                # Keep the generic structural checks, remove scenario evidence.
                from collections import Counter
                rows=[row(t,stable=False) for t in range(1,6)]
                s["samples"]=len(rows);s["navigation_status_counts"]=dict(Counter(r["navigation_status"] for r in rows))
                self.assertFalse(all(check_case(case,rows,s,e).values()))
    def test_false_terminal_timestamp(self):
        r,s,e=evidence("S18")
        r[-1]["actions"][A]["terminal_received_sec"]=13.1
        self.assertFalse(check_case("S18",r,s,e)["original_terminal_timestamp"])
    def test_wrong_goal(self):
        r,s,e=evidence("S07")
        r[-1]["actions"][A]["goal_id"]="other"
        self.assertFalse(check_case("S07",r,s,e)["terminal"])
    def test_no_historical_wire(self):
        r,s,e=evidence("S09")
        e=[x for x in e if x["event"]!="wire_status"]
        self.assertFalse(check_case("S09",r,s,e)["historical_before_start"])
    def test_motion_flag(self):
        r,s,e=evidence("S04")
        r[-1]["motion_commands"]=True
        self.assertFalse(check_case("S04",r,s,e)["observation_only"])
    def test_restart_same_identity(self):
        r,s,e=evidence("S14")
        r[-1]["graph"]["actions"][A]["identity"]=["old"]
        self.assertFalse(check_case("S14",r,s,e)["identity_changed_and_history_reset"])
    def test_gap_no_epoch_change(self):
        r,s,e=evidence("S17");r[-1]["graph_epoch"]=1
        self.assertFalse(check_case("S17",r,s,e)["gap_reset"])
    def test_bt_not_attributed(self):
        r,s,e=evidence("S06");r[-1]["behavior_tree_evidence"]["goal_attribution"]="g"
        self.assertFalse(check_case("S06",r,s,e)["bt_evidence"])
    def test_conflict_not_just_unknown(self):
        r,s,e=evidence("S16");r[-1]["actions"][A]["conflict"]=None
        self.assertFalse(check_case("S16",r,s,e)["regression_conflict"])
    def test_stale_requires_expiry(self):
        r,s,e=evidence("S15");r[-1]["actions"][A]["feedback_received_sec"]=10.9
        self.assertFalse(check_case("S15",r,s,e)["stale_feedback"])
    def test_duplicate_needs_graph_probe(self):
        r,s,e=evidence("S13");e=[x for x in e if x["event"]!="duplicate_confirmed"]
        self.assertFalse(check_case("S13",r,s,e)["duplicate_confirmed"])
    def test_incomplete_summary(self):
        r,s,e=evidence("S04");s["completed"]=False
        self.assertFalse(check_case("S04",r,s,e)["completed"])

    def test_file_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            case=root/"S04"; obs=case/"observer"; obs.mkdir(parents=True)
            (root/"plan.json").write_text(json.dumps(dict(cases=["S04"],environment=ENV)))
            rows,summary,events=evidence("S04")
            (obs/"observations.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
            (obs/"summary.json").write_text(json.dumps(summary))
            (case/"stimulus.jsonl").write_text("".join(json.dumps(e)+"\n" for e in events))
            (case/"fixture_result.json").write_text(json.dumps(dict(completed=True,cleanup_completed=True)))
            (case/"observer_console.txt").write_text("fabricated unit test")
            (case/"fixture_console.txt").write_text("fabricated unit test")
            report=verify(root,["S04"])
            self.assertTrue(report["verified"],report)
            self.assertEqual(len(report["cases"]["S04"]["hashes"]),6)
            self.assertFalse(verify(root)["verified"])
            (root/"plan.json").write_text(json.dumps(dict(cases=["S04"],environment=dict(ENV,ROS_DOMAIN_ID="0"))))
            self.assertFalse(verify(root,["S04"])["verified"])
