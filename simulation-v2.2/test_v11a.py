import unittest,tempfile,json
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
from carp_v11a_coordinator import *
from iam_carp_v11a import coordinated_recovery
from carp_v09b_planner import rank_plans,run_recovery
from test_v09c import Robot,Memory
from summarize_v11a import audit_handoff,main as summarize_main
from summarize_v09c import audit_dynamic,read
from unittest.mock import patch

FAIL=NativeReport(NativeStatus.FAILED,"grasp","terminal")
GOOD=ControllerState(True,True,False)

class Tests(unittest.TestCase):
    def scenario(self,report=FAIL,state=GOOD,result="SUCCESS",verify=True):
        c=RecoveryCoordinator();events=[];calls=[];s=[state]
        def run(lease):
            lease.require();calls.append(lease)
            if verify:s[0]=replace(s[0],goal_verified=True)
            return result
        r=c.handle(report,lambda:s[0],run,events.append)
        return r,events,calls,c
    def test_native_active(self):
        r,e,a,c=self.scenario(NativeReport(NativeStatus.ACTIVE,None,"running"),ControllerState(True,False,False))
        self.assertEqual(r,Result.WAIT_NATIVE);self.assertFalse(a);self.assertEqual(c.owner,"native")
    def test_native_success(self):
        r,e,a,c=self.scenario(NativeReport(NativeStatus.SUCCEEDED,None,"terminal"),ControllerState(True,True,True))
        self.assertEqual(r,Result.NATIVE_SUCCESS);self.assertFalse(a);self.assertEqual(c.owner,"mission")
    def test_false_native_success(self):
        self.assertEqual(self.scenario(NativeReport(NativeStatus.SUCCEEDED,None,"terminal"))[0],Result.SAFE_STOP)
    def test_unsafe(self):
        r,e,a,c=self.scenario(state=ControllerState(False,True,False));self.assertFalse(a);self.assertEqual(r,Result.SAFE_STOP)
    def test_protective_stop(self):
        r,e,a,c=self.scenario(NativeReport(NativeStatus.FAILED,"protective_stop","hardware"))
        self.assertFalse(a);self.assertEqual(r,Result.SAFE_STOP)
    def test_unknown(self):
        self.assertEqual(self.scenario(NativeReport(NativeStatus.UNKNOWN,None,"no acknowledgement"))[0],Result.SAFE_STOP)
    def test_not_released(self):
        self.assertEqual(self.scenario(state=ControllerState(True,False,False))[0],Result.SAFE_STOP)
    def test_handoff(self):
        r,e,a,c=self.scenario();self.assertEqual(r,Result.CARP_SUCCESS)
        self.assertEqual([x["state"] for x in e],["NATIVE_REPORT","CARP_ACQUIRED","CARP_RETURNED","RESUME_MISSION"])
        self.assertFalse(a[0].may_execute());self.assertEqual(c.owner,"mission")
    def test_unverified(self):
        self.assertEqual(self.scenario(verify=False)[0],Result.SAFE_STOP)
    def test_failed_recovery(self):
        self.assertEqual(self.scenario(result="SAFE_STOP",verify=False)[0],Result.SAFE_STOP)
    def test_reentrancy(self):
        c=RecoveryCoordinator();s=[GOOD];events=[]
        def execute(lease):
            self.assertEqual(c.handle(FAIL,lambda:s[0],lambda l:self.fail("concurrent command"),events.append),Result.BUSY)
            s[0]=replace(GOOD,goal_verified=True);return "SUCCESS"
        self.assertEqual(c.handle(FAIL,lambda:s[0],execute,events.append),Result.CARP_SUCCESS)
    def test_lease_loss(self):
        c=RecoveryCoordinator();s=[GOOD];events=[]
        def execute(lease):
            s[0]=replace(GOOD,native_released=False)
            self.assertFalse(lease.may_execute())
            with self.assertRaises(RuntimeError):lease.require()
            return "SAFE_STOP"
        self.assertEqual(c.handle(FAIL,lambda:s[0],execute,events.append),Result.SAFE_STOP)
    def test_stop_latched(self):
        r,e,a,c=self.scenario(state=replace(GOOD,safe=False))
        self.assertEqual(c.handle(FAIL,lambda:GOOD,lambda l:self.fail("restarted without review"),e.append),Result.SAFE_STOP)
    def test_wait_then_handoff(self):
        c=RecoveryCoordinator();s=[GOOD];ev=[]
        self.assertEqual(c.handle(NativeReport(NativeStatus.ACTIVE,None,"active"),lambda:replace(GOOD,native_released=False),lambda l:self.fail("premature"),ev.append),Result.WAIT_NATIVE)
        def execute(l):
            l.require();s[0]=replace(GOOD,goal_verified=True);return "SUCCESS"
        self.assertEqual(c.handle(FAIL,lambda:s[0],execute,ev.append),Result.CARP_SUCCESS)
    def test_actual_planner_bridge(self):
        r=Robot(fail=True);r.backend=SimpleNamespace(servo=None);r.initial_failure="grasp";r.episode="e";r.cid=3
        logs=[]
        def score(s,a,root):
            p={"RETRY_GRASP":.95,"RETRY_GRASP_HIGH":.65}.get(a.name,.9)
            return dict(p=p,prior_p=p,memory_weight=0.,source="empirical_local" if root else "synthetic_prior",measured_root=root)
        with tempfile.TemporaryDirectory() as t,patch("builtins.print"):
            coord=RecoveryCoordinator()
            res=coordinated_recovery(run_recovery,coord,Path(t),r,lambda s,b:rank_plans(s,b,score),
                Memory(),Memory(),lambda e:logs.append({"episode":"e","cell":3,**e}),lambda x:None)
            out=[{"episode":"e","cell":3,"initial_failure":"grasp","result":res,"steps":len(r.rows)}]
            events=read(Path(t)/"coordinator_v11a.jsonl")
            self.assertEqual(res,"SUCCESS");self.assertGreater(audit_dynamic(logs,r.rows,out)[0]["REPLAN"],0)
            self.assertEqual(audit_handoff(events,out)["RESUME_MISSION"],1)
            events[1]["native_released"]=False
            with self.assertRaises(ValueError):audit_handoff(events,out)
    def test_complete_summary(self):
        r=Robot(fail=True);r.backend=SimpleNamespace(servo=None);r.initial_failure="grasp";r.episode="e";r.cid=3
        with tempfile.TemporaryDirectory() as t,patch("builtins.print"):
            root=Path(t);folder=root/"yaw"/"seed_2300000"/"aem";folder.mkdir(parents=True)
            def file(p,obj):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj),encoding="utf-8")
            def rows(p,rr):p.write_text("".join(json.dumps(x)+"\n" for x in rr),encoding="utf-8")
            file(root/"benchmark_config.json",{"version":"1.1A","backend":"stub","policy":"aem","families":["yaw"],"seed":2300000,"per_family":1,"schedule":[["yaw",2300000]]})
            file(folder/"status.json",{"family":"yaw","seed":2300000,"policy":"expanded","exit_code":0})
            file(folder/"release_v11a.json",{"version":"1.1A","backend":"stub","family":"yaw","seed":2300000,"policy":"aem","mode":"cooperative_synchronous_escalation"})
            rows(folder/"trials.jsonl",[{"metrics":{"seed":2300000,"success":True,"collisions_total":0,"transfers_ok":1,"transfers_planned":1,"cycle_time_s":47}}])
            rows(folder/"scenes.jsonl",[{"scenario":"yaw","seed":2300000,"policy":"valid","outside":[],"clearance_conflicts":[],"offsets":{}}])
            rows(folder/"policy.jsonl",[{"policy":"expanded"}])
            logs=[]
            def score(s,a,root):
                p={"RETRY_GRASP":.95,"RETRY_GRASP_HIGH":.65}.get(a.name,.9)
                return dict(p=p,prior_p=p,memory_weight=0.,source="empirical_local" if root else "synthetic_prior",measured_root=root)
            res=coordinated_recovery(run_recovery,RecoveryCoordinator(),folder,r,lambda s,b:rank_plans(s,b,score),
                Memory(),Memory(),lambda e:logs.append({"episode":"e","cell":3,**e}),lambda x:None)
            out=[{"episode":"e","cell":3,"initial_failure":"grasp","result":res,"steps":len(r.rows)}]
            rows(folder/"episodes_test.jsonl",out);rows(folder/"episode_outcomes_v07c.jsonl",out)
            rows(folder/"planner_v09b.jsonl",logs);rows(folder/"actions.jsonl",r.rows)
            (folder/"console.txt").write_text("[V09B MEMORY] "+json.dumps({"before":0,"after":len(r.rows),"persistent":True}),encoding="utf-8")
            file(root/"yaw"/"aem"/"memory.json",{"scope":{"family":"yaw"},"records":[{}]*len(r.rows)})
            with patch("sys.argv",["summarize_v11a.py",str(root)]):summarize_main()
            report=json.loads((root/"summary_v11a.json").read_text())
            self.assertEqual(report["coordinator"]["CARP_ACQUIRED"],1)
            self.assertEqual(report["missions"]["successes"],1)

    def test_no_commands_busy_simulator(self):
        r=Robot();r.backend=SimpleNamespace(servo=lambda:None);r.initial_failure="motion";r.episode="e";r.cid=3
        with tempfile.TemporaryDirectory() as t,patch("builtins.print"):
            res=coordinated_recovery(lambda *a:self.fail("native still executing"),RecoveryCoordinator(),Path(t),r,None,None,None,None)
            self.assertEqual(res,"SAFE_STOP");self.assertEqual(r.rows,[])

if __name__=="__main__":unittest.main(verbosity=2)
