"""No robot motion: unit tests and actual symbolic planner using a mock robot."""
import unittest,tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from carp_v11b_interface import *
from iam_carp_v11b import coordinated_recovery
from carp_v09b_planner import rank_plans,run_recovery
from test_v09c import Robot,Memory
from summarize_v09c import read,audit_dynamic
from summarize_v11a import audit_handoff

TASK="pick_3"
FAILED=NativeReport(NativeStatus.FAILED,"grasp","native task returned terminal failure")
BASE=ComponentStatus("mir250",True,True,True)
ARM=ComponentStatus("ur5e",True,True,True)
READY=ControlSnapshot(TASK,FAILED,(BASE,ARM),True,True,True,False)

class Tests(unittest.TestCase):
    def setUp(self):
        self.interface=CoordinationInterface(("mir250","ur5e"))
        self.state=READY;self.calls=0;self.events=[]
    def run_case(self,result="SUCCESS",finish=True):
        def recovery(lease):
            lease.require();self.calls+=1
            if finish:self.state=replace(self.state,goal_verified=True)
            return result
        return self.interface.coordinate(TASK,lambda:self.state,recovery,self.events.append)
    def test_handoff_and_verified_resume(self):
        self.assertEqual(self.run_case(),Result.CARP_SUCCESS)
        self.assertEqual(self.calls,1)
        self.assertEqual([e["state"] for e in self.events],["NATIVE_REPORT","CARP_ACQUIRED","CARP_RETURNED","RESUME_MISSION"])
    def test_native_active(self):
        self.state=replace(READY,report=NativeReport(NativeStatus.ACTIVE,None,"busy"),
                           handoff_confirmed=False,components=(replace(BASE,native_released=False),ARM))
        self.assertEqual(self.run_case(),Result.WAIT_NATIVE);self.assertEqual(self.calls,0)
        self.state=READY
        self.assertEqual(self.run_case(),Result.CARP_SUCCESS)
    def test_native_success(self):
        self.state=replace(READY,report=NativeReport(NativeStatus.SUCCEEDED,None,"terminal"),goal_verified=True)
        self.assertEqual(self.run_case(),Result.NATIVE_SUCCESS);self.assertEqual(self.calls,0)
    def test_initial_conflicting_goal_cannot_be_replaced(self):
        samples=iter((replace(READY,goal_verified=True),READY))
        r=self.interface.coordinate(TASK,lambda:next(samples),lambda l:self.fail("command issued"),self.events.append)
        self.assertEqual(r,Result.SAFE_STOP)
    def test_unverified_goal(self):
        self.assertEqual(self.run_case(finish=False),Result.SAFE_STOP)
    def test_each_component_has_veto(self):
        for field in ("motion_permitted","status_fresh","native_released"):
            for value in (False,None,1):
                for c in (BASE,ARM):
                    with self.subTest(field=field,value=value,component=c.name):
                        self.interface=CoordinationInterface(("mir250","ur5e"));self.calls=0
                        comps=(replace(BASE,**{field:value}),ARM) if c is BASE else (BASE,replace(ARM,**{field:value}))
                        self.state=replace(READY,components=comps)
                        self.assertEqual(self.run_case(),Result.SAFE_STOP);self.assertEqual(self.calls,0)
    def test_system_veto(self):
        for field in ("system_motion_permitted","system_status_fresh","handoff_confirmed","goal_verified"):
            for value in ((None,1) if field=="goal_verified" else (False,None,1)):
                self.interface=CoordinationInterface(("mir250","ur5e"));self.calls=0
                self.state=replace(READY,**{field:value})
                self.assertEqual(self.run_case(),Result.SAFE_STOP);self.assertEqual(self.calls,0)
    def test_missing_duplicate_wrong_component(self):
        for comps in ((BASE,),(BASE,BASE),(BASE,ARM,ComponentStatus("extra",True,True,True))):
            self.interface=CoordinationInterface(("mir250","ur5e")); self.calls=0
            self.state=replace(READY,components=comps)
            self.assertEqual(self.run_case(),Result.SAFE_STOP);self.assertEqual(self.calls,0)
    def test_wrong_task(self):
        self.state=replace(READY,task_id="previous-task")
        self.assertEqual(self.run_case(),Result.SAFE_STOP);self.assertEqual(self.calls,0)
    def test_protective_stop_not_recoverable(self):
        self.state=replace(READY,report=NativeReport(NativeStatus.FAILED,"protective_stop","native safety stop"))
        self.assertEqual(self.run_case(),Result.SAFE_STOP);self.assertEqual(self.calls,0)
    def test_unknown_report(self):
        self.state=replace(READY,report=NativeReport(NativeStatus.UNKNOWN,None,"unknown result"))
        self.assertEqual(self.run_case(),Result.SAFE_STOP);self.assertEqual(self.calls,0)
    def test_read_failure(self):
        def error():raise TimeoutError("no telemetry")
        result=self.interface.coordinate(TASK,error,lambda l:self.fail("command issued"),self.events.append)
        self.assertEqual(result,Result.SAFE_STOP)
    def test_initial_denial_cannot_be_replaced(self):
        samples=iter((replace(READY,system_motion_permitted=False),READY))
        r=self.interface.coordinate(TASK,lambda:next(samples),lambda l:self.fail("command issued"),self.events.append)
        self.assertEqual(r,Result.SAFE_STOP)
    def test_lost_permission_stays_revoked(self):
        def recovery(lease):
            lease.require()
            self.state=replace(READY,components=(BASE,replace(ARM,motion_permitted=False)))
            self.assertFalse(lease.may_execute())
            self.state=READY
            self.assertFalse(lease.may_execute())
            return "SAFE_STOP"
        r=self.interface.coordinate(TASK,lambda:self.state,recovery,self.events.append)
        self.assertEqual(r,Result.SAFE_STOP)
        self.assertEqual(self.run_case(),Result.SAFE_STOP);self.assertEqual(self.calls,0)
    def test_native_restarts(self):
        def recovery(lease):
            lease.require()
            self.state=replace(READY,report=NativeReport(NativeStatus.ACTIVE,None,"restarted"))
            self.assertFalse(lease.may_execute())
            return "SAFE_STOP"
        self.assertEqual(self.interface.coordinate(TASK,lambda:self.state,recovery,self.events.append),Result.SAFE_STOP)
    def test_stale_initial_report(self):
        samples=iter((READY,replace(READY,report=NativeReport(NativeStatus.ACTIVE,None,"new task status"))))
        r=self.interface.coordinate(TASK,lambda:next(samples),lambda l:self.fail("command issued"),self.events.append)
        self.assertEqual(r,Result.SAFE_STOP)
    def test_actual_symbolic_planner_sim_adapter(self):
        r=Robot(fail=True);r.backend=SimpleNamespace(servo=None);r.initial_failure="grasp";r.episode="e";r.cid=3
        logs=[]
        def score(s,a,root):
            p={"RETRY_GRASP":.95,"RETRY_GRASP_HIGH":.65}.get(a.name,.9)
            return dict(p=p,prior_p=p,memory_weight=0.,source="empirical_local" if root else "synthetic_prior",measured_root=root)
        with tempfile.TemporaryDirectory() as t,patch("builtins.print"):
            result=coordinated_recovery(run_recovery,CoordinationInterface(("iam_sim",)),Path(t),
                r,lambda s,b:rank_plans(s,b,score),Memory(),Memory(),
                lambda e:logs.append({"episode":"e","cell":3,**e}),lambda x:None)
            out=[{"episode":"e","cell":3,"initial_failure":"grasp","result":result,"steps":len(r.rows)}]
            self.assertEqual(result,"SUCCESS")
            self.assertGreater(audit_dynamic(logs,r.rows,out)[0]["REPLAN"],0)
            ev=read(Path(t)/"coordinator_v11b.jsonl")
            self.assertEqual(audit_handoff(ev,out)["RESUME_MISSION"],1)
    def test_sim_native_servo_busy(self):
        r=Robot();r.backend=SimpleNamespace(servo=lambda:None);r.initial_failure="motion";r.episode="e";r.cid=3
        with tempfile.TemporaryDirectory() as t,patch("builtins.print"):
            result=coordinated_recovery(lambda *a:self.fail("native servo active"),CoordinationInterface(("iam_sim",)),Path(t),r,None,None,None,None)
            self.assertEqual(result,"SAFE_STOP");self.assertFalse(r.rows)

if __name__=="__main__":unittest.main(verbosity=2)
