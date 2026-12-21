import unittest,tempfile
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
from carp import State,Skill
from carp_v09a_registry import CATALOG,bind
from carp_v09b_planner import rank_plans,run_recovery
from iam_carp_v09b import make_unified_adapter,make_scorer
from carp_v08b_memory import StrategyMemory

def offer(name):
    c=CATALOG[name];return Skill(name,dict(c.preconditions),dict(c.legacy_effects),c.cost)
def scores(s,skill,root):
    p={"RETRY_GRASP":.95,"RETRY_GRASP_HIGH":.70}.get(skill.name,.9)
    return {"p":p,"source":"test","measured_root":root}
class FakeRobot:
    def __init__(self,fail_first=False,unsafe=False):
        self.state=State();self.fail_first=fail_first;self.unsafe=unsafe;self.failed=False;self.stopped=False
    def observe(self):return self.state
    def available_skills(self):
        names=["REACQUIRE_OBJECT","REPLAN_ARM","RETRY_GRASP","RETRY_GRASP_HIGH"]
        if self.failed:names.remove("RETRY_GRASP")
        return [offer(n) for n in names]
    def execute(self,a):
        if self.unsafe:self.state=replace(self.state,safe=False);self.ok=False;return
        if self.fail_first and not self.failed and a.name=="RETRY_GRASP":
            self.failed=True;self.ok=False
            self.state=replace(self.state,visible=False,reachable=False,trajectory=False)
        else:
            self.ok=True
            self.state=replace(self.state,**dict(CATALOG[a.name].success_effects))
    def verify(self,*a):return self.ok
    def goal(self,s):return s.safe and s.grasped
    def safe_stop(self):self.stopped=True
class Memo:
    def __init__(self):self.records=[]
    def prepare(self,s,a):return a.name
    def retain(self,*a):self.records.append(a)

class Tests(unittest.TestCase):
    def test_rank_not_cost_only(self):
        s=State(visible=True,reachable=True,trajectory=True)
        paths=rank_plans(s,bind([offer("RETRY_GRASP"),offer("RETRY_GRASP_HIGH")]),
            lambda s,a,root:{"p":.95 if a.name=="RETRY_GRASP_HIGH" else .05})
        self.assertEqual(paths[0]["actions"],["RETRY_GRASP_HIGH"])
    def test_compose_full_library(self):
        names=["REDOCK_BASE","REACQUIRE_BURST","REPLAN_ARM","RETRY_GRASP_YAW_ALIGNED"]
        paths=rank_plans(State(),bind([offer(n) for n in names]),scores)
        self.assertTrue(any(p["actions"]==names for p in paths))
        self.assertTrue(all(len(p["actions"])<=5 for p in paths))
    def test_no_plan_or_unsafe(self):
        self.assertEqual(rank_plans(State(),bind([offer("RETRY_GRASP")]),scores),[])
        self.assertEqual(rank_plans(State(safe=False),bind([offer("REACQUIRE_OBJECT")]),scores),[])
    def test_receding_horizon_keep(self):
        r=FakeRobot();a=[];m=Memo()
        result=run_recovery(r,lambda s,b:rank_plans(s,b,scores),m,Memo(),a.append,lambda x:None)
        self.assertEqual(result,"SUCCESS")
        self.assertEqual([x["mode"] for x in a if x["kind"]=="plan"],["PLAN","KEEP","KEEP"])
        self.assertEqual(len(m.records),3)
    def test_failed_action_replan(self):
        r=FakeRobot(fail_first=True);a=[];m=Memo()
        result=run_recovery(r,lambda s,b:rank_plans(s,b,scores),m,Memo(),a.append,lambda x:None)
        self.assertEqual(result,"SUCCESS");self.assertIn(("RETRY_GRASP",False),m.records)
        self.assertIn(("RETRY_GRASP_HIGH",True),m.records)
        self.assertTrue(any(x.get("mode")=="REPLAN" for x in a))
    def test_safe_stop(self):
        r=FakeRobot(unsafe=True);a=[];m=Memo()
        self.assertEqual(run_recovery(r,lambda s,b:rank_plans(s,b,scores),m,Memo(),a.append,lambda x:None),"SAFE_STOP")
        self.assertTrue(r.stopped);self.assertEqual(m.records,[])
    def test_limits(self):
        r=FakeRobot();a=[]
        self.assertEqual(run_recovery(r,lambda s,b:rank_plans(s,b,scores),Memo(),Memo(),a.append,lambda x:None,max_steps=1),"SAFE_STOP")
        self.assertTrue(r.stopped)
    def test_real_unified_offers(self):
        C=make_unified_adapter(None,lambda x:None,lambda r:{})
        r=C.__new__(C);r.ctrl=SimpleNamespace(held=None);r.observe=lambda:State()
        r.target=None;r.redocked=False;r.failures={};r.cid=3;r.used_interventions=set()
        self.assertEqual({a.name for a in r.available_skills()},set(CATALOG))
        r.used_interventions={"REDOCK_BASE","REACQUIRE_BURST"};r.failures={"REPLAN_ARM":1}
        names={a.name for a in r.available_skills()}
        self.assertNotIn("REDOCK_BASE",names);self.assertNotIn("REACQUIRE_BURST",names)
        r.used_interventions=set();r.cid=1;r.failures={}
        self.assertNotIn("RETRY_GRASP_YAW_ALIGNED",{a.name for a in r.available_skills()})
    def test_empirical_only_measured(self):
        calls=[]
        class Model:
            def support(self,row,kind):calls.append(row);return True,""
            def local_estimate(self,rows):return [.77]
            def predict_proba(self,x):
                import numpy as np
                return np.array([[.4,.6]])
        state=State();r=SimpleNamespace(cid=3,v09_models=Model())
        class E:
            family="test"
            def observe(self,s):return {"state_visible":False}
            store=SimpleNamespace(estimate=lambda *a:{"p":a[-2],"weight":0.})
        fn=make_scorer(r,SimpleNamespace(model=Model()),E(),state)
        from carp_v09a_registry import state_flags
        normal,burst=bind([offer("REACQUIRE_OBJECT"),offer("REACQUIRE_BURST")])
        self.assertEqual(fn(state_flags(state),normal,True)["source"],"empirical_local")
        self.assertEqual(fn(state_flags(state),normal,False)["source"],"synthetic_prior")
        self.assertEqual(fn(state_flags(state),burst,True)["source"],"synthetic_prior")
        self.assertEqual(len(calls),1)
    def test_action_memory_scope(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"local.json";scope={"version":"0.9B-action"}
            m=StrategyMemory(p,scope)
            obs={"initial_failure":"grasp","state_visible":False,**{k:0. for k in ("dock_error_m","dock_yaw_error_rad","grasp_yaw_error_rad","object_displacement_norm")}}
            r={"family":"yaw","strategy":"REACQUIRE_BURST@sequential9","observation":obs,"success":1,"seconds":1.}
            m.retain([r]*101)
            m=StrategyMemory(p,scope)
            self.assertEqual(len(m.records),100)
            self.assertGreater(m.estimate("yaw",r["strategy"],obs,.5,0)["p"],.5)
            self.assertEqual(m.estimate("yaw","REACQUIRE_BURST@original",obs,.5,0)["p"],.5)
            self.assertEqual(len(StrategyMemory(p,scope,False).records),0)
if __name__=="__main__":unittest.main(verbosity=2)
