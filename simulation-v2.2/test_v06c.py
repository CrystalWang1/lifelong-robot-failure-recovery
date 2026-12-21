"""Tests against existing CARP State/Skill/Planner API, without moving a robot."""
import unittest,json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from carp import State,Skill,BY_NAME,Memory,Planner
from carp_v06c_policy import GraspRanker,recover_measured,GRASPS

HERE=Path(__file__).resolve().parent

class Robot:
    def __init__(self,fail_first=False,unsafe=False):
        self.state=State(safe=not unsafe); self.cid=3; self.episode="test"
        self.moves=[]; self.rejected=set(); self.stopped=False; self.fail_first=fail_first; self.ok=False
    def observe(self): return self.state
    def available_skills(self):
        skills=[Skill("REACQUIRE_OBJECT",{},{"visible":True,"reachable":True},1),BY_NAME["REPLAN_ARM"]]
        base=BY_NAME["RETRY_GRASP"]
        skills.extend(Skill(n,base.pre,base.effects,1+i*.6) for i,n in enumerate(GRASPS))
        return [a for a in skills if a.name not in self.rejected]
    def execute(self,a):
        assert self.state.safe and a.feasible(self.state) and a in self.available_skills()
        self.moves.append(a.name)
        if a.name in GRASPS and self.fail_first:
            self.fail_first=False; self.rejected.add(a.name); self.state=State(); self.ok=False
        else:
            self.state=a.predict(self.state); self.ok=True
    def verify(self,before,a,after): return self.ok and after.safe
    def goal(self,s): return s.safe and s.grasped
    def safe_stop(self): self.stopped=True

class SymbolicPlanner(Planner):
    def __init__(self): super().__init__(None,Memory())
    def score(self,s,a): return 1.0

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ranker=GraspRanker(HERE/"models_v06b",HERE/"grasp_support_v06c.json")
        cls.obs={k:(v[0]+v[1])/2 for k,v in cls.ranker.support["actions"]["RETRY_GRASP_HIGH"]["ranges"].items() if not k.startswith("state_")}
    def run_robot(self,robot,ranker,max_plans=6):
        events=[]; scores=[]
        result=recover_measured(robot,SymbolicPlanner(),ranker,lambda r:self.obs,scores.append,max_plans=max_plans,log=events.append)
        return result,events,scores
    def test_real_frozen_model_probabilities(self):
        robot=Robot(); robot.state=State(visible=True,reachable=True,trajectory=True)
        g=[a for a in robot.available_skills() if a.name in GRASPS]
        s=dict(self.obs,state_reachable=True,state_trajectory=True,state_visible=True)
        _,record=self.ranker.rank(g[0],g,s)
        self.assertEqual(record["status"],"scored")
        self.assertTrue(all(0<=r["p_success"]<=1 for r in record["candidates"]))
    def test_chooses_alternative_only_at_real_checkpoint(self):
        robot=Robot()
        def choose(current,candidates,obs):
            self.assertTrue(all(obs[k] for k in ("state_reachable","state_trajectory","state_visible")))
            self.assertEqual(robot.moves[:2],["REACQUIRE_OBJECT","REPLAN_ARM"])
            choice=next(a for a in candidates if a.name=="RETRY_GRASP_HIGH")
            return choice,{"before":current.name,"selected":choice.name,"status":"scored"}
        r=SimpleNamespace(rank=choose)
        result,events,scores=self.run_robot(robot,r)
        self.assertEqual(result,"SUCCESS")
        self.assertEqual(robot.moves,["REACQUIRE_OBJECT","REPLAN_ARM","RETRY_GRASP_HIGH"])
        self.assertEqual(len(scores),1); self.assertTrue(any(e.startswith("REPLAN:") for e in events))
    def test_failure_replans_excluding_failed_action(self):
        robot=Robot(fail_first=True)
        def choose(current,candidates,obs):
            self.assertNotIn("RETRY_GRASP_HIGH", [a.name for a in candidates]) if robot.rejected else None
            choice=candidates[-2] if not robot.rejected else candidates[-1]
            return choice,{"before":current.name,"selected":choice.name,"status":"scored"}
        result,events,scores=self.run_robot(robot,SimpleNamespace(rank=choose))
        self.assertEqual(result,"SUCCESS")
        self.assertEqual(robot.moves.count("RETRY_GRASP_HIGH"),1)
        self.assertIn("RETRY_GRASP_HIGHER",robot.moves)
    def test_missing_observation_abstains(self):
        robot=Robot(); robot.state=State(visible=True,reachable=True,trajectory=True)
        g=[a for a in robot.available_skills() if a.name in GRASPS]
        choice,record=self.ranker.rank(g[0],g,{"dock_error_m":99})
        self.assertEqual(choice,g[0]); self.assertEqual(record["status"],"abstain")
    def test_model_exception_fallback(self):
        result,events,scores=self.run_robot(Robot(),SimpleNamespace(rank=Mock(side_effect=ValueError("test"))))
        self.assertEqual(result,"SUCCESS"); self.assertEqual(scores[0]["status"],"abstain")
    def test_unsafe_state_stops(self):
        robot=Robot(unsafe=True); ranker=Mock()
        result,_,_=self.run_robot(robot,ranker)
        self.assertEqual(result,"SAFE_STOP"); self.assertTrue(robot.stopped); self.assertEqual(robot.moves,[]); ranker.rank.assert_not_called()
    def test_plan_budget_keeps_valid_suffix(self):
        robot=Robot()
        def choose(current,candidates,obs):
            return candidates[-1],{"before":current.name,"selected":candidates[-1].name,"status":"scored"}
        result,_,scores=self.run_robot(robot,SimpleNamespace(rank=choose),max_plans=1)
        self.assertEqual(result,"SUCCESS"); self.assertEqual(robot.moves[-1],"RETRY_GRASP")
        self.assertEqual(scores[0]["reason"],"plan budget exhausted")
if __name__=="__main__": unittest.main(verbosity=2)
