"""Unit and integration-interface tests. No actual robot/simulator motion."""
import argparse,sys,unittest,math,json,tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
import pandas as pd
from carp import State,Skill,Memory,Planner,MockRobot,BY_NAME
from carp_v07b_model import FrozenRecoveryModels,STRATEGY_PAIRS,FIELDS
from carp_v07c_policy import decide,recover_checkpoint,observation
from iam_carp_v07c import make_checkpoint_adapter
import test_v07a
from summarize_v07c import same_decision,load_v07c
HERE=Path(__file__).resolve().parent

class FakeModels:
    def __init__(self,loss=-5,abstain=False):
        self.loss=loss;self.abstain=abstain
    def sequence_estimate(self,kind,obs,penalty):
        if self.abstain:return {"status":"abstain","reason":"out of range"}
        return {"status":"scored","candidates":[{"strategy":name,"illustrative_expected_loss":v} for name,v in zip(STRATEGY_PAIRS[kind],(10.,10.+self.loss))]}
    def paired_advantage(self,*a):
        return {"status":"abstain","reason":"out of range"} if self.abstain else {"status":"scored","alternative_minus_legacy_illustrative_loss":self.loss}
    def support(self,*a):return True,""
    def local_estimate(self,*a):return [.7]

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models=FrozenRecoveryModels(HERE/"models_v07b")
        cls.real=pd.read_csv(HERE/"models_v07b"/"sequence_oof.csv")
    def test_real_model_predictions(self):
        for family in ("yaw","dock","perception"):
            r=self.real[self.real.family.eq(family)].iloc[0].to_dict()
            d=decide(self.models,family,"paired_ml",r)
            self.assertEqual(d["paired_scores"]["status"],"scored")
            self.assertEqual(d["sequence_scores"]["status"],"scored")
            self.assertEqual(d["selected_alternative"],d["paired_recommends_alternative"])
    def test_fixed_policies_and_ml(self):
        for p,expected in (("legacy",False),("expanded",True),("geometry",True),("paired_ml",False),("sequence_ml",False)):
            self.assertEqual(decide(FakeModels(5),"perception",p,{})["selected_alternative"],expected)
    def test_abstention_fallback(self):
        d=decide(FakeModels(abstain=True),"dock","paired_ml",{})
        self.assertTrue(d["fallback_expanded"] and d["selected_alternative"])
        self.assertFalse(decide(FakeModels(abstain=True),"dock","legacy",{})["selected_alternative"])
    def test_inference_error_fallback(self):
        m=FakeModels();m.paired_advantage=Mock(side_effect=RuntimeError("bad inference"))
        d=decide(m,"yaw","paired_ml",{})
        self.assertEqual(d["paired_scores"]["status"],"error")
        self.assertTrue(d["fallback_expanded"])
    def test_unavailable_alternative(self):
        d=decide(FakeModels(),"dock","paired_ml",{},False)
        self.assertFalse(d["selected_alternative"])
    def test_geometry_threshold(self):
        for error,expected in ((14,False),(15,True),(22,True)):
            d=decide(FakeModels(),"yaw","geometry",{"grasp_yaw_error_rad":math.radians(error)})
            self.assertEqual(d["selected_alternative"],expected)
    def adapter(self,family,policy,loss=-5):
        old=test_v07a.Tests();r,_=old.robot({"yaw":"yaw","dock":"redock","perception":"burst"}[family])
        choices=[];local=[];interventions=[]
        g=self.real[self.real.family.eq(family)].iloc[0].to_dict()
        cls=make_checkpoint_adapter(family,policy,FakeModels(loss),choices.append,local.append,interventions.append,lambda x:g)
        r.__class__=cls;r.choice=None;r.choice_revision=0;r.initial_failure="grasp";r.episode="abc";r.step=0
        return r,choices,local,interventions
    def test_yaw_waits_for_real_grasp_ready(self):
        import numpy as np
        r,choices,_,_=self.adapter("yaw","paired_ml")
        names=[a.name for a in r.available_skills()]
        self.assertIn("RETRY_GRASP",names);self.assertEqual(choices,[])
        r.target=np.array([.6,0,.684]);r.ik_ok=True;r.step=2
        names=[a.name for a in r.available_skills()]
        self.assertIn("RETRY_GRASP_YAW_ALIGNED",names);self.assertNotIn("RETRY_GRASP",names)
        self.assertEqual(len(choices),1);self.assertEqual(choices[0]["step_before"],2)
        r.available_skills();self.assertEqual(len(choices),1)
    def test_burst_executes_original_verified_skill(self):
        r,choices,local,interventions=self.adapter("perception","paired_ml")
        a=next(a for a in r.available_skills() if a.name=="REACQUIRE_BURST")
        r.step=1;r.execute(a)
        self.assertTrue(r.observe().visible);self.assertTrue(interventions[0]["verified"])
        self.assertEqual(local[0]["step"],1);self.assertEqual(local[0]["action"],a.name)
        self.assertNotIn(a.name,[a.name for a in r.available_skills()])
        self.assertEqual(len(choices),1)
    def test_dock_branch_first(self):
        for loss,action in ((-5,"REDOCK_BASE"),(5,"REACQUIRE_OBJECT")):
            r,choices,_,_=self.adapter("dock","paired_ml",loss)
            s=r.observe();skills=r.available_skills()
            self.assertEqual(choices[0]["expected_first_action"],action)
            self.assertTrue(any(a.name==action and a.feasible(s) for a in skills))
    def test_other_cell_and_unsafe_not_scored(self):
        r,choices,_,_=self.adapter("dock","paired_ml")
        r.cid=1;r.available_skills();self.assertEqual(choices,[])
        r.cid=3;r.stopped=True;r.available_skills();self.assertEqual(choices,[])
    def test_checkpoint_forces_fresh_plan_for_all_arms(self):
        a=Skill("prepare",{},{"visible":True},1)
        b=Skill("finish",{"visible":True},{"grasped":True},1)
        class Robot(MockRobot):
            choice_revision=0
            def available_skills(self):
                if self.state.visible:self.choice_revision=1
                return [a,b]
        robot=Robot(State(),script=[True,True]);robot.allowed=[a,b]
        class P(Planner):
            def score(self,*args):return 1.
        planner=P(None,Memory());logs=[]
        self.assertEqual(recover_checkpoint(robot,planner,log=logs.append),"SUCCESS")
        self.assertTrue(any(x=="REPLAN: finish" for x in logs))
        self.assertEqual(len(planner.memory.records),2)
    def test_step_bound_and_safe_stop(self):
        r=MockRobot(State(),script=[False]*8)
        class P(Planner):
            def score(self,*args):return 1.
        self.assertEqual(recover_checkpoint(r,P(None,Memory()),max_steps=2,log=lambda x:None),"SAFE_STOP")
        self.assertTrue(r.stopped)
    def test_checkpoint_match_checks_state_and_joints(self):
        row=self.real.iloc[0].to_dict()
        d={"observation":row,"arm_q":[0]*6}
        self.assertTrue(same_decision(d,d))
        self.assertFalse(same_decision(d,{"observation":row,"arm_q":[1]*6}))

    def test_summary_joins_outcome_and_detects_bad_snapshot(self):
        # Synthetic log fixture checks the analysis code only, not robot performance.
        row=self.real[self.real.family.eq("perception")].iloc[0].to_dict()
        obs={"initial_failure":row["initial_failure"],**{k:float(row[k]) for k in FIELDS}}
        d=decide(FakeModels(),"perception","paired_ml",obs)
        decision={**d,"family":"perception","episode":"e","cell":3,"step_before":0,"arm_q":[0]*6}
        action={"episode":"e","step":1,"action":"REACQUIRE_BURST","cell":3,"verified":True,"safe_after":True,"injected_action":False,
                "before":{k[6:]:obs[k] for k in FIELDS if k.startswith("state_")},
                "geometry_before":{k:obs[k] for k in FIELDS if not k.startswith("state_")},"sim_seconds":2.0}
        with tempfile.TemporaryDirectory() as folder:
            f=Path(folder)
            def put(name,val):
                (f/name).write_text(json.dumps(val)+"\n",encoding="utf-8")
            put("status.json",{"family":"perception","seed":123,"policy":"paired_ml","exit_code":0})
            put("trials.jsonl",{"metrics":{"seed":123,"success":True,"collisions_total":0,"transfers_ok":1,"transfers_planned":1,"cycle_time_s":40}})
            put("scenes.jsonl",{"seed":123,"scenario":"perception","offsets":[]})
            put("policy.jsonl",{"version":"0.7C","policy":"paired_ml"})
            put("episodes_fixture.jsonl",{"result":"SUCCESS"})
            put("episode_outcomes_v07c.jsonl",{"episode":"e","cell":3,"initial_failure":obs["initial_failure"],"result":"SUCCESS","steps":1})
            put("actions.jsonl",action);put("decisions_v07c.jsonl",decision)
            put("local_scores_v07c.jsonl",{"episode":"e","step":1,"cell":3,"action":"REACQUIRE_BURST","status":"scored","predicted_verified":.8})
            r=load_v07c(f,"perception",123,"paired_ml")
            self.assertTrue(r["valid"],r["reason"]);self.assertEqual(r["executed_as_selected"],1)
            self.assertEqual(r["decision_rows"][0]["observed_loss"],2.0)
            action["geometry_before"]["dock_error_m"]+=.1;put("actions.jsonl",action)
            self.assertFalse(load_v07c(f,"perception",123,"paired_ml")["valid"])

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--iam-root",required=True,type=Path);a=p.parse_args()
    sys.path.insert(0,str(a.iam_root.resolve()))
    unittest.main(argv=["test_v07c"],verbosity=2)
