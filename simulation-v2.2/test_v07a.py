"""Offline logic tests; real IAM source APIs (no URDF or PyBullet motion required)."""
import argparse,math,sys,unittest
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from unittest.mock import Mock
from carp import State,Skill,Memory
from carp_v07a_skills import median_consensus,yaw_delta,make_adapter,BURST,YAW,REDOCK,legacy_score
import iam_carp_v04 as v4

class Tests(unittest.TestCase):
    def test_consensus_rejects_outlier(self):
        q,n=median_consensus([[.001,0,0],[0,.001,0],[0,0,0],[.20,0,0]])
        self.assertEqual(n,3);self.assertTrue(np.linalg.norm(q)<.005)
    def test_consensus_needs_three(self):
        q,n=median_consensus([[0,0,0],[.002,0,0],[.10,0,0]])
        self.assertIsNone(q);self.assertEqual(n,2)
    def test_empty_consensus(self):
        self.assertIsNone(median_consensus([])[0])
    def test_yaw_correction(self):
        from mission.frames import rotz
        tool=rotz(math.pi/2);cell=rotz(.4)
        self.assertAlmostEqual(yaw_delta(tool,cell),.4)
        corrected=rotz(yaw_delta(tool,cell))@tool
        self.assertAlmostEqual(abs(corrected[:,0]@cell[:,1]),1.)
        self.assertAlmostEqual(yaw_delta(rotz(math.pi/2+math.pi),cell),.4)
    def robot(self,policy,locs=None,wrong=False):
        from mission.frames import rotz,R_to_quat
        cls=make_adapter(policy,lambda row:logs.append(row)); logs=[]
        robot=cls.__new__(cls)
        ctrl=NS(held=None,filter=NS(enabled=True),_carp_guard_pick=False,GRASP_DZ=.02,tool_R_base=rotz(math.pi/2),
                CLEAR_DZ=.12,locator=None,target_map=lambda p:p)
        ctrl.base=NS(T_world_ur5=lambda:np.eye(4))
        ctrl.R_tool_world=lambda:ctrl.tool_R_base
        ctrl.tcp=lambda:np.array([.5,.0,.95]);ctrl.align_point=lambda:np.array([.25,0,.95])
        ctrl.kin=NS(ik_ex=lambda T,q:NS(q=q)); ctrl._acceptable=lambda res:not wrong
        ctrl._hits=lambda q:[]
        ctrl.move=Mock()
        robot.ctrl=ctrl;robot.cid=3;robot.v07_attempted=False;robot.target=None;robot.ik_ok=False;robot.done=False
        robot.stopped=False;robot.redocked=False;robot.floor=0;robot.failures={};robot.last_failure=None
        robot.initial_z=.684;robot.inject=False;robot.injected=False
        backend=NS(t=0.0,is_running=lambda:True,arm_q=lambda:np.zeros(6))
        backend.cell_pose=lambda cid:(np.array([.6,0,.95 if ctrl.held else .684]),R_to_quat(rotz(.3)))
        robot.backend=backend
        ctrl.step=lambda n:setattr(backend,"t",backend.t+n/240)
        monitor=NS(total=0,enabled=True,_active=False,_arm_active=False)
        robot.session=NS(monitor=monitor,backend=backend,ensure_perception=lambda:NS(locate=Mock(side_effect=locs)))
        # persistent mock perception instance across samples
        detector=NS(locate=Mock(side_effect=locs or [[.6,0,.684]]*5));robot.session.ensure_perception=lambda:detector
        robot.original_pick=lambda c,cid:setattr(c,"held",cid)
        return robot,logs
    def test_burst_replaces_acquire_only_until_attempt(self):
        r,logs=self.robot("burst",[[.60,0,.684],[.601,0,.684],[.599,0,.684],[.6,0,.684],[.62,0,.684]])
        skill=next(x for x in r.available_skills() if x.name==BURST)
        r.execute(skill)
        self.assertTrue(r.observe().visible);self.assertTrue(logs[0]["verified"]);self.assertEqual(logs[0]["inliers"],4)
        self.assertNotIn(BURST,[x.name for x in r.available_skills()])
    def test_burst_failed_then_legacy_fallback(self):
        r,logs=self.robot("burst",[LookupError("miss")]*5)
        r.execute(next(x for x in r.available_skills() if x.name==BURST))
        self.assertFalse(logs[0]["verified"]);self.assertFalse(r.observe().visible)
        self.assertIn("REACQUIRE_OBJECT",[x.name for x in r.available_skills()]);self.assertFalse(r.stopped)
    def test_redock_prefix(self):
        r,_=self.robot("redock");s=r.observe();skills=r.available_skills()
        self.assertTrue(next(x for x in skills if x.name==REDOCK).feasible(s))
        acq=next(x for x in skills if x.name=="REACQUIRE_OBJECT")
        self.assertFalse(acq.feasible(s));self.assertTrue(acq.feasible(next(x for x in skills if x.name==REDOCK).predict(s)))
    def test_yaw_endpoint_rejected_without_motion(self):
        r,logs=self.robot("yaw",wrong=True);r.target=np.array([.6,0,.684]);r.ik_ok=True
        old=r.ctrl.tool_R_base.copy();r.execute(next(x for x in r.available_skills() if x.name==YAW))
        self.assertFalse(logs[0]["verified"]);r.ctrl.move.assert_not_called()
        self.assertTrue(np.allclose(r.ctrl.tool_R_base,old));self.assertIn("RETRY_GRASP",[x.name for x in r.available_skills()])
    def test_yaw_verified_pick_keeps_orientation_while_held(self):
        from mission.frames import rotz
        r,logs=self.robot("yaw");r.target=np.array([.6,0,.684]);r.ik_ok=True
        r.execute(next(x for x in r.available_skills() if x.name==YAW))
        self.assertTrue(logs[0]["verified"]);self.assertTrue(r.observe().grasped)
        self.assertTrue(hasattr(r.ctrl,"_v07_saved_orientation"))
        self.assertTrue(np.allclose(r.ctrl.tool_R_base,rotz(.3+math.pi/2)))
    def test_legacy_beam_accepts_expanded_skills(self):
        from xgboost import XGBClassifier
        model=XGBClassifier();model.load_model(str(Path(__file__).with_name("model.json")))
        class Planner(v4.IAMPlanner):
            score=legacy_score
        for policy,expected in (("burst",BURST),("redock",REDOCK),("yaw",YAW)):
            r,_=self.robot(policy)
            planner=Planner(model,Memory())
            plan=planner.generate(r.observe(),r.goal,r.available_skills())
            self.assertTrue(plan and planner.valid(r.observe(),plan,r.goal,r.available_skills()))
            self.assertIn(expected,[a.name for a in plan])
            if policy=="redock":self.assertEqual(plan[0].name,REDOCK)
    def test_unsafe_before_action_stops(self):
        r,logs=self.robot("burst");skill=next(x for x in r.available_skills() if x.name==BURST)
        r.session.monitor.total=1;r.execute(skill)
        self.assertTrue(r.stopped);self.assertFalse(logs[0]["verified"])

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--iam-root",required=True,type=Path);args=p.parse_args()
    sys.path.insert(0,str(args.iam_root.resolve()))
    unittest.main(argv=["test_v07a"],verbosity=2)
