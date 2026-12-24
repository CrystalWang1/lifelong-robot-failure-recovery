import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from dataclasses import replace
from recovery.live_route_evidence_v1 import Grid,Scan,Pose,Plan,RouteEvaluator,dense_path
from recovery.live_recovery_coordinator_v1 import LiveRecoverySession
from recovery.live_mission_verifier_v1 import ContinuationEvidence
from experience_memory.live_mission_memory_v1 import archive_candidate
from recovery.ros_route_observer_v1 import rotate_xyz,GraphGuard
from recovery.mission_recovery_v1 import Waypoint


def grid(t=10.,blocked=None,origin=(0.,0.),angle=0.):
    data=[0]*1600
    if blocked is not None:
        i,j,value=blocked;data[j*40+i]=value
    return Grid(40,40,.05,origin,angle,tuple(data),t,t)


def inputs(t=10.,**kw):
    g=grid(t)
    defaults=dict(now=t,ros_now=t,epoch="epoch",target_index=2,target=(1.2,1.),
                  global_grid=g,local_grid=g,
                  scan=Scan(tuple((.1+j*.04,1.9) for j in range(40)),t,t),
                  pose=Pose((.7,1.),t,t,True),
                  plan=Plan("epoch",2,(1.2,1.),((.7,1.),(1.2,1.)),t,t,"plan"),native_idle=True)
    defaults.update(kw)
    return defaults


class RouteTests(unittest.TestCase):
    def test_clear_route(self):
        e,r=RouteEvaluator().assess(**inputs())
        self.assertEqual(e["planner_status"],"SUCCEEDED")
        self.assertGreaterEqual(e["path_clearance"],.21)

    def test_exact_goal_blocked(self):
        e,r=RouteEvaluator().assess(**inputs(global_grid=grid(blocked=(24,20,254))))
        self.assertEqual(e["goal_clearance"],0.)

    def test_unknown_cell_is_blocked(self):
        e,r=RouteEvaluator().assess(**inputs(local_grid=grid(blocked=(24,20,255))))
        self.assertEqual(e["goal_clearance"],0.)

    def test_inflated_inscribed_cell_excluded(self):
        self.assertEqual(grid(blocked=(24,20,253)).clearance((1.22,1.02)),0.)

    def test_between_vertices_checked(self):
        e,r=RouteEvaluator().assess(**inputs(global_grid=grid(blocked=(18,20,254))))
        self.assertEqual(e["path_clearance"],0.)

    def test_map_edge_excluded(self):
        self.assertAlmostEqual(grid().clearance((.05,1.)),.05)
        self.assertEqual(grid().clearance((-1.,1.)),0.)

    def test_rotated_grid(self):
        g=grid(blocked=(10,20,254),origin=(2.,0.),angle=math.pi/2)
        self.assertAlmostEqual(g.clearance((.975,.525)),0.)

    def test_out_of_local_coverage(self):
        e,r=RouteEvaluator().assess(**inputs(local_grid=grid(origin=(3.,0.))))
        self.assertEqual(e["path_clearance"],0.)

    def test_lidar_obstacle(self):
        scan=Scan(tuple([(1.,1.)]+[(0.,1.9)]*39),10.,10.)
        e,r=RouteEvaluator().assess(**inputs(scan=scan))
        self.assertEqual(e["path_clearance"],0.)

    def test_stale_receipt(self):
        e,r=RouteEvaluator().assess(**inputs(global_grid=replace(grid(),received=7.)))
        self.assertFalse(e["maps_fresh"])

    def test_stale_source_stamp(self):
        e,r=RouteEvaluator().assess(**inputs(scan=Scan(tuple([(0.,1.9)]*40),9.,10.)))
        self.assertFalse(e["scan_fresh"])

    def test_future_stamp(self):
        e,r=RouteEvaluator().assess(**inputs(global_grid=replace(grid(),stamp=11.)))
        self.assertFalse(e["maps_fresh"])

    def test_wrong_target(self):
        p=replace(inputs()["plan"],target_index=1)
        e,r=RouteEvaluator().assess(**inputs(plan=p))
        self.assertEqual(e["planner_status"],"UNKNOWN")

    def test_wrong_epoch(self):
        e,r=RouteEvaluator().assess(**inputs(epoch="new"))
        self.assertEqual(e["planner_status"],"UNKNOWN")

    def test_stale_plan(self):
        p=replace(inputs()["plan"],requested=1.)
        e,r=RouteEvaluator().assess(**inputs(plan=p))
        self.assertEqual(e["planner_status"],"UNKNOWN")

    def test_pose_moved(self):
        e,r=RouteEvaluator().assess(**inputs(pose=Pose((.3,1.),10.,10.,True)))
        self.assertEqual(e["planner_status"],"UNKNOWN")

    def test_endpoint_error_retained(self):
        p=replace(inputs()["plan"],points=((.7,1.),(1.,1.)))
        e,r=RouteEvaluator().assess(**inputs(plan=p))
        self.assertAlmostEqual(e["endpoint_error"],.2)

    def test_unknown_native_idle(self):
        e,r=RouteEvaluator().assess(**inputs(native_idle=None))
        self.assertEqual(e["planner_status"],"UNKNOWN")

    def test_localization_consistency(self):
        e,r=RouteEvaluator().assess(**inputs(pose=Pose((.7,1.),10.,10.,False)))
        self.assertFalse(e["localization_consistent"])

    def test_duplicate_scan(self):
        a=RouteEvaluator();a.assess(**inputs())
        e,r=a.assess(**inputs())
        self.assertFalse(e["scan_fresh"])

    def test_stamp_regression(self):
        a=RouteEvaluator();a.assess(**inputs())
        e,r=a.assess(**inputs(9.9))
        self.assertFalse(e["maps_fresh"])

    def test_cached_plan_rechecked(self):
        a=RouteEvaluator();i=inputs();a.assess(**i)
        e,r=a.assess(**inputs(10.5,plan=i["plan"],local_grid=grid(10.5,(24,20,254))))
        self.assertEqual(e["goal_clearance"],0.)

    def test_path_bound(self):
        with self.assertRaises(ValueError):dense_path([(0.,0.),(100000.,0.)])

    def test_bad_grid(self):
        with self.assertRaises(ValueError):Grid(2,2,.05,(0.,0.),0.,(0,0,0),1.,1.)

    def test_inverted_lidar_quaternion(self):
        q=NS(x=1.,y=0.,z=0.,w=0.)
        self.assertEqual(rotate_xyz(q,(1.,2.,0.)),(1.,-2.,0.))

    def test_unknown_action_status_blocks_idle(self):
        g=GraphGuard.__new__(GraphGuard);g.stable=lambda:True
        g.graph={"actions":{"/follow_waypoints":{"state":"present"},"/spin":{"state":"present"}}}
        g.status={"/follow_waypoints":[6]}
        self.assertFalse(g.logical_idle())
        g.status["/spin"]=[2]
        self.assertFalse(g.logical_idle())
        g.status["/spin"]=[4]
        self.assertTrue(g.logical_idle())


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.d=tempfile.TemporaryDirectory();self.addCleanup(self.d.cleanup)
        self.t=0.
        self.w=[Waypoint("A",.3,1.,0.),Waypoint("B",.5,1.,0.),
                Waypoint("C",1.2,1.,0.),Waypoint("D",1.5,1.,0.)]
        self.gid=NS(uuid=list(range(16)))
        self.response=NS(status=6,result=NS(missed_waypoints=[2]))
        self.ready=True
        self.future=NS(done=lambda:self.ready,result=lambda:self.response)
        self.handle=NS(accepted=True,goal_id=self.gid,get_result_async=lambda:self.future)
    def make(self,condition="E3"):
        s=LiveRecoverySession("test",self.w,Path(self.d.name)/condition,condition=condition,clock=lambda:self.t)
        s.accepted(self.handle,"epoch",stop_on_failure=True,timeout=60.)
        self.t=1.
        for i in range(3):s.feedback(NS(goal_id=self.gid,feedback=NS(current_waypoint=i)),"epoch")
        self.t=7.
        return s
    def test_native_only(self):
        s=self.make("E1");s.poll_native("epoch")
        self.assertEqual(s.review()["decision"],"NATIVE_ONLY_END")
    def test_retry_baseline_full_mission_advisory(self):
        s=self.make("E2");s.poll_native("epoch")
        self.assertEqual(len(s.review()["proposed_waypoints"]),4)
    def test_e4_not_misrepresented(self):
        s=self.make("E4");s.poll_native("epoch")
        self.assertEqual(s.review()["decision"],"HOLD_PHYSICAL_MEMORY_NOT_AVAILABLE")
    def test_graph_loss(self):
        s=self.make();s.poll_native("different")
        self.assertEqual(s.review()["decision"],"HOLD_UNVERIFIED")
    def test_native_success(self):
        s=self.make();self.response.status=4;self.response.result.missed_waypoints=[]
        s.poll_native("epoch")
        self.assertEqual(s.review()["decision"],"NATIVE_COMPLETED")
    def test_native_timeout_is_not_stop(self):
        s=self.make();self.ready=False;self.t=61.
        v=s.poll_native("epoch")
        self.assertFalse(v["terminal_confirmed"]);self.assertFalse(v["physical_stop_confirmed"])
    def test_original_failure_checkpoint(self):
        s=self.make();v=s.poll_native("epoch")
        self.assertEqual(v["native_completed_prefix"],["A","B"])
    def assess(self,s,t,**kw):
        self.t=t
        i=inputs(t,**kw)
        for k in ("now","target","target_index"):i.pop(k)
        return s.route_sample(**i)
    def test_sustained_clearance_and_suffix(self):
        s=self.make();s.poll_native("epoch")
        self.assess(s,8.,global_grid=grid(8.,(24,20,254)))
        for i in range(5):self.assess(s,9.+i*.5)
        v=s.review()
        self.assertEqual(v["decision"],"RESUME_FOR_REVIEW")
        self.assertEqual([w["name"] for w in v["proposed_waypoints"]],["C","D"])
        self.assertFalse(v["intervention_authorized"])
    def test_expired_advisory(self):
        s=self.make();s.poll_native("epoch")
        for i in range(5):self.assess(s,9.+i*.5)
        self.t=14.
        self.assertEqual(s.review()["decision"],"WAITING_FOR_CLEARANCE")
    def test_bad_health_breaks_window(self):
        s=self.make();s.poll_native("epoch")
        for i in range(4):self.assess(s,9.+i*.5)
        self.assess(s,11.,native_idle=False)
        self.assertEqual(s.review()["proposed_waypoints"],[])
    def test_baseline_cannot_assess_recovery(self):
        s=self.make("E1");s.poll_native("epoch")
        with self.assertRaises(ValueError):self.assess(s,8.)
    def test_journal_preserves_unknown_authority(self):
        s=self.make();s.poll_native("epoch");s.review()
        rows=[json.loads(x) for x in (s.output/"journal.jsonl").read_text().splitlines()]
        self.assertFalse(rows[-1]["decision"]["physical_motion_enabled"])


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.w=[dict(name="C",x=1.,y=0.,yaw_deg=0.),dict(name="D",x=2.,y=0.,yaw_deg=0.)]
        self.proposal=dict(condition="E3",decision="RESUME_FOR_REVIEW",proposed_waypoints=self.w,
                           physical_motion_enabled=False,intervention_authorized=False)
        self.h=NS(accepted=True,goal_id=NS(uuid=[5]*16))
    def make(self):
        v=ContinuationEvidence(self.proposal,"original","epoch")
        v.accepted(self.h,self.w,"epoch",10.)
        return v
    def visit(self,v,i,**kw):
        d=dict(source_id="external_observer",observation_id=str(i),goal=v.goal,index=i,x=float(i+1),
               y=0.,yaw_deg=0.,observed_at=11.+i,received_at=11.+i)
        d.update(kw);v.external_visit(**d)
    def test_native_success_alone_not_verified(self):
        v=self.make();r=v.result(self.h,NS(status=4,result=NS(missed_waypoints=[])),"epoch",13.)
        self.assertFalse(r["candidate_complete"])
    def test_wrong_suffix(self):
        v=ContinuationEvidence(self.proposal,"original","epoch")
        with self.assertRaises(ValueError):v.accepted(self.h,self.w[::-1],"epoch",10.)
    def test_wrong_visit(self):
        v=self.make()
        with self.assertRaises(ValueError):self.visit(v,0,x=1.5)
    def test_duplicate_visit(self):
        v=self.make();self.visit(v,0)
        with self.assertRaises(ValueError):self.visit(v,1,observation_id="0")
    def test_stale_visit(self):
        v=self.make()
        with self.assertRaises(ValueError):self.visit(v,0,received_at=20.)
    def test_complete_candidate_no_admission(self):
        v=self.make();self.visit(v,0);self.visit(v,1)
        r=v.result(self.h,NS(status=4,result=NS(missed_waypoints=[])),"epoch",13.)
        self.assertTrue(r["candidate_complete"])
        self.assertFalse(r["physical_memory_eligible"])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"candidate.json";archive_candidate(p,r)
            with self.assertRaises(FileExistsError):archive_candidate(p,r)
    def test_unsuccessful_native_result(self):
        v=self.make();self.visit(v,0);self.visit(v,1)
        r=v.result(self.h,NS(status=6,result=NS(missed_waypoints=[1])),"epoch",13.)
        self.assertFalse(r["candidate_complete"])
    def test_memory_promotion_denied(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):archive_candidate(Path(d)/"x",{"physical_memory_eligible":True})



class ExperimentHookTests(unittest.TestCase):
    def setUp(self):
        from unittest.mock import patch
        from experiments.mission_recovery_experiment import MissionRecoveryExperiment
        self.d=tempfile.TemporaryDirectory();self.addCleanup(self.d.cleanup)
        self.t=0.
        self.w=[Waypoint("A",.3,1.,0.),Waypoint("B",.5,1.,0.),
                Waypoint("C",1.2,1.,0.),Waypoint("D",1.5,1.,0.)]
        self.ros=NS(guard=NS(stable=lambda:True,epoch="epoch"),poll_graph=lambda:"epoch",
                    pending=None,close=lambda:None)
        with patch("experiments.mission_recovery_experiment.RosRouteObserver",return_value=self.ros):
            self.e=MissionRecoveryExperiment(None,"hook",self.w,Path(self.d.name)/"output")
        self.e.session.clock=lambda:self.t
        self.e.session.original.clock=lambda:self.t
        self.e.session.original.observer.clock=lambda:self.t
        self.gid=NS(uuid=list(range(16)))
        self.h=NS(accepted=True,goal_id=self.gid,
            get_result_async=lambda:NS(done=lambda:self.t>=7.,result=lambda:NS(status=6,result=NS(missed_waypoints=[2]))))
    def advance_to_review(self):
        self.e.accepted(self.h,stop_on_failure=True,timeout=60.)
        self.t=1.
        for i in range(3):self.e.feedback(NS(goal_id=self.gid,feedback=NS(current_waypoint=i)))
        self.t=7.;self.e.session.poll_native("epoch")
        for i in range(5):
            self.t=8.+i*.5
            k=inputs(self.t)
            for key in ("now","target","target_index"):k.pop(key)
            self.e.session.route_sample(**k)
    def test_preflight_and_unowned_observation(self):
        self.assertEqual(self.e.preflight(),"epoch")
        self.assertEqual(self.e.poll()["decision"],"WAIT_FOR_OWNED_NATIVE_GOAL")
    def test_external_continuation_hook(self):
        self.advance_to_review()
        response=NS(status=4,result=NS(missed_waypoints=[]))
        h=NS(accepted=True,goal_id=NS(uuid=[4]*16),
             get_result_async=lambda:NS(done=lambda:self.t>=13.,result=lambda:response))
        suffix=self.e.session.review()["proposed_waypoints"]
        gid=self.e.observation_of_continuation(h,suffix,timeout=30.)
        self.t=11.
        for i,w in enumerate(suffix):
            self.t=11.+i
            self.e.external_visit(source_id="external_fixture",observation_id=str(i),goal=gid,index=i,
                 x=w["x"],y=w["y"],yaw_deg=w["yaw_deg"],observed_at=self.t,received_at=self.t)
        self.t=13.
        r=self.e.poll()
        self.assertTrue(r["candidate"]["candidate_complete"])
        self.assertFalse(r["candidate"]["physical_memory_eligible"])
    def test_pending_plan_blocks_continuation_attachment(self):
        self.advance_to_review();self.ros.pending={}
        with self.assertRaises(ValueError):self.e.observation_of_continuation(None,[],timeout=30.)


if __name__=="__main__":unittest.main()
