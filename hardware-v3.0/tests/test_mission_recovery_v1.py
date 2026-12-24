import copy
from pathlib import Path
import tempfile
import unittest
from experiments.mission_recovery_replay import fixture
from experience_memory.mission_recovery_memory_v1 import replay, admit, retrieve
from recovery.mission_recovery_v1 import MissionRecovery, Waypoint

def prefix(n=6, run_id="test"):
    r=fixture(run_id); r["events"]=r["events"][:n]; return r

def view(trace):
    return replay(trace)["final"]

class MissionTests(unittest.TestCase):
    def test_native_has_priority(self):
        self.assertEqual(view(prefix(4))["state"],"NATIVE_EXECUTING")
        self.assertIsNone(view(prefix(4))["skill"])

    def test_native_success_no_recovery(self):
        r=prefix(5)
        r["events"][-1]["args"].update(status=4,missed=[])
        self.assertEqual(view(r)["state"],"NATIVE_SUCCEEDED")
        self.assertIsNone(view(r)["skill"])

    def test_failed_checkpoint(self):
        v=view(prefix(5))
        self.assertEqual(v["native_completed_prefix"],["A","B"])
        self.assertEqual([w["name"] for w in v["remaining_waypoints"]],["C","D"])
        self.assertEqual(v["state"],"ASSESS_DESTINATION")

    def test_blocked_exact_goal(self):
        v=view(prefix())
        self.assertEqual(v["state"],"WAITING_FOR_CLEARANCE")
        self.assertEqual(v["skill"],"WAIT_VERIFY_RESUME")

    def test_reject_unowned_goal(self):
        r=prefix(5); r["events"][-1]["args"]["goal"]="foreign"
        self.assertEqual(view(r)["state"],"HOLD_UNVERIFIED")

    def test_cancel_is_not_failure(self):
        r=prefix(5); r["events"][-1]["args"]["status"]=5
        self.assertEqual(view(r)["state"],"HOLD_UNVERIFIED")

    def test_inconsistent_failed_index(self):
        r=prefix(5); r["events"][-1]["args"]["missed"]=[1]
        self.assertEqual(view(r)["state"],"HOLD_UNVERIFIED")

    def test_multiple_misses(self):
        r=prefix(5); r["events"][-1]["args"]["missed"]=[1,2]
        self.assertEqual(view(r)["state"],"HOLD_UNVERIFIED")

    def test_stop_on_failure_must_be_known(self):
        r=prefix(1); r["events"][0]["args"]["stop_on_failure"]=False
        with self.assertRaises(ValueError): view(r)

    def test_graph_change_terminal_hold(self):
        r=prefix(); r["events"][-1]["args"]["epoch"]="changed"
        self.assertEqual(view(r)["state"],"HOLD_UNVERIFIED")

    def test_freshness(self):
        r=prefix(); r["events"][-1]["args"]["observed_at"]=55.
        self.assertEqual(view(r)["reason"],"stale, duplicate or mismatched route evidence")

    def test_unknown_localization(self):
        r=prefix(); r["events"][-1]["args"]["localization_consistent"]=False
        self.assertEqual(view(r)["reason"],"environment or native task state unverified")

    def test_independent_health_required(self):
        for key in ("maps_fresh","scan_fresh","native_idle"):
            r=prefix(10);r["events"][-1]["args"][key]=False
            self.assertEqual(view(r)["state"],"WAITING_FOR_CLEARANCE")

    def test_nonfinite_clearance(self):
        r=prefix();r["events"][-1]["args"]["goal_clearance"]=float("nan")
        with self.assertRaises(ValueError): view(r) # strict trace digest

    def test_clearance_not_endpoint_alone(self):
        r=prefix(10);r["events"][-1]["args"]["goal_clearance"]=.145
        self.assertEqual(view(r)["state"],"WAITING_FOR_CLEARANCE")

    def test_endpoint_not_clearance_alone(self):
        r=prefix(10);r["events"][-1]["args"]["endpoint_error"]=.141
        self.assertEqual(view(r)["state"],"WAITING_FOR_CLEARANCE")

    def test_no_path_not_accepted(self):
        r=prefix(10);r["events"][-1]["args"]["planner_status"]="NO_PATH"
        self.assertEqual(view(r)["state"],"WAITING_FOR_CLEARANCE")

    def test_one_clear_sample_not_enough(self):
        self.assertEqual(view(prefix(8))["state"],"WAITING_FOR_CLEARANCE")

    def test_duplicate_sample(self):
        r=prefix(10);r["events"][-1]["args"]["sample_id"]=r["events"][-2]["args"]["sample_id"]
        self.assertEqual(view(r)["state"],"WAITING_FOR_CLEARANCE")

    def test_sample_gap_resets_window(self):
        r=prefix(10);r["events"][-1]["args"].update(now=64.,observed_at=64.)
        self.assertEqual(view(r)["state"],"WAITING_FOR_CLEARANCE")

    def test_authority_always_disabled(self):
        for v in replay(fixture("test"))["decisions"]:
            for key in ("physical_motion_enabled","intervention_authorized","autonomous_execution",
                        "motion_ready","motion_commands","physical_memory_eligible"):
                self.assertIs(v[key],False)

    def test_review_never_authorizes(self):
        v=view(prefix(10))
        self.assertTrue(v["ready_for_operator_review"])
        self.assertFalse(v["intervention_authorized"])

    def test_expired_review(self):
        r=prefix(10);r["events"].append({"method":"tick","args":{"now":65.}})
        self.assertEqual(view(r)["state"],"WAITING_FOR_CLEARANCE")

    def test_live_cannot_simulate_dispatch(self):
        m=MissionRecovery("live",[Waypoint("a",0,0,0),Waypoint("b",1,0,0)],source="live_adapter")
        with self.assertRaises(ValueError):m.simulated_resume("g","e",0.)

    def test_failed_resume_not_verified(self):
        r=fixture("test");r["events"][-1]["args"]["status"]=6
        self.assertFalse(view(r)["synthetic_verified"])

    def test_missing_verification_not_admissible(self):
        r=fixture("test");r["events"][-1]["args"]["independently_verified_indices"]=[2]
        self.assertFalse(view(r)["synthetic_verified"])

    def test_successful_synthetic_suffix(self):
        v=view(fixture("test"))
        self.assertEqual(v["state"],"SIMULATED_MISSION_COMPLETE")
        self.assertTrue(v["synthetic_verified"])
        self.assertEqual(v["remaining_waypoints"],[])
        self.assertEqual(v["simulated_completed_suffix"],["C","D"])
        self.assertFalse(v["physical_recovery_verified"])

class MemoryTests(unittest.TestCase):
    def test_empty_then_retrieval_from_prefix(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(retrieve(d,prefix()))
            admit(d,fixture("earlier"))
            v=retrieve(d,prefix())
            self.assertEqual(v["source_run"],"earlier")
            self.assertTrue(v["requires_fresh_verification"])

    def test_live_trace_rejected(self):
        r=fixture("test");r["context"]["source"]="live_adapter"
        with tempfile.TemporaryDirectory() as d,self.assertRaises(ValueError):admit(d,r)

    def test_same_trial_not_retrieved(self):
        with tempfile.TemporaryDirectory() as d:
            admit(d,fixture("test"))
            self.assertIsNone(retrieve(d,prefix()))

    def test_different_context_no_match(self):
        with tempfile.TemporaryDirectory() as d:
            admit(d,fixture("earlier"))
            r=prefix();r["context"]["map"]="different"
            self.assertIsNone(retrieve(d,r))

    def test_partial_trace_not_admitted(self):
        with tempfile.TemporaryDirectory() as d,self.assertRaises(ValueError):admit(d,prefix())

    def test_duplicate_not_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            admit(d,fixture("test"))
            p=Path(d)/"test.json";before=p.read_bytes()
            with self.assertRaises(ValueError):admit(d,fixture("test"))
            self.assertEqual(p.read_bytes(),before)

    def test_tampered_memory_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            admit(d,fixture("earlier"))
            p=Path(d)/"earlier.json"
            p.write_text(p.read_text().replace('WAIT_VERIFY_RESUME','FORGED'),encoding="utf-8")
            with self.assertRaises(ValueError):retrieve(d,prefix())


class AdapterTests(unittest.TestCase):
    def make(self):
        from recovery.mission_recovery_adapter_v1 import FollowWaypointsObserver
        from types import SimpleNamespace as NS
        self.NS=NS
        self.t=0.
        self.adapter=FollowWaypointsObserver("live-trial",[Waypoint("A",0,0,0),Waypoint("B",1,0,0)],
                                           clock=lambda:self.t)
        self.handle=NS(accepted=True,goal_id=NS(uuid=list(range(16))))
        return self.adapter

    def test_correlated_actual_result_shape(self):
        a=self.make()
        a.accepted(self.handle,"graph-1",stop_on_failure=True)
        self.t=1.
        a.feedback(self.NS(goal_id=self.handle.goal_id,feedback=self.NS(current_waypoint=1)),"graph-1")
        self.t=2.
        v=a.completed(self.handle,self.NS(status=6,result=self.NS(missed_waypoints=[1])),"graph-1")
        self.assertEqual(v["native_completed_prefix"],["A"])
        self.assertEqual(v["state"],"ASSESS_DESTINATION")
        self.assertFalse(v["physical_motion_enabled"])

    def test_rejected_acceptance(self):
        a=self.make();self.handle.accepted=False
        with self.assertRaises(ValueError):a.accepted(self.handle,"g",stop_on_failure=True)

    def test_unowned_result_handle(self):
        a=self.make();a.accepted(self.handle,"g",stop_on_failure=True)
        with self.assertRaises(ValueError):a.completed(copy.copy(self.handle),None,"g")

    def test_foreign_feedback_uuid(self):
        a=self.make();a.accepted(self.handle,"g",stop_on_failure=True)
        self.t=1.
        v=a.feedback(self.NS(goal_id=self.NS(uuid=[42]*16),feedback=self.NS(current_waypoint=1)),"g")
        self.assertEqual(v["state"],"HOLD_UNVERIFIED")

    def test_invalid_uuid(self):
        a=self.make();self.handle.goal_id.uuid=[0]*16
        with self.assertRaises(ValueError):a.accepted(self.handle,"g",stop_on_failure=True)

    def test_live_adapter_never_admits_memory(self):
        a=self.make();a.accepted(self.handle,"g",stop_on_failure=True)
        self.assertFalse(a.review()["physical_memory_eligible"])

if __name__=="__main__":
    unittest.main()
