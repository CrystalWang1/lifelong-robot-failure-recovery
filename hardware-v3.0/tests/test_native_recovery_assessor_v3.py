import copy
import json
import tempfile
import unittest
from pathlib import Path
from recovery.native_recovery_assessor_v3 import load_profile, ObserverState, aggregate, DEFAULT_CONFIG


class AssessorTests(unittest.TestCase):
    def setUp(self):
        _, self.p = load_profile()
        self.a, self.b = self.p["actions"]
        self.g = dict(healthy=True, actions={n: dict(state="present", identity=[n, "gid"]) for n in (self.a, self.b)},
                      bt_identity=["/bt_navigator", "gid"], unconfigured_navigation=[])
        self.s = ObserverState(self.p)

    def stable(self):
        for i in range(6):
            self.s.update_graph(self.g, i)
        self.assertTrue(self.s.stable)

    def active(self, n, now=5):
        self.s.status_update(n, [("a", 2)], now, self.s.epoch)
        self.s.feedback_update(n, "a", 0, now, self.s.epoch)

    def empty(self, n, now=5):
        self.s.status_update(n, [], now, self.s.epoch)

    def result(self, now=5):
        return self.s.assess(now)

    def test_stability_requires_time(self):
        for i in range(10):
            self.s.update_graph(self.g, i/10)
        self.assertFalse(self.s.stable)

    def test_stability_requires_samples(self):
        self.p["max_graph_gap_sec"] = 10
        self.s.update_graph(self.g, 0)
        self.s.update_graph(self.g, 5)
        self.assertFalse(self.s.stable)

    def test_two_absent(self):
        for info in self.g["actions"].values():
            info.update(state="absent", identity=None)
        self.stable()
        self.assertEqual(self.result()["navigation_status"], "NATIVE_INACTIVE")

    def test_one_exec_one_empty(self):
        self.stable()
        self.active(self.a)
        self.empty(self.b)
        self.assertEqual(self.result()["navigation_status"], "NATIVE_EXECUTING")

    def test_both_active(self):
        self.stable()
        self.active(self.a)
        self.active(self.b)
        self.assertEqual(self.result()["navigation_status"], "NATIVE_UNKNOWN")

    def test_one_active_other_unknown(self):
        self.stable()
        self.active(self.a)
        self.assertEqual(self.result()["navigation_status"], "NATIVE_UNKNOWN")

    def test_other_stale_blocks_terminal(self):
        self.stable()
        self.active(self.a)
        self.active(self.b)
        self.s.update_graph(self.g, 6)
        self.s.update_graph(self.g, 7)
        self.s.update_graph(self.g, 8)
        self.s.status_update(self.a, [("a", 6)], 8, self.s.epoch)
        self.assertEqual(self.result(8)["navigation_status"], "NATIVE_UNKNOWN")

    def test_terminal_with_other_absent(self):
        self.g["actions"][self.b].update(state="absent", identity=None)
        self.stable()
        self.active(self.a)
        self.s.status_update(self.a, [("a", 6)], 5.5, self.s.epoch)
        r = self.result(5.5)
        self.assertEqual(r["navigation_status"], "NATIVE_UNSUCCESSFUL")
        for key in ("native_failure_confirmed", "native_recovery_confirmed", "intervention_authorized",
                    "physical_motion_enabled", "motion_commands", "autonomous_execution", "recovery_eligibility_review"):
            self.assertFalse(r[key])

    def test_conflicting_terminals(self):
        self.assertEqual(aggregate({"a":{"state":"NATIVE_CANCELED"},"b":{"state":"NATIVE_TASK_SUCCEEDED"}}), "NATIVE_UNKNOWN")

    def test_gap_invalidates_even_same_gid(self):
        self.stable()
        self.active(self.a)
        old = self.s.epoch
        self.s.update_graph(self.g, 8)
        self.assertGreater(self.s.epoch, old)
        self.assertIsNone(self.s.trackers[self.a].goal)
        self.assertEqual(self.result(8)["navigation_status"], "NATIVE_UNKNOWN")

    def test_stale_graph_without_poll(self):
        self.stable()
        self.assertFalse(self.result(8)["graph_stable"])

    def test_graph_restart(self):
        self.stable()
        self.active(self.a)
        self.g["actions"][self.a]["identity"] = ["new"]
        self.s.update_graph(self.g, 6)
        self.assertIsNone(self.s.trackers[self.a].goal)
        self.assertFalse(self.s.stable)

    def test_unhealthy_resets(self):
        self.stable()
        self.active(self.a)
        self.g["healthy"] = False
        self.s.update_graph(self.g, 6)
        self.assertIsNone(self.s.trackers[self.a].identity)
        self.assertFalse(self.s.stable)

    def test_old_epoch_callback_ignored(self):
        self.stable()
        old = self.s.epoch
        self.s.update_graph(self.g, 8)
        for i in range(9,14):
            self.s.update_graph(self.g,i)
        self.s.status_update(self.a,[("a",2)],13,old)
        self.assertIsNone(self.s.trackers[self.a].goal)

    def test_unconfigured_navigation(self):
        self.g["unconfigured_navigation"] = ["/other/navigate_to_pose"]
        self.stable()
        self.active(self.a)
        self.empty(self.b)
        self.assertEqual(self.result()["navigation_status"], "NATIVE_UNKNOWN")

    def test_bt_is_unattributed(self):
        self.stable()
        self.s.bt_update([{"node_name":"RecoveryNode","current_status":"RUNNING"}],5,self.s.epoch)
        r=self.result()
        self.assertEqual(r["behavior_tree_evidence"]["goal_attribution"],"unavailable")
        self.assertFalse(r["native_recovery_confirmed"])
        self.assertEqual(r["navigation_status"],"NATIVE_UNKNOWN")

    def test_bt_expires(self):
        self.stable()
        self.s.bt_update([{}],5,self.s.epoch)
        self.s.update_graph(self.g,6)
        self.s.update_graph(self.g,7)
        self.assertIsNone(self.result(7.1)["behavior_tree_evidence"])

    def test_bt_missing_identity(self):
        self.g["bt_identity"]=None
        self.stable()
        self.s.bt_update([{}],5,self.s.epoch)
        self.assertIsNone(self.result()["behavior_tree_evidence"])

    def test_custom_profile(self):
        raw=json.loads(DEFAULT_CONFIG.read_text())
        p=copy.deepcopy(self.p)
        p["required_nodes"]=["/custom/controller"]
        raw["profiles"]["custom"]=p
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"p.json"
            path.write_text(json.dumps(raw))
            self.assertEqual(load_profile(path,"custom")[1]["required_nodes"],["/custom/controller"])

    def test_invalid_threshold(self):
        raw=json.loads(DEFAULT_CONFIG.read_text())
        raw["profiles"]["mentorpi_m1"]["stable_seconds"]=float("nan")
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"p.json"
            path.write_text(json.dumps(raw))
            with self.assertRaises(ValueError):
                load_profile(path)
