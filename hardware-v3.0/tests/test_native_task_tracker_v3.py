import unittest
from recovery.native_task_tracker_v3 import Tracker


class TrackerTests(unittest.TestCase):
    def setUp(self):
        self.t = Tracker()
        self.t.reset("identity")

    def active(self, now=0):
        self.t.status_update([("a", 2)], now)
        self.t.feedback_update("a", 0, now)

    def state(self, now):
        return self.t.view(now)["state"]

    def test_active(self):
        self.active()
        self.assertEqual(self.state(1), "NATIVE_EXECUTING")

    def test_long_goal_no_periodic_status(self):
        self.active()
        for i in range(1, 90):
            self.t.feedback_update("a", 0, i)
        self.assertEqual(self.state(89), "NATIVE_EXECUTING")

    def test_stale_feedback(self):
        self.active()
        self.assertEqual(self.state(3), "NATIVE_UNKNOWN")

    def test_accepted_not_executing(self):
        self.t.status_update([("a", 1)], 0)
        self.t.feedback_update("a", 0, 0)
        self.assertEqual(self.state(0), "NATIVE_UNKNOWN")

    def test_historical_terminal(self):
        self.t.status_update([("a", 6)], 0)
        self.assertEqual(self.state(0), "NATIVE_UNKNOWN")

    def test_terminal_repeat_does_not_refresh(self):
        self.active()
        self.t.status_update([("a", 6)], 1)
        self.assertEqual(self.state(1), "NATIVE_UNSUCCESSFUL")
        self.t.status_update([("a", 6)], 2.9)
        self.assertEqual(self.t.view(3.1)["terminal_received_sec"], 1)
        self.assertEqual(self.state(3.1), "NATIVE_UNKNOWN")

    def test_success(self):
        self.active()
        self.t.status_update([("a", 4)], 1)
        self.assertEqual(self.state(1), "NATIVE_TASK_SUCCEEDED")

    def test_cancel(self):
        self.active()
        self.t.status_update([("a", 3)], 1)
        self.assertEqual(self.state(1), "NATIVE_CANCELING")
        self.t.status_update([("a", 5)], 2)
        self.assertEqual(self.state(2), "NATIVE_CANCELED")

    def test_cancel_to_success_conflict(self):
        self.active()
        self.t.status_update([("a", 3)], 1)
        self.t.status_update([("a", 4)], 2)
        self.assertEqual(self.state(2), "NATIVE_UNKNOWN")

    def test_multiple_goal_conflict(self):
        self.active()
        self.t.status_update([("a", 2), ("b", 2)], 1)
        self.assertEqual(self.state(1), "NATIVE_UNKNOWN")

    def test_duplicate_goal(self):
        self.t.status_update([("a", 2), ("a", 2)], 0)
        self.assertIsNotNone(self.t.conflict)

    def test_active_disappears(self):
        self.active()
        self.t.status_update([], 1)
        self.assertEqual(self.state(1), "NATIVE_UNKNOWN")

    def test_terminal_removed_does_not_refresh(self):
        self.active()
        self.t.status_update([("a", 4)], 1)
        self.t.status_update([], 2)
        self.assertEqual(self.t.view(2)["terminal_received_sec"], 1)

    def test_status_regression(self):
        self.active()
        self.t.status_update([("a", 1)], 1)
        self.assertIsNotNone(self.t.conflict)

    def test_terminal_changed(self):
        self.active()
        self.t.status_update([("a", 4)], 1)
        self.t.status_update([("a", 6)], 2)
        self.assertIsNotNone(self.t.conflict)

    def test_terminal_reappearance(self):
        self.t.status_update([("a", 4)], 0)
        self.t.status_update([("a", 2)], 1)
        self.assertIsNotNone(self.t.conflict)

    def test_new_goal_after_terminal(self):
        self.active()
        self.t.status_update([("a", 4), ("b", 2)], 1)
        self.t.feedback_update("b", 0, 1)
        self.assertEqual(self.state(1), "NATIVE_EXECUTING")
        self.assertIsNone(self.t.terminal_at)

    def test_wrong_uuid_feedback(self):
        self.t.status_update([("a", 2)], 0)
        self.t.feedback_update("b", 0, 1)
        self.assertEqual(self.state(1), "NATIVE_UNKNOWN")

    def test_first_counter_is_baseline(self):
        self.t.status_update([("a", 2)], 0)
        self.t.feedback_update("a", 4, 0)
        self.assertEqual(self.t.attempts, 0)
        self.t.feedback_update("a", 6, 1)
        self.assertEqual(self.t.attempts, 2)

    def test_counter_regression(self):
        self.active()
        self.t.feedback_update("a", 2, 1)
        self.t.feedback_update("a", 1, 2)
        self.assertEqual(self.state(2), "NATIVE_UNKNOWN")

    def test_negative_counter(self):
        self.active()
        self.t.feedback_update("a", -1, 1)
        self.assertIsNotNone(self.t.conflict)

    def test_bad_status(self):
        self.t.status_update([("a", 0)], 0)
        self.assertIsNotNone(self.t.conflict)

    def test_clock_regression(self):
        self.active(2)
        self.t.feedback_update("a", 0, 1)
        self.assertIsNotNone(self.t.conflict)

    def test_empty_snapshot_expires(self):
        self.t.status_update([], 0)
        self.assertEqual(self.state(0), "NATIVE_INACTIVE")
        self.assertEqual(self.state(3), "NATIVE_UNKNOWN")

    def test_reset(self):
        self.active()
        self.t.reset("new")
        self.assertEqual(self.state(1), "NATIVE_UNKNOWN")

    def test_no_future_evidence(self):
        self.active(2)
        self.assertEqual(self.state(1), "NATIVE_UNKNOWN")
