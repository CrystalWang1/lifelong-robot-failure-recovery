import unittest
from recovery.native_recovery_assessor import assess
from recovery.native_recovery_observer import graph_snapshot

class NativeTests(unittest.TestCase):
    def test_inactive(self):
        self.assertEqual(assess(dict(valid=True,stable=True,navigation_absent=True))['navigation_status'],'NATIVE_INACTIVE')
    def test_unstable(self):
        self.assertEqual(assess(dict(valid=True,stable=False,navigation_absent=True))['navigation_status'],'NATIVE_UNKNOWN')
    def test_goal_states(self):
        for code,state in [(1,'EXECUTING'),(2,'EXECUTING'),(3,'CANCELING'),(4,'TASK_SUCCEEDED'),(5,'CANCELED'),(6,'UNSUCCESSFUL'),(0,'UNKNOWN')]:
            with self.subTest(code=code):
                r=assess(dict(valid=True,stable=True,unique_server=True,goals=[dict(goal_id='a',age_sec=.1,status=code,observed_active=True)]))
                self.assertEqual(r['navigation_status'],'NATIVE_'+state)
                self.assertFalse(r['intervention_authorized']); self.assertFalse(r['physical_motion_enabled']); self.assertFalse(r['native_failure_confirmed'])
    def test_old_abort(self):
        r=assess(dict(valid=True,stable=True,unique_server=True,goals=[dict(goal_id='a',age_sec=.1,status=6)]))
        self.assertEqual(r['navigation_status'],'NATIVE_UNKNOWN')
    def test_stale(self):
        r=assess(dict(valid=True,stable=True,unique_server=True,goals=[dict(goal_id='a',age_sec=3,status=6,observed_active=True)]))
        self.assertEqual(r['navigation_status'],'NATIVE_UNKNOWN')
    def test_multiple(self):
        self.assertEqual(assess(dict(valid=True,stable=True,unique_server=True,goals=[{},{}]))['navigation_status'],'NATIVE_UNKNOWN')
    def test_graph(self):
        self.assertTrue(graph_snapshot(['/lidar_app'],[],[])['navigation_absent'])
        self.assertFalse(graph_snapshot(['/robot/bt_navigator'],[],[])['navigation_absent'])
        self.assertFalse(graph_snapshot([],['/navigate_to_pose'],[])['navigation_absent'])
    def test_unknown_server(self):
        self.assertEqual(assess(dict(valid=True,stable=True,unique_server=False))['navigation_status'],'NATIVE_UNKNOWN')
