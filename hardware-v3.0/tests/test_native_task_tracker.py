import unittest
from recovery.native_task_tracker import Tracker
from recovery.native_recovery_assessor_v2 import assess
class Tests(unittest.TestCase):
    def setUp(self): self.t=Tracker(); self.t.reset('server')
    def active(self): self.t.status_update([('a',2)],0); self.t.feedback_update('a',0,0)
    def test_active(self): self.active(); self.assertEqual(self.t.assess(1),'NATIVE_EXECUTING')
    def test_stale(self): self.active(); self.assertEqual(self.t.assess(3),'NATIVE_UNKNOWN')
    def test_historical(self): self.t.status_update([('a',6)],0); self.assertEqual(self.t.assess(0),'NATIVE_UNKNOWN')
    def test_abort(self): self.active(); self.t.status_update([('a',6)],1); self.assertEqual(self.t.assess(1),'NATIVE_UNSUCCESSFUL')
    def test_success(self): self.active(); self.t.status_update([('a',4)],1); self.assertEqual(self.t.assess(1),'NATIVE_TASK_SUCCEEDED')
    def test_cancel(self): self.active(); self.t.status_update([('a',3)],1); self.assertEqual(self.t.assess(1),'NATIVE_CANCELING'); self.t.status_update([('a',5)],2); self.assertEqual(self.t.assess(2),'NATIVE_CANCELED')
    def test_conflict(self): self.active(); self.t.status_update([('a',2),('b',2)],1); self.assertEqual(self.t.assess(1),'NATIVE_UNKNOWN')
    def test_restart(self): self.active(); self.t.reset('new'); self.assertEqual(self.t.assess(1),'NATIVE_UNKNOWN')
    def test_attempt(self): self.active(); self.t.feedback_update('a',1,1); self.assertEqual(self.t.attempts,1); self.assertEqual(self.t.assess(1),'NATIVE_EXECUTING')
    def test_wrong_uuid(self): self.t.status_update([('a',2)],0); self.t.feedback_update('b',0,0); self.assertEqual(self.t.assess(0),'NATIVE_UNKNOWN')
    def test_empty_graph(self): self.assertEqual(assess(dict(healthy=False,stable=True,absent=True),self.t,0)['navigation_status'],'NATIVE_UNKNOWN')
    def test_inactive(self): self.assertEqual(assess(dict(healthy=True,stable=True,absent=True),self.t,0)['navigation_status'],'NATIVE_INACTIVE')
    def test_no_authority(self): self.active(); self.t.status_update([('a',6)],1); r=assess(dict(healthy=True,stable=True,identity='server'),self.t,1); self.assertFalse(r['intervention_authorized']); self.assertFalse(r['physical_motion_enabled']); self.assertFalse(r['native_failure_confirmed'])
