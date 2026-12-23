import unittest
from safety.motion_supervisor_v2 import SupervisorV2, INPUTS, ZERO
class ExtendedTests(unittest.TestCase):
    def ready(self):
        s=SupervisorV2()
        for k in INPUTS: s.update(k,True)
        s.beat(); self.assertTrue(s.arm(True)); return s
    def test_config(self):
        s=SupervisorV2(); s.limits['physical_motion_enabled']=True
        with self.assertRaises(ValueError): SupervisorV2(s.limits)
    def test_config_nan(self):
        s=SupervisorV2(); s.limits['linear_speed']=float('nan')
        with self.assertRaises(ValueError): SupervisorV2(s.limits)
    def test_unknown(self): self.assertFalse(SupervisorV2().arm(True))
    def test_duplicate(self):
        s=self.ready(); self.assertTrue(s.request(1,.01,0,0)); self.assertFalse(s.request(1,.01,0,0)); self.assertEqual(s.output,ZERO)
    def test_independent_health(self):
        s=self.ready(); s.advance(200); s.request(1,0,0,0); s.advance(400); s.request(2,0,0,0); s.beat()
        for k in INPUTS:
            if k!='camera': s.update(k,True)
        self.assertEqual(s.tick(500),ZERO); self.assertIn('camera_stale',s.events[-1]['reason'])
    def test_clock(self):
        s=self.ready(); s.advance(20); self.assertFalse(s.advance(19))
    def test_reset(self):
        s=self.ready(); s.stop('operator'); self.assertFalse(s.arm(True)); self.assertFalse(s.reset()); self.assertTrue(s.reset(True)); self.assertFalse(s.request(1,.01,0,0)); self.assertTrue(s.arm(True))
    def test_unknown_health(self):
        s=self.ready(); self.assertFalse(s.update('lidar',None)); self.assertEqual(s.state,'STOP_LATCHED')
