import unittest
from safety.motion_supervisor import Supervisor

class SafetyTests(unittest.TestCase):
    def setUp(self): self.s=Supervisor()
    def healthy(self): self.s.update_health(lidar=True,localization=True,isolated=True,obstacle_clear=True); self.s.beat()
    def armed(self): self.healthy(); self.assertTrue(self.s.arm(True))
    def test_startup(self): self.assertFalse(self.s.request(.01,0,0)); self.assertEqual(self.s.tick(0),(0,0,0))
    def test_unknown(self): self.assertFalse(self.s.arm(True))
    def test_authorization(self): self.healthy(); self.assertFalse(self.s.arm())
    def test_valid(self): self.armed(); self.assertTrue(self.s.request(.03,.04,.2)); x,y,w=self.s.tick(.05); self.assertAlmostEqual(x,.003); self.assertAlmostEqual(y,.004); self.assertAlmostEqual(w,.02)
    def test_linear_limit(self): self.armed(); self.assertFalse(self.s.request(.05,.05,0)); self.assertEqual(self.s.state,'STOP_LATCHED')
    def test_angular_limit(self): self.armed(); self.assertFalse(self.s.request(0,0,.21))
    def test_invalid(self): self.armed(); self.assertFalse(self.s.request(float('nan'),0,0))
    def test_expiry(self): self.armed(); self.s.request(.01,0,0); self.assertEqual(self.s.tick(.25),(0,0,0)); self.assertEqual(self.s.state,'STOP_LATCHED')
    def test_heartbeat(self): self.armed(); self.s.advance(.2); self.s.request(0,0,0); self.s.advance(.4); self.s.request(0,0,0); self.s.update_health(lidar=True,localization=True,isolated=True,obstacle_clear=True); self.s.tick(.5); self.assertEqual(self.s.state,'STOP_LATCHED')
    def test_health_stale(self): self.armed(); self.s.advance(.2); self.s.request(0,0,0); self.s.advance(.4); self.s.request(0,0,0); self.s.beat(); self.s.tick(.5); self.assertEqual(self.s.state,'STOP_LATCHED')
    def test_unsafe_health(self): self.armed(); self.s.update_health(lidar=True,localization=True,isolated=False,obstacle_clear=True); self.assertEqual(self.s.state,'STOP_LATCHED')
    def test_unknown_health(self): self.armed(); self.s.update_health(lidar=None,localization=True,isolated=True,obstacle_clear=True); self.assertEqual(self.s.state,'STOP_LATCHED')
    def test_stop_reset(self): self.armed(); self.s.stop('operator'); self.assertFalse(self.s.arm(True)); self.assertFalse(self.s.reset()); self.assertTrue(self.s.reset(True)); self.assertEqual(self.s.state,'DISARMED'); self.assertFalse(self.s.request(.01,0,0))
    def test_reset_unsafe(self): self.armed(); self.s.update_health(lidar=False,localization=True,isolated=True,obstacle_clear=True); self.assertFalse(self.s.reset(True))
    def test_clock(self): self.armed(); self.s.tick(.1); self.s.tick(.05); self.assertEqual(self.s.state,'STOP_LATCHED')
    def test_restart(self): self.armed(); self.assertEqual(Supervisor().state,'DISARMED')
    def test_no_physical(self): self.assertFalse(self.s.limits['physical_motion_enabled'])
