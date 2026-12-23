import unittest,json
from pathlib import Path
from safety.live_safety_policy import evaluate
class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.c=json.loads((Path(__file__).resolve().parents[1]/'config/live_safety_thresholds.json').read_text()); self.t={'schema_version':2,'motion_interface':False,'sensors':{'lidar':{'status':'receiving','age_sec':.01,'data':{'valid_percent':98}},'camera':{'status':'receiving','age_sec':.01},'odometry':{'status':'receiving','age_sec':.01}},'localization':{'navigation_validated':False}}; self.g={k:[{'name':n} for n in v] for k,v in self.c['allowed_publishers'].items()}
    def run_policy(self,stable=True,d=0,m=None): return evaluate(self.t,self.g,stable,d,m,self.c)
    def test_fresh(self): self.assertEqual(self.run_policy()['checks']['lidar_fresh'],'PASS')
    def test_stale(self): self.t['sensors']['camera']['age_sec']=.6; self.assertEqual(self.run_policy()['checks']['camera_fresh'],'FAIL')
    def test_missing(self): self.t={}; self.assertEqual(self.run_policy()['checks']['camera_fresh'],'UNKNOWN')
    def test_nan(self): self.t['sensors']['camera']['age_sec']=float('nan'); self.assertEqual(self.run_policy()['checks']['camera_fresh'],'UNKNOWN')
    def test_quality(self): self.t['sensors']['lidar']['data']['valid_percent']=80; self.assertEqual(self.run_policy()['checks']['lidar_quality'],'FAIL')
    def test_startup(self): self.assertEqual(self.run_policy(False)['checks']['routing:/cmd_vel'],'UNKNOWN')
    def test_bypass(self): self.g['/cmd_vel']=[{'name':'/bad'}]; self.assertEqual(self.run_policy(False)['checks']['routing:/cmd_vel'],'FAIL')
    def test_unknown(self): self.g['/cmd_vel']=[{'name':'UNKNOWN'}]; self.assertEqual(self.run_policy()['checks']['routing:/cmd_vel'],'UNKNOWN')
    def test_diag(self): self.assertEqual(self.run_policy(d=2)['checks']['ekf_diagnostics'],'FAIL')
    def test_motor(self): self.assertEqual(self.run_policy(m=True)['checks']['motor_command_activity'],'FAIL')
    def test_zero_not_feedback(self): self.assertEqual(self.run_policy(m=False)['checks']['measured_wheel_motion'],'UNKNOWN')
    def test_never_ready(self): self.assertFalse(self.run_policy()['motion_ready'])
