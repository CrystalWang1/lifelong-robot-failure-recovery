import unittest
from experiments.motion_safety_dry_run import NAMES, trial
class TrialTests(unittest.TestCase):
    def test_all_trials(self):
        for name in NAMES:
            for rep in range(3):
                with self.subTest(name=name,rep=rep): self.assertTrue(trial(name,rep)['passed'])
    def test_latched(self):
        r=trial('restore',1); self.assertTrue(all(x['state']=='STOP_LATCHED' for x in r['trace'] if x['t_ms']>=r['fault_onset_ms']))
