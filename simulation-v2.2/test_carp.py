import unittest
from pathlib import Path
from xgboost import XGBClassifier
from carp import *
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=XGBClassifier(); cls.model.load_model(Path(__file__).with_name('model.json'))
    def run_case(self,s,script,allowed=None):
        r=MockRobot(s,script=script,allowed=allowed); logs=[]; m=Memory(); result=recover(r,Planner(self.model,m),log=logs.append); return result,logs,r,m
    def test_single(self): self.assertEqual(self.run_case(State(True,True,True),[True])[0],'SUCCESS')
    def test_multi(self):
        result,logs,_,m=self.run_case(State(),[True]*10); self.assertEqual(result,'SUCCESS'); self.assertIn('KEEP',logs); self.assertGreater(len(m.records),1)
    def test_replan(self):
        result,logs,_,_=self.run_case(State(True,True,True),[False,True]); self.assertEqual(result,'SUCCESS'); self.assertTrue(any(x.startswith('REPLAN:') for x in logs))
    def test_early(self):
        result,logs,_,m=self.run_case(State(grasped=True),[]); self.assertEqual(result,'SUCCESS'); self.assertEqual(len(m.records),0)
    def test_unsupported(self): self.assertEqual(self.run_case(State(),[],['RETRY_GRASP'])[0],'SAFE_STOP')
    def test_unsafe(self): self.assertTrue(self.run_case(State(safe=False),[])[2].stopped)
    def test_memory_bound(self):
        m=Memory(2); s=State(); a=SKILLS[0]
        for _ in range(3): m.retain(s,a,s,False)
        self.assertEqual(len(m.records),2)
if __name__=='__main__': unittest.main()
