import unittest
from pathlib import Path
from xgboost import XGBClassifier
from carp import State, Memory, recover, MockRobot
from iam_carp_v03 import IAMPlanner, IAMAdapter, VARIANTS

class VariantRobot(MockRobot):
    def __init__(self):
        super().__init__(State(True,True,True),script=[False,True,True,True]); self.failures={}
    def available_skills(self): return IAMAdapter.available_skills(self)
    def execute(self,a):
        if a not in self.available_skills() or not a.feasible(self.state): raise RuntimeError('Rejected')
        if self.script.popleft(): self.state=a.predict(self.state)
        else:
            self.failures[a.name]=1
            self.state=State()

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=XGBClassifier(); cls.model.load_model(str(Path(__file__).with_name('model.json')))
    def test_candidates(self):
        r=VariantRobot(); p=IAMPlanner(self.model,Memory()); plan=p.generate(r.observe(),r.goal,r.available_skills()); self.assertEqual(plan[0].name,'RETRY_GRASP')
    def test_alternative(self):
        r=VariantRobot(); m=Memory(); logs=[]; self.assertEqual(recover(r,IAMPlanner(self.model,m),log=logs.append),'SUCCESS'); self.assertTrue(any('REPLAN:' in x and 'RETRY_GRASP_HIGH' in x for x in logs)); self.assertEqual(m.records[-1][1].name,'RETRY_GRASP_HIGH')
    def test_memory_separate(self):
        r=VariantRobot(); m=Memory(); p=IAMPlanner(self.model,m); s=r.observe(); a,b=[x for x in r.available_skills() if x.name in ('RETRY_GRASP','RETRY_GRASP_HIGH')]; self.assertAlmostEqual(p.score(s,a),p.score(s,b)); m.retain(s,a,s,False); self.assertLess(p.score(s,a),p.score(s,b))
if __name__=='__main__': unittest.main()
