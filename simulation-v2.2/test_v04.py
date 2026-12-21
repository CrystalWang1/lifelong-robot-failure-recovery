import unittest
from types import SimpleNamespace
from pathlib import Path
from xgboost import XGBClassifier
from carp import State, Memory
from iam_carp_v04 import IAMAdapter,IAMPlanner
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=XGBClassifier(); cls.model.load_model(str(Path(__file__).with_name('model.json')))
    def test_normal(self):
        r=SimpleNamespace(failures={},redocked=False)
        plan=IAMPlanner(self.model,Memory()).generate(State(),lambda s:s.grasped,IAMAdapter.available_skills(r))
        self.assertEqual([a.name for a in plan],['REACQUIRE_OBJECT','REPLAN_ARM','RETRY_GRASP'])
    def test_redock_after_ik(self):
        r=SimpleNamespace(failures={'REPLAN_ARM':1},redocked=False)
        plan=IAMPlanner(self.model,Memory()).generate(State(),lambda s:s.grasped,IAMAdapter.available_skills(r))
        self.assertEqual([a.name for a in plan],['REDOCK_BASE','REACQUIRE_OBJECT','REPLAN_ARM','RETRY_GRASP'])
    def test_alternative(self):
        r=SimpleNamespace(failures={'RETRY_GRASP':1},redocked=False)
        plan=IAMPlanner(self.model,Memory()).generate(State(),lambda s:s.grasped,IAMAdapter.available_skills(r))
        self.assertEqual(plan[-1].name,'RETRY_GRASP_HIGH')
if __name__=='__main__': unittest.main()
