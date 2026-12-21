"""Regression tests for the real CARP memory API (no movement/simulator needed)."""
import json
from dataclasses import asdict, replace
from pathlib import Path
import tempfile
import unittest
from carp import State, Skill, BY_NAME
from carp_v08a1_memory import AdaptiveExperienceMemory

def legacy_log(memory):
    # Mirrors the tuple unpack / asdict expression in iam_carp_v04.install.
    return json.loads(json.dumps([
        {'before':asdict(s),'action':a.name,'after':asdict(t),'verified':ok}
        for s,a,t,ok in memory.records
    ]))

class Tests(unittest.TestCase):
    def test_legacy_record_interface_and_reload(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'memory.json'; s=State(); a=BY_NAME['REACQUIRE_OBJECT']
            after=a.predict(s)
            m=AdaptiveExperienceMemory(p,'test',100)
            m.retain(s,a,after,True)
            expected=[(s,a,after,True)]
            self.assertEqual(m.records,expected)
            self.assertEqual(legacy_log(m)[0]['action'],a.name)
            m=AdaptiveExperienceMemory(p,'test',100)
            self.assertEqual(m.records,expected)
            self.assertEqual(legacy_log(m)[0]['verified'],True)
            self.assertEqual(json.loads(p.read_text())['records'][0]['action']['name'],a.name)
    def test_score_and_reopen(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'memory.json'; s=State(); a=BY_NAME['REACQUIRE_OBJECT']
            m=AdaptiveExperienceMemory(p,'test',2)
            self.assertEqual(m.score(s,a,.5),.5)
            m.retain(s,a,a.predict(s),True)
            m=AdaptiveExperienceMemory(p,'test',2)
            self.assertGreater(m.score(s,a,.5),.5)
            self.assertEqual(m.score(s,BY_NAME['REPLAN_ARM'],.5),.5)
            m.retain(s,a,replace(s,safe=False),True)
            m.retain(s,a,s,False)
            self.assertEqual(len(m.records),2)
            self.assertLess(m.score(s,a,.5),.5)
            self.assertEqual([r[3] for r in m.records],[False,False])
            self.assertRaises(ValueError,AdaptiveExperienceMemory,p,'different',2)
    def test_invalid_prior(self):
        with tempfile.TemporaryDirectory() as d:
            m=AdaptiveExperienceMemory(Path(d)/'m.json','test')
            self.assertRaises(ValueError,m.score,State(),BY_NAME['REACQUIRE_OBJECT'],float('nan'))
    def test_custom_skill_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'memory.json'; s=State()
            a=Skill('REACQUIRE_BURST',{}, {'visible':True,'reachable':True},2.)
            m=AdaptiveExperienceMemory(p,'test')
            m.retain(s,a,a.predict(s),True)
            m=AdaptiveExperienceMemory(p,'test')
            self.assertEqual(m.records[0][1],a)
            self.assertEqual(legacy_log(m)[0]['action'],'REACQUIRE_BURST')
if __name__=='__main__':unittest.main(verbosity=2)
