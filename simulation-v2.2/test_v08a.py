import unittest,tempfile
from pathlib import Path
from dataclasses import dataclass
from carp_v08a_memory import AdaptiveExperienceMemory
@dataclass
class State:
    visible:bool=True
    safe:bool=True
@dataclass
class Action:
    name:str='burst'
class Tests(unittest.TestCase):
    def test_persistence(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'memory.json'; s=State(); a=Action(); m=AdaptiveExperienceMemory(p,'test',2)
            self.assertEqual(m.score(s,a,.5),.5)
            m.retain(s,a,s,True)
            m=AdaptiveExperienceMemory(p,'test',2)
            self.assertGreater(m.score(s,a,.5),.5)
            self.assertEqual(m.score(s,Action('other'),.5),.5)
            m.retain(s,a,State(safe=False),True);m.retain(s,a,s,False)
            self.assertEqual(len(m.records),2);self.assertLess(m.score(s,a,.5),.5)
            self.assertRaises(ValueError,AdaptiveExperienceMemory,p,'different',2)
    def test_invalid_prior(self):
        with tempfile.TemporaryDirectory() as d:
            m=AdaptiveExperienceMemory(Path(d)/'m.json','test')
            self.assertRaises(ValueError,m.score,State(),Action(),float('nan'))
if __name__=='__main__':unittest.main()
