import unittest,tempfile
from pathlib import Path
from carp_v08b_memory import StrategyMemory,SCALES
class Tests(unittest.TestCase):
 def test_memory(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'m.json';o={k:0 for k in SCALES};r=dict(family='perception',strategy='sequential9',observation=o,success=1,seconds=2)
   m=StrategyMemory(p,'test');self.assertEqual(m.estimate('perception','sequential9',o,.5,8)['p'],.5)
   m.retain([r]*101);m=StrategyMemory(p,'test');self.assertEqual(len(m.records),100);self.assertGreater(m.estimate('perception','sequential9',o,.5,8)['p'],.9);self.assertEqual(m.estimate('perception','original',o,.5,8)['p'],.5)
   self.assertEqual(StrategyMemory(p,'test',False).estimate('perception','sequential9',o,.5,8)['p'],.5)
   with self.assertRaises(ValueError):StrategyMemory(p,'other')
if __name__=='__main__':unittest.main()
