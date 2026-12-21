import unittest, ast, pathlib, numpy as np
from itertools import combinations
from mission.layout import build_world_model
from mission import perturb
source=ast.parse(pathlib.Path(__file__).with_name('iam_carp_v05c3.py').read_text())
exec(compile(ast.Module(body=[n for n in source.body if isinstance(n,ast.FunctionDef) and n.name in ('assess','choose')],type_ignores=[]),'geometry','exec'))
class Test(unittest.TestCase):
 def test_valid(self):
  m=build_world_model(); rng=np.random.default_rng(50100)
  o,b,e,p,n=choose(m,lambda:perturb.sample_part_offsets(m.cell_start,.06,0,rng),'valid')
  self.assertFalse(e or p); self.assertGreater(n,1)
 def test_overlap(self):
  m=build_world_model(); rng=np.random.default_rng(50100)
  o,b,e,p,n=choose(m,lambda:perturb.sample_part_offsets(m.cell_start,.06,0,rng),'overlap')
  self.assertTrue(any(3 in pair for pair in p)); self.assertFalse(e)
 def test_nominal(self):
  m=build_world_model(); o={k:(0,0,0) for k in m.cell_start}
  self.assertFalse(any(assess(m,o)[1:]))
if __name__=='__main__': unittest.main()
