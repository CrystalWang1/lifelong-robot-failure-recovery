import argparse,sys,unittest
from pathlib import Path
from unittest.mock import patch
import test_v07a as old
from carp_v07d_skills import make_adapter,BURST
class Tests(unittest.TestCase):
    def run_burst(self,locs):
        with patch.object(old,'make_adapter',make_adapter):
            r,logs=old.Tests().robot('burst',locs)
        r.execute(next(a for a in r.available_skills() if a.name==BURST))
        return r,logs[0]
    def test_early_consensus(self):
        r,l=self.run_burst([[.6,0,.684]]*3)
        self.assertTrue(l['verified']);self.assertEqual(l['attempts'],3)
    def test_late_consensus(self):
        r,l=self.run_burst([LookupError('miss')]*5+[[.6,0,.684]]*3)
        self.assertTrue(l['verified']);self.assertEqual(l['attempts'],8)
    def test_bounded_failure(self):
        r,l=self.run_burst([LookupError('miss')]*9)
        self.assertFalse(l['verified']);self.assertEqual(l['attempts'],9)
        self.assertIn('REACQUIRE_OBJECT',[a.name for a in r.available_skills()])
    def test_disagreement(self):
        r,l=self.run_burst([[.6+i*.03,0,.684] for i in range(9)])
        self.assertFalse(l['verified']);self.assertFalse(r.observe().visible)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--iam-root',required=True,type=Path);a=p.parse_args();sys.path.insert(0,str(a.iam_root.resolve()));unittest.main(argv=['test_v07d'],verbosity=2)
