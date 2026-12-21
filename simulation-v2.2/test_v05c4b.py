import unittest, sys, types
from unittest.mock import patch
import numpy as np
with patch.dict(sys.modules, {'iam_carp_v05c4a':types.ModuleType('iam_carp_v05c4a')}):
    from iam_carp_v05c4b import swept_hits
class SweepTests(unittest.TestCase):
    def test_midpoint(self):
        self.assertEqual(swept_hits(lambda q:['hit'] if .04<=q[0]<=.06 else [],[0],[.1]),['hit'])
    def test_clear(self):
        self.assertEqual(swept_hits(lambda q:[],[0,0],[.1,.2]),[])
    def test_start(self):
        self.assertEqual(swept_hits(lambda q:['hit'] if q[0]==0 else [],[0],[.1]),['hit'])
    def test_end(self):
        self.assertEqual(swept_hits(lambda q:['hit'] if q[0]>=.1 else [],[0],[.1]),['hit'])
if __name__=='__main__': unittest.main()
