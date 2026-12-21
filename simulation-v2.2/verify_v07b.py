"""Verify the frozen package, not robot execution."""
import json, unittest, math
from pathlib import Path
import pandas as pd
from carp_v07b_model import FrozenRecoveryModels, FIELDS, STRATEGY_PAIRS

ROOT=Path(__file__).resolve().parent/'models_v07b'
class PackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=FrozenRecoveryModels(ROOT)
        cls.local=pd.read_csv(ROOT/'local_oof.csv')
        cls.seq=pd.read_csv(ROOT/'sequence_oof.csv')
        cls.paired=pd.read_csv(ROOT/'paired_advantage_oof.csv')
        cls.folds=pd.read_csv(ROOT/'scene_folds.csv').set_index('scene_group').fold
        cls.metrics=json.loads((ROOT/'metrics.json').read_text())
    def test_counts(self):
        self.assertEqual(len(self.local),576)
        self.assertEqual(int(self.local.verified.sum()),436)
        self.assertEqual(len(self.seq),110)
        self.assertEqual(int(self.seq.success.sum()),75)
        self.assertEqual(len(self.paired),55)
        self.assertEqual(len(self.folds),60)
    def test_scene_isolation(self):
        for d in (self.local,self.seq,self.paired):
            self.assertTrue(d.fold.eq(d.scene_group.map(self.folds)).all())
            self.assertEqual(set(d.fold),set(range(5)))
        for _,d in self.seq.groupby('scene_group'):
            self.assertEqual(len(d),2)
            self.assertEqual(set(d.strategy),set(STRATEGY_PAIRS[d.decision_type.iloc[0]]))
            self.assertTrue((d[list(FIELDS)].astype(float).max()-d[list(FIELDS)].astype(float).min()).abs().le(1e-6).all())
    def test_reload_local(self):
        p=self.model.local_estimate(self.local.to_dict('records'))
        self.assertEqual(len(p),576)
        self.assertTrue(all(math.isfinite(x) and 0<=x<=1 for x in p))
    def test_reload_sequence_and_pair(self):
        for _,r in self.seq.groupby('decision_type').head(1).iterrows():
            o=r.to_dict()
            result=self.model.sequence_estimate(r.decision_type,o)
            self.assertEqual(result['status'],'scored')
            self.assertEqual(len(result['candidates']),2)
            for s in result['candidates']:
                self.assertTrue(0<=s['estimated_recovery_success']<=1)
                self.assertTrue(math.isfinite(s['estimated_remaining_action_seconds']))
            d=self.model.paired_advantage(r.decision_type,o)
            self.assertEqual(d['status'],'scored')
            self.assertTrue(-1<=d['alternative_minus_legacy_success_estimate']<=1)
            self.assertTrue(math.isfinite(d['alternative_minus_legacy_illustrative_loss']))
    def test_abstention(self):
        r=self.seq.iloc[0].to_dict()
        for bad in ({**r,'dock_error_m':999},{**r,'initial_failure':'unsupported'}):
            self.assertEqual(self.model.sequence_estimate(r['decision_type'],bad)['status'],'abstain')
            self.assertEqual(self.model.paired_advantage(r['decision_type'],bad)['status'],'abstain')
        del r['dock_error_m']
        self.assertEqual(self.model.sequence_estimate(r['decision_type'],r)['status'],'abstain')
    def test_unsupported_choice(self):
        with self.assertRaises(ValueError):
            self.model.sequence_estimate('unseen',{})
        with self.assertRaises(ValueError):
            self.model.local_estimate([{'action':'UNSEEN'}])
    def test_feature_exclusions(self):
        banned={'scene_group','family','seed','policy','episode','step','verified','success','mission_success','remaining_seconds','first_verified','fold'}
        for cols in self.model.manifest['columns'].values():
            self.assertFalse(banned.intersection(cols))
    def test_replay_counts(self):
        d=self.metrics['policy_replay']['30']
        self.assertEqual(d['xgb']['overall']['recovery_successes'],42)
        self.assertEqual(d['always_alternative']['overall']['recovery_successes'],48)
        self.assertEqual(d['paired_advantage_exploratory']['overall']['recovery_successes'],47)

if __name__=='__main__': unittest.main(verbosity=2)
