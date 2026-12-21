"""Validate package integrity, feature contract and grouped predictions."""
import argparse
import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from carp_v06b_model import FrozenModels, SCHEMAS

class PackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = MODEL_DIR
        cls.models = FrozenModels(cls.path)
        cls.local = pd.read_csv(cls.path/"local_oof.csv")
        cls.mission = pd.read_csv(cls.path/"mission_oof.csv")
    def test_scene_isolation(self):
        folds=pd.read_csv(self.path/"scene_folds.csv")
        self.assertEqual(folds.scene_group.nunique(),len(folds))
        for f in (self.local,self.mission):
            self.assertEqual(f.groupby("scene_group").fold.nunique().max(),1)
            self.assertTrue((f.fold==f.scene_group.map(folds.set_index("scene_group").fold)).all())
            self.assertTrue(f.xgb_probability.between(0,1).all())
    def row(self,kind):
        s=SCHEMAS[kind]
        row={k:0.5 for k in s["fields"]}
        row[s["category"]]=s["options"][0]
        return row
    def test_reload(self):
        a=self.models.local_probabilities([self.row("local")])
        self.assertTrue(0<=a[0]<=1)
        b=self.models.mission_estimates([self.row("mission")])
        self.assertTrue(0<=b[0]["estimated_success"]<=1)
        self.assertGreaterEqual(b[0]["estimated_seconds_if_success"],0)
    def test_unsupported_action(self):
        row=self.row("local"); row["action"]="REDOCK_BASE"
        with self.assertRaises(ValueError): self.models.local_probabilities([row])
    def test_missing_observation(self):
        row=self.row("mission"); row["free_fraction"]=np.nan
        with self.assertRaises(ValueError): self.models.mission_estimates([row])
    def test_counts(self):
        m=json.loads((self.path/"metrics.json").read_text())
        self.assertEqual(len(self.local),m["counts"]["local_actions"])
        self.assertEqual(len(self.mission),m["counts"]["missions"])
        self.assertEqual(int(self.local.verified.sum()),m["counts"]["local_verified"])
        self.assertEqual(int(self.mission.success.sum()),m["counts"]["mission_success"])
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--model-dir",type=Path,default=Path(__file__).with_name("models_v06b")); args=p.parse_args()
    MODEL_DIR=args.model_dir
    unittest.main(argv=["verify_v06b"],verbosity=2)
