"""Mocked V1.7 execution through the full V1.8 train/test lifecycle."""
import contextlib,copy,io,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import test_v17
import test_v14
from continual_v18 import EMPTY,make_plan,run_experiment,schedule,seed_check,read_json,write_json
from verify_v18 import verify_experiment,totals,paired

class Tests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup);self.root=Path(t.name)
        self.plan=make_plan([2300020],[2300021],EMPTY,self.root,"mock",45,backend="stub",check_folds=False)
    def launch(self,plan,row,dataset,library,log):
        c=test_v14.Tests();c.setUp();self.addCleanup(c.doCleanups)
        c.root=Path(plan["iam_root"]);c.mem_path=dataset/"memory.json";c.store.path=c.mem_path
        helper=test_v17.Tests()
        helper.cli(c,dataset,"auto",library,row["seed"],"functional",
                   deny_llm=(row["phase"]=="test" and row["arm"]=="continual"))
        log.write_text("mock simulation",encoding="utf-8")
        return 0
    def experiment(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return run_experiment(self.root/"experiment",self.plan,EMPTY,self.launch)
    def test_full_lifecycle_and_frozen_holdout(self):
        result=self.experiment()
        self.assertTrue(result["complete_and_verified"])
        self.assertEqual(result["initial_records"],0)
        self.assertEqual(result["final_continual_records"],1)
        test=result["phases"]["test"]
        self.assertEqual(test["frozen"]["llm_calls"],1)
        self.assertEqual(test["continual"]["llm_calls"],0)
        self.assertEqual(test["continual"]["llm_free_assisted_successes"],1)
        self.assertEqual(test["continual"]["cross_seed_library_successes"],1)
        self.assertEqual(test["paired_comparison"]["llm_call_reduction_fraction"],1.)
        self.assertEqual(test["paired_comparison"]["mission_success_delta_count"],0)
        root=self.root/"experiment"
        self.assertEqual(read_json(root/"frozen_library.json"),EMPTY)
        self.assertEqual(len(read_json(root/"continual_library.json")["records"]),1)
        self.assertEqual(verify_experiment(root),result)
    def test_manifest_tamper(self):
        self.experiment();root=self.root/"experiment"
        p=root/"runs.jsonl";rows=[json.loads(l) for l in p.read_text().splitlines()]
        rows[-1]["metrics"]["llm_calls"]=42
        p.write_text("".join(json.dumps(r)+"\n" for r in rows))
        with self.assertRaisesRegex(ValueError,"metrics mismatch"):verify_experiment(root)
    def test_output_library_tamper(self):
        self.experiment();root=self.root/"experiment"
        write_json(root/"continual_library.json",EMPTY)
        with self.assertRaisesRegex(ValueError,"Final evolving library"):verify_experiment(root)
    def test_promotion_during_holdout_not_allowed(self):
        self.experiment();root=self.root/"experiment"
        p=root/"runs.jsonl";rows=[json.loads(l) for l in p.read_text().splitlines()]
        rows[-1]["promotion_allowed"]=True
        p.write_text("".join(json.dumps(r)+"\n" for r in rows))
        with self.assertRaisesRegex(ValueError,"promotion permission"):verify_experiment(root)
    def test_failed_engine_reported_not_success(self):
        with contextlib.redirect_stdout(io.StringIO()):
            result=run_experiment(self.root/"failed",self.plan,EMPTY,lambda *args:1)
        self.assertFalse(result["complete_and_verified"])
        self.assertEqual(result["attempted_trials"],4)
        self.assertEqual(result["phases"]["test"]["frozen"]["invalid_or_incomplete"],1)
        self.assertIsNone(result["phases"]["test"]["paired_comparison"]["llm_call_reduction_fraction"])
    def test_seed_disjointness_and_schedule(self):
        with self.assertRaisesRegex(ValueError,"distinct"):
            make_plan([1],[1],EMPTY,self.root,"mock",120,check_folds=False)
        rows=schedule(self.plan)
        self.assertEqual(sum(r["promotion_allowed"] for r in rows),1)
        self.assertTrue(all(not r["promotion_allowed"] for r in rows if r["phase"]=="test"))
    def test_model_fold_overlap_and_missing(self):
        d=self.root/"models_v06b";d.mkdir()
        (d/"scene_folds.csv").write_text("scene_group,fold\nyaw:23,2\n")
        with self.assertRaisesRegex(ValueError,"overlap"):seed_check({23},self.root)
        self.assertEqual(len(seed_check({24},self.root)["missing"]),1)
    def test_native_success_not_counted_as_assisted_success(self):
        metrics={"mission_success":True,"collisions":0,"assistance_requests":0,"llm_calls":0,
                 "functional_library_success":0,"cross_seed_library_success":0,"beyond_v16_geometry_success":0,
                 "fallback_llm_success":0,"mean_llm_latency_ms":None}
        rows=[{"status":"verified","metrics":metrics,"promoted":[],"phase":"test","seed":1,"arm":a}
              for a in ("frozen","continual")]
        self.assertEqual(totals(rows)["llm_free_assisted_successes"],0)
        self.assertIsNone(paired(rows,"test")["llm_call_reduction_fraction"])

if __name__=="__main__":unittest.main(verbosity=2)
