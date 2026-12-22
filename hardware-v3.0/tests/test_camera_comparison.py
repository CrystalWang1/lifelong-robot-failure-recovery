import json
from pathlib import Path
import tempfile
import unittest
from experience_memory import repository as m
from experience_memory import retrieval
from experiments import camera_comparison as c
from test_experience_repository import fixture


def rewrite(path,obj):
    path.write_text(json.dumps(obj),encoding="utf-8")


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.source=fixture(self.root,1)
        self.db=self.root/"test.db"
        repo=m.Repository(self.db);repo.ingest(self.source);repo.close()
        self.manifest=self.root/"manifest.json"
        retrieval.export_manifest(self.db,self.manifest)
        self.cohort=self.root/"cohort"
        c.init_cohort(self.cohort,self.manifest,self.root)
        self.plan,self.ph,self.memory=c.load_plan(self.cohort,self.root)

    def tearDown(self):self.tmp.cleanup()

    def create_slot(self,i,n=None):
        a=self.plan["assignments"][i-1]
        path=c.slot_path(self.cohort,a);path.mkdir()
        run=fixture(path,n if n is not None else i+10)
        s=json.loads((run/"summary.json").read_text())
        rows=[json.loads(x) for x in (run/"events.jsonl").read_text().splitlines()]
        rows[0].update(c.PINS)
        meta=c.metadata(self.plan,self.ph,a)
        s["comparison_assignment"]=meta
        s["memory_match"]=None
        rows.append({"event":"comparison_assignment","elapsed_sec":.001,**meta})
        if a["arm"]=="memory":
            match=retrieval.retrieve(self.memory,s["selection"],m.PINNED)
            rows.append({"event":"memory_match_retrieved","elapsed_sec":12.3,**match})
            rows.append({"event":"memory_dispatch","elapsed_sec":12.31,
                         "experience_id":match["experience_id"],"skill_id":match["skill_id"],
                         "live_event_ids":match["live_event_ids"]})
            s["memory_match"]={**match,"retrieved_at_sec":12.3}
        rows.sort(key=lambda x:x["elapsed_sec"])
        rewrite(run/"summary.json",s)
        (run/"events.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
        (run/"verified_experience.json").rename(run/"candidate_experience.json")
        return run

    def test_plan(self):
        self.assertEqual([a["arm"] for a in self.plan["assignments"]],list(c.ORDER))
        self.assertEqual(len(self.plan["assignments"]),6)
        self.assertEqual(self.plan["source_experience_id"],self.memory["entries"][0]["experience_id"])

    def test_no_overwrite(self):
        with self.assertRaises(FileExistsError):c.init_cohort(self.cohort,self.manifest,self.root)

    def test_frozen_memory_tamper(self):
        path=self.cohort/"frozen_memory.json"
        path.write_text(path.read_text()+"\n")
        with self.assertRaises(m.Rejected):c.load_plan(self.cohort,self.root)

    def test_empty_report(self):
        result=c.report(self.cohort,self.root)
        self.assertFalse(result["complete_and_verified"])
        self.assertEqual(result["arms"]["fixed"]["attempted"],0)

    def test_fixed_verified(self):
        self.create_slot(1)
        result=c.report(self.cohort,self.root)
        row=result["trials"][0]
        self.assertEqual(row["status"],"verified",row)
        self.assertIsNone(row["memory_match_experience_id"])
        self.assertEqual(result["arms"]["fixed"]["verified"],1)

    def test_reuse_verified(self):
        self.create_slot(2)
        row=c.report(self.cohort,self.root)["trials"][1]
        self.assertEqual(row["status"],"verified",row)
        self.assertEqual(row["memory_match_experience_id"],self.plan["source_experience_id"])

    def test_complete_pairs(self):
        for i in range(1,7):self.create_slot(i)
        result=c.report(self.cohort,self.root)
        self.assertTrue(result["complete_and_verified"],result)
        self.assertEqual(len(result["paired_differences"]),3)
        self.assertEqual(result["arms"]["memory"]["verified"],3)
        self.assertEqual(result["arms"]["fixed"]["verified"],3)

    def test_duplicate_trial(self):
        self.create_slot(1,44)
        self.create_slot(2,44)
        result=c.report(self.cohort,self.root)
        self.assertEqual(result["trials"][1]["status"],"invalid_evidence")

    def test_match_tamper(self):
        run=self.create_slot(2)
        s=json.loads((run/"summary.json").read_text())
        s["memory_match"]["experience_id"]="f"*32
        rewrite(run/"summary.json",s)
        self.assertEqual(c.report(self.cohort,self.root)["trials"][1]["status"],"invalid_evidence")

    def test_failed_attempt_counted(self):
        run=self.create_slot(1)
        s=json.loads((run/"summary.json").read_text());s["status"]="blocked"
        rewrite(run/"summary.json",s)
        result=c.report(self.cohort,self.root)
        self.assertEqual(result["trials"][0]["status"],"not_verified")
        self.assertEqual(result["arms"]["fixed"]["attempted"],1)
        self.assertEqual(result["arms"]["fixed"]["verified"],0)

    def test_unauthorized_no_run(self):
        with self.assertRaises(m.Rejected):c.run_next(self.cohort,self.root,1,False)
        self.assertFalse(c.slot_path(self.cohort,self.plan["assignments"][0]).exists())

    def test_no_skip(self):
        with self.assertRaises(m.Rejected):c.run_next(self.cohort,self.root,2,True)
        self.assertFalse(c.slot_path(self.cohort,self.plan["assignments"][1]).exists())

    def test_no_retry(self):
        self.create_slot(1)
        with self.assertRaises(m.Rejected):c.run_next(self.cohort,self.root,1,True)


if __name__=="__main__":unittest.main()
