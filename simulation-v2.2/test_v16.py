"""Context transfer, fail-closed gates, and mocked end-to-end checks."""
import copy,json,unittest
from pathlib import Path
from unittest.mock import patch
from test_v141 import request
from test_v15 import proposal
from carp_v16_library import LIMITS,matches,digest,promote,load_registry
from verify_v16 import verify
import test_v14

def fixture():
    q=request()
    q.update(cell=3,provider="library",arbitration_mode="intent-only",
             observation={"initial_failure":"grasp",**{k:.1 for k in LIMITS},
                          **{"state_"+k:v for k,v in q["state"].items()}},
             excluded_failed_actions=[])
    scope={"family":"yaw","backend":"stub","seed":2300000}
    path=["RETRY_GRASP_YAW_ALIGNED"]
    body={"scope":scope,"cell":q["cell"],"state":copy.deepcopy(q["state"]),
          "observation":copy.deepcopy(q["observation"]),"actions":path,
          "contracts":[s for s in q["available_skills"] if s["name"] in path],"source":{}}
    r={"skill_id":"COMPOSITE_"+digest(body)[:24],**body}
    return {"schema":"v15-composites","records":[r]},q,scope

class Tests(unittest.TestCase):
    def setUp(self):
        self.data,self.q,self.scope=fixture()
        self.transfer={**self.scope,"seed":2300001}
    def test_exact_control(self):
        self.assertEqual(matches(self.data,self.q,self.scope)[0]["match_type"],"exact")
        self.assertFalse(matches(self.data,self.q,self.transfer))
    def test_near_seed_transfer(self):
        self.q["observation"]["dock_error_m"]+=.01
        m=matches(self.data,self.q,self.transfer,"similar")[0]
        self.assertTrue(m["cross_seed"]);self.assertFalse(m["adapted"])
        self.assertAlmostEqual(m["normalized_deltas"]["dock_error_m"],.4)
    def test_geometry_outside_gate(self):
        for key in LIMITS:
            q=copy.deepcopy(self.q);q["observation"][key]+=LIMITS[key]*1.01
            self.assertFalse(matches(self.data,q,self.transfer,"adaptive"),key)
    def test_aggregate_distance(self):
        for k,v in LIMITS.items():self.q["observation"][k]+=.8*v
        self.assertFalse(matches(self.data,self.q,self.transfer,"similar"))
    def test_missing_and_nonfinite(self):
        for value in (None,float("nan"),float("inf"),"0.1"):
            q=copy.deepcopy(self.q);q["observation"]["dock_error_m"]=value
            self.assertFalse(matches(self.data,q,self.transfer,"similar"))
        del self.q["observation"]["dock_error_m"]
        self.assertFalse(matches(self.data,self.q,self.transfer,"similar"))
    def test_scope_state_and_failure(self):
        for changes in ({"family":"dock"},{"backend":"pybullet"}):
            self.assertFalse(matches(self.data,self.q,{**self.transfer,**changes},"adaptive"))
        for key,val in (("safe",False),("grasped",True),("viewpoint",True)):
            q=copy.deepcopy(self.q);q["state"][key]=val;q["observation"]["state_"+key]=val
            self.assertFalse(matches(self.data,q,self.transfer,"adaptive"))
        q=copy.deepcopy(self.q);q["cell"]=4
        self.assertFalse(matches(self.data,q,self.transfer,"adaptive"))
        q=copy.deepcopy(self.q);q["observation"]["initial_failure"]="navigation"
        self.assertFalse(matches(self.data,q,self.transfer,"adaptive"))
    def test_adapt_with_live_prerequisites(self):
        self.q["state"].update(visible=False,reachable=False,trajectory=False)
        for k in ("visible","reachable","trajectory"):self.q["observation"]["state_"+k]=False
        self.assertFalse(matches(self.data,self.q,self.transfer,"similar"))
        m=matches(self.data,self.q,self.transfer,"adaptive")
        self.assertTrue(m)
        self.assertTrue(all(r["adapted"] and len(r["actions"])==3 and
                            r["actions"][-1]=="RETRY_GRASP_YAW_ALIGNED" for r in m))
        self.q["remaining_hard_steps"]=2
        self.assertFalse(matches(self.data,self.q,self.transfer,"adaptive"))
    def test_missing_skill_or_failed_exclusion(self):
        self.q["available_skills"]=[s for s in self.q["available_skills"] if s["name"]!="RETRY_GRASP_YAW_ALIGNED"]
        self.q["excluded_failed_actions"]=["RETRY_GRASP_YAW_ALIGNED"]
        self.assertFalse(matches(self.data,self.q,self.transfer,"adaptive"))
    def test_bound_contract(self):
        for s in self.q["available_skills"]:
            if s["name"]=="RETRY_GRASP_YAW_ALIGNED":s["symbolic_cost"]=999
        with self.assertRaises(ValueError):matches(self.data,self.q,self.transfer,"adaptive")
    def cli(self,case,dataset,provider_name,library=None,seed=2300000,policy="exact"):
        import iam_carp_v09b as engine
        import iam_carp_v16 as entry
        from carp_v15_provider import AutomaticProvider
        from test_v09c import Memory
        case.bot.v09_geometry=lambda r:{k:.1 for k in LIMITS}
        def transport(url,payload,headers,timeout,local):
            return {"done":True,"done_reason":"stop","message":{"content":json.dumps(
                {"proposals":[proposal()],"new_capability_ideas":[]})}}
        def provider(kind,model,timeout,emit,**kwargs):
            if provider_name=="library":raise AssertionError("LLM called in replay")
            return AutomaticProvider(kind,model,timeout,emit,transport,**kwargs)
        def main():
            def plan(s,b):return engine.rank_plans(s,b,case.scorer,max_depth=5,limit=5)
            result=engine.run_recovery(case.bot,plan,case.mem,Memory(),case.audit,lambda _:None)
            self.assertEqual(result,"SUCCESS")
        argv=["iam_carp_v16.py","--iam-root",str(case.root),"--dataset",str(dataset),"--provider",provider_name,
              "--assist-after","0","--backend","stub","--seed",str(seed),"--reuse-policy",policy,
              "--arbitration-mode","intent-only","--memory-file",str(case.mem_path)]
        if library:argv+=["--skill-library",str(library)]
        else:argv+=["--llm-model","mock"]
        with patch.object(engine,"main",main),patch.object(entry,"AutomaticProvider",provider),patch("sys.argv",argv),patch("builtins.print"):entry.main()
        def rows(path,data):path.write_text("".join(json.dumps(x)+"\n" for x in data))
        rows(dataset/"trials.jsonl",[{"metrics":{"success":True,"collisions_total":0,"transfers_ok":1}}])
        rows(dataset/"episode_outcomes_v07c.jsonl",[{"episode":"e","cell":3,"initial_failure":"grasp","steps":len(case.bot.rows),"result":"SUCCESS"}])
        rows(dataset/"actions.jsonl",case.bot.rows);rows(dataset/"planner_v09b.jsonl",case.logs)
        case.store.retain([])
        with patch("builtins.print"):return verify(dataset)
    def test_adaptive_transfer_executes_inserted_prerequisites(self):
        from dataclasses import replace
        case=test_v14.Tests();case.setUp();self.addCleanup(case.doCleanups)
        case.bot.s=replace(case.bot.s,visible=True,reachable=True,trajectory=True)
        root=case.root/"discovery";self.cli(case,root,"ollama")
        lib=case.root/"skills.json"
        with patch("builtins.print"):promote(root,lib)
        self.assertEqual(load_registry(lib)["records"][0]["actions"],["RETRY_GRASP_HIGH"])
        other=test_v14.Tests();other.setUp();self.addCleanup(other.doCleanups)
        replay=other.root/"adapted"
        r=self.cli(other,replay,"library",lib,2300001,"adaptive")
        self.assertEqual(r["cross_seed_library_success"],1)
        self.assertEqual(r["adapted_library_success"],1)
        self.assertEqual(r["verified_assisted_actions"],3)
        self.assertEqual(r["llm_calls"],0)
    def test_discover_promote_transfer_verify_and_tamper(self):
        case=test_v14.Tests();case.setUp();self.addCleanup(case.doCleanups)
        root=case.root/"discovery";self.cli(case,root,"ollama")
        lib=case.root/"skills.json"
        with patch("builtins.print"):self.assertEqual(len(promote(root,lib)["promoted"]),1)
        before=lib.read_bytes()
        other=test_v14.Tests();other.setUp();self.addCleanup(other.doCleanups)
        replay=other.root/"transfer"
        r=self.cli(other,replay,"library",lib,2300001,"similar")
        self.assertEqual(r["cross_seed_library_selections"],1)
        self.assertEqual(r["cross_seed_library_success"],1)
        self.assertEqual(r["reference_only_selections"],0)
        self.assertEqual(r["llm_calls"],0);self.assertEqual(lib.read_bytes(),before)
        with patch("builtins.print"),self.assertRaisesRegex(ValueError,"holdout replay"):
            promote(replay,lib)
        path=replay/"assistance_v16.jsonl";rows=[json.loads(x) for x in path.read_text().splitlines()]
        next(x for x in rows if x["kind"]=="NEEDS_ASSISTANCE")["request"]["library_matches"][0]["source_seed"]=5
        path.write_text("".join(json.dumps(x)+"\n" for x in rows))
        with self.assertRaisesRegex(ValueError,"Library lookup mismatch"):verify(replay)

if __name__=="__main__":unittest.main(verbosity=2)
