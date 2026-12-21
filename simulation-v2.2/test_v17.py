"""Tests of functional retrieval, routing, audit, and mock integration."""
import copy,json,unittest
from pathlib import Path
from unittest.mock import patch
from test_v16 import fixture
from test_v15 import proposal
from carp_v17_library import lookup,promote,load_registry,digest,LIMITS,route
from carp_v16_library import matches
from verify_v17 import verify
import test_v14

class Tests(unittest.TestCase):
    def setUp(self):
        self.data,self.q,self.scope=fixture()
        self.transfer={**self.scope,"seed":2300001}
    def lookup(self,policy="functional"):
        return lookup(self.data,self.q,self.transfer,policy)
    def test_real_geometry_regression(self):
        old=[.005424614589333156,.13093173008759784,-.2871417410628188,-.417923285049699,.15762498943374112,.3800121062485131,1.19849776193418,.4834097722555354]
        new=[.043272806533963946,.10132800478992698,-.48090334328803847,-.5820625318142996,.2633389229734114,.5611304968935096,1.4317994141607657,.6258263965442388]
        r=self.data["records"][0];r["observation"].update(zip(LIMITS,old))
        self.q["observation"].update(zip(LIMITS,new))
        self.assertFalse(self.lookup("similar")[0])
        rows,audit=self.lookup()
        self.assertEqual(len(rows),1);self.assertTrue(rows[0]["cross_seed"])
        self.assertEqual(len(rows[0]["exceeded_v16_limits"]),5)
        self.assertEqual(rows[0]["mechanism"],"ALIGN_GRASP_ORIENTATION")
        self.assertLess(rows[0]["similarity_penalty"],.05)
        self.assertEqual(audit[0]["status"],"selected_for_ranking")
    def test_real_composite_shapes_both_retrieved(self):
        # Reported seed 2300000 observations and two promoted sequence shapes.
        for k in ("visible","reachable","trajectory"):
            self.q["state"][k]=False;self.q["observation"]["state_"+k]=False
        source=copy.deepcopy(self.q["observation"])
        source.update(zip(LIMITS,[.005424614589333156,.13093173008759784,-.2871417410628188,-.417923285049699,.15762498943374112,.3800121062485131,1.19849776193418,.4834097722555354]))
        self.q["observation"].update(zip(LIMITS,[.043272806533963946,.10132800478992698,-.48090334328803847,-.5820625318142996,.2633389229734114,.5611304968935096,1.4317994141607657,.6258263965442388]))
        composites=[["REACQUIRE_OBJECT","REPLAN_ARM","RETRY_GRASP_YAW_ALIGNED"],
                    ["REDOCK_BASE","REACQUIRE_OBJECT","REPLAN_ARM","RETRY_GRASP_YAW_ALIGNED"]]
        records=[]
        for path in composites:
            body={"scope":self.scope,"cell":self.q["cell"],"state":copy.deepcopy(self.q["state"]),
                  "observation":source,"actions":path,"contracts":[s for s in self.q["available_skills"] if s["name"] in path],"source":{}}
            records.append({"skill_id":"COMPOSITE_"+digest(body)[:24],**body})
        self.data["records"]=records
        self.assertFalse(self.lookup("similar")[0])
        self.assertEqual({tuple(r["actions"]) for r in self.lookup()[0]},{tuple(p) for p in composites})
    def test_unsafe_and_scope_rejected(self):
        for k,v in (("safe",False),("grasped",True),("viewpoint",True)):
            q=copy.deepcopy(self.q);q["state"][k]=v;q["observation"]["state_"+k]=v
            self.assertFalse(lookup(self.data,q,self.transfer,"functional")[0])
        for field,value in (("backend","pybullet"),("family","dock")):
            self.assertFalse(lookup(self.data,self.q,{**self.transfer,field:value},"functional")[0])
        self.q["cell"]=4;self.assertFalse(self.lookup()[0])
    def test_failure_and_missing_geometry(self):
        for value in (None,float("nan"),float("inf"),"0.1"):
            q=copy.deepcopy(self.q);q["observation"]["dock_error_m"]=value
            self.assertFalse(lookup(self.data,q,self.transfer,"functional")[0])
        self.q["observation"]["initial_failure"]="perception"
        self.assertEqual(self.lookup()[1][0]["reason"],"failure_mismatch")
    def test_compilation_and_budget(self):
        for k in ("visible","reachable","trajectory"):
            self.q["state"][k]=False;self.q["observation"]["state_"+k]=False
        self.q["observation"]["dock_error_m"]+=.1
        rows,_=self.lookup();self.assertTrue(rows)
        self.assertTrue(all(r["adapted"] and r["actions"][-1]=="RETRY_GRASP_YAW_ALIGNED" for r in rows))
        self.q["remaining_hard_steps"]=2
        self.assertFalse(self.lookup()[0])
    def test_excluded_action(self):
        self.q["available_skills"]=[s for s in self.q["available_skills"] if s["name"]!="RETRY_GRASP_YAW_ALIGNED"]
        self.q["excluded_failed_actions"]=["RETRY_GRASP_YAW_ALIGNED"]
        self.assertEqual(self.lookup()[1][0]["reason"],"previously_failed_action")
    def case(self):
        c=test_v14.Tests();c.setUp();self.addCleanup(c.doCleanups);return c
    def discover(self,mechanism="INCREASE_APPROACH_CLEARANCE"):
        c=self.case();d=c.root/"discovery";self.cli(c,d,"ollama",mechanism=mechanism)
        lib=c.root/"skills.json"
        with patch("builtins.print"):self.assertEqual(len(promote(d,lib)["promoted"]),1)
        return lib
    def cli(self,case,dataset,provider_name,library=None,seed=2300000,policy="exact",geometry=None,mechanism="INCREASE_APPROACH_CLEARANCE",expected="SUCCESS",deny_llm=False):
        import iam_carp_v09b as engine
        import iam_carp_v17 as entry
        from carp_v15_provider import AutomaticProvider
        from test_v09c import Memory
        case.bot.v09_geometry=lambda r:geometry or {k:.1 for k in LIMITS}
        def transport(url,payload,headers,timeout,local):
            return {"done":True,"done_reason":"stop","message":{"content":json.dumps(
                {"proposals":[proposal(mechanism)],"new_capability_ideas":[]})}}
        def provider(kind,model,timeout,emit,**kwargs):
            if provider_name=="library" or deny_llm:raise AssertionError("LLM called in replay")
            return AutomaticProvider(kind,model,timeout,emit,transport,**kwargs)
        def main():
            def plan(s,b):return engine.rank_plans(s,b,case.scorer,max_depth=5,limit=5)
            result=engine.run_recovery(case.bot,plan,case.mem,Memory(),case.audit,lambda _:None)
            self.assertEqual(result,expected)
        argv=["iam_carp_v17.py","--iam-root",str(case.root),"--dataset",str(dataset),"--provider",provider_name,
              "--assist-after","0","--backend","stub","--seed",str(seed),"--reuse-policy",policy,
              "--arbitration-mode","intent-only","--memory-file",str(case.mem_path)]
        if library:argv+=["--skill-library",str(library)]
        if provider_name!="library":argv+=["--llm-model","mock"]
        with patch.object(engine,"main",main),patch.object(entry,"AutomaticProvider",provider),patch("sys.argv",argv),patch("builtins.print"):entry.main()
        def rows(path,data):path.write_text("".join(json.dumps(x)+"\n" for x in data))
        rows(dataset/"trials.jsonl",[{"metrics":{"success":expected=="SUCCESS","collisions_total":0,"transfers_ok":int(expected=="SUCCESS")}}])
        rows(dataset/"episode_outcomes_v07c.jsonl",[{"episode":"e","cell":3,"initial_failure":"grasp","steps":len(case.bot.rows),"result":expected}])
        rows(dataset/"actions.jsonl",case.bot.rows);rows(dataset/"planner_v09b.jsonl",case.logs)
        case.store.retain([])
        with patch("builtins.print"):return verify(dataset)

    def test_functional_transfer_no_llm_and_audit(self):
        lib=self.discover();before=lib.read_bytes()
        c=self.case();d=c.root/"transfer"
        r=self.cli(c,d,"auto",lib,2300001,"functional",geometry={k:.35 for k in LIMITS},deny_llm=True)
        self.assertEqual(r["functional_library_success"],1)
        self.assertEqual(r["beyond_v16_geometry_success"],1)
        self.assertEqual(r["cross_seed_library_success"],1)
        self.assertEqual(r["llm_calls"],0);self.assertEqual(lib.read_bytes(),before)
        p=d/"assistance_v17.jsonl";events=[json.loads(x) for x in p.read_text().splitlines()]
        next(e for e in events if e["kind"]=="NEEDS_ASSISTANCE")["request"]["routing_reason"]="no_eligible_learned_capability"
        p.write_text("".join(json.dumps(e)+"\n" for e in events))
        with self.assertRaisesRegex(ValueError,"Provider routing mismatch"):verify(d)
    def test_no_match_fallback_and_promotion(self):
        c=self.case();lib=c.root/"empty.json";lib.write_text(json.dumps({"schema":"v15-composites","records":[]}))
        d=c.root/"fallback";before=lib.read_bytes()
        r=self.cli(c,d,"auto",lib,2300001,"functional")
        self.assertEqual(r["fallback_llm_success"],1);self.assertEqual(r["llm_calls"],1)
        self.assertEqual(r["library_selections"],0);self.assertEqual(lib.read_bytes(),before)
        with patch("builtins.print"):receipt=promote(d,lib)
        self.assertEqual(len(receipt["promoted"]),1)
        other=self.case();r2=self.cli(other,other.root/"learned","auto",lib,2300002,"functional",deny_llm=True)
        self.assertEqual(r2["functional_library_success"],1);self.assertEqual(r2["llm_calls"],0)
    def test_safe_failed_library_grasp_routes_to_llm(self):
        lib=self.discover("NOMINAL_GRASP")
        c=self.case();c.bot.fail=True
        r=self.cli(c,c.root/"replan","auto",lib,2300001,"functional")
        self.assertEqual(r["library_selections"],1);self.assertEqual(r["functional_library_success"],0)
        self.assertEqual(r["assisted_replan_requests"],1);self.assertEqual(r["fallback_llm_success"],1)
        self.assertEqual(r["llm_calls"],1)
    def test_unsafe_failure_no_llm(self):
        lib=self.discover()
        c=self.case();c.bot.unsafe=True
        r=self.cli(c,c.root/"unsafe","auto",lib,2300001,"functional",expected="SAFE_STOP",deny_llm=True)
        self.assertEqual(r["llm_calls"],0);self.assertEqual(r["functional_library_success"],0)

if __name__=="__main__":unittest.main(verbosity=2)
