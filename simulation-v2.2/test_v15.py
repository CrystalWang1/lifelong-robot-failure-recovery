"""Mock API and robot integration; no live physics."""
import json, unittest, copy
from unittest.mock import patch
from test_v141 import request
import test_v14
from carp_v15_capabilities import parse_capabilities, expand, rank, available, MECHANISMS
from carp_v15_provider import AutomaticProvider, project_request
from carp_v15_library import promote,load_registry,matches
from verify_v15 import verify

def proposal(mechanism="INCREASE_APPROACH_CLEARANCE",supports=None):
    return {"hypothesis":"orientation_mismatch","mechanism":mechanism,"supports":supports or []}

def canonical(req,ps,ideas=None):
    return json.dumps({"request_id":req["request_id"],"proposals":ps,"new_capability_ideas":ideas or []})

class Tests(unittest.TestCase):
    def setUp(self):
        self.req=request()
        self.req["provider"]="ollama"
        self.req["state"].update(visible=False,reachable=False,trajectory=False)
        self.req["candidates"]=[]
    def test_semantic_projection_no_robot_names_or_reference(self):
        p=project_request(self.req)
        text=json.dumps(p)
        for s in self.req["available_skills"]:self.assertNotIn('"'+s["name"]+'"',text)
        self.assertNotIn("candidates",p)
        self.assertNotIn("skills",p)
        self.assertIn("ALIGN_GRASP_ORIENTATION",text)
    def test_one_to_many_capability_expansion(self):
        ps,ideas=parse_capabilities(canonical(self.req,[proposal(supports=["REFRESH_TARGET_POSITION"])],["Inspect from alternate angle"]),self.req)
        ex=expand(self.req,ps)
        self.assertEqual(len(ex),4)
        self.assertEqual({r["actions"][-1] for r in ex},{"RETRY_GRASP_HIGH","RETRY_GRASP_HIGHER"})
        self.assertEqual(ideas,["Inspect from alternate angle"])
    def test_unavailable_mechanism_rejected(self):
        self.req["available_skills"]=[r for r in self.req["available_skills"] if r["name"]!="RETRY_GRASP_YAW_ALIGNED"]
        with self.assertRaises(ValueError):parse_capabilities(canonical(self.req,[proposal("ALIGN_GRASP_ORIENTATION")]),self.req)
    def test_unknown_names_and_code_rejected(self):
        for m in ("MOVE_JOINTS","RETRY_GRASP"):
            with self.assertRaises(ValueError):parse_capabilities(canonical(self.req,[proposal(m)]),self.req)
    def test_unsupported_ideas_not_executed(self):
        ps,ideas=parse_capabilities(canonical(self.req,[],["Novel unsupported action"]),self.req)
        self.assertEqual(expand(self.req,ps),[])
        self.assertTrue(ideas)
    def test_duplicate_proposals(self):
        with self.assertRaises(ValueError):parse_capabilities(canonical(self.req,[proposal(),proposal()]),self.req)
    def test_api_schema_strict_semantic_output(self):
        events=[]
        def transport(url,payload,headers,timeout,local):
            p=json.loads(payload["messages"][-1]["content"])
            self.assertNotIn("skills",p)
            self.assertIn("proposals",payload["format"]["properties"])
            return {"done":True,"done_reason":"stop","message":{"content":json.dumps({"proposals":[proposal()],"new_capability_ideas":[]})}}
        with patch("builtins.print"):
            reply=AutomaticProvider("ollama","mock",120,events.append,transport)(self.req)
        self.assertEqual(parse_capabilities(reply,self.req)[0],[proposal()])
        self.assertEqual(events[-1]["proposals"],[proposal()])
    def _cli(self,case,dataset,provider_name,library=None):
        import iam_carp_v09b as engine
        import iam_carp_v15 as entry
        from test_v09c import Memory
        def transport(url,payload,headers,timeout,local):
            return {"done":True,"done_reason":"stop","message":{"content":json.dumps({
                "proposals":[proposal()],"new_capability_ideas":["Inspect from another viewpoint"]})}}
        def provider(kind,model,timeout,emit,**kwargs):
            if provider_name=="library":raise AssertionError("LLM called for library replay")
            return AutomaticProvider(kind,model,timeout,emit,transport,**kwargs)
        def main():
            def plan(s,b):return engine.rank_plans(s,b,case.scorer,max_depth=5,limit=5)
            result=engine.run_recovery(case.bot,plan,case.mem,Memory(),case.audit,lambda _:None)
            self.assertEqual(result,"SUCCESS")
        argv=["iam_carp_v15.py","--iam-root",str(case.root),"--dataset",str(dataset),
              "--provider",provider_name,"--assist-after","0","--backend","stub",
              "--arbitration-mode","intent-only","--memory-file",str(case.mem_path)]
        if library is not None:argv+=["--skill-library",str(library)]
        else:argv+=["--llm-model","mock"]
        with patch.object(engine,"main",main),patch.object(entry,"AutomaticProvider",provider),patch("sys.argv",argv),patch("builtins.print"):entry.main()
        def rows(path,data):path.write_text("".join(json.dumps(x)+"\n" for x in data))
        rows(dataset/"trials.jsonl",[{"metrics":{"success":True,"collisions_total":0,"transfers_ok":1}}])
        rows(dataset/"episode_outcomes_v07c.jsonl",[{"episode":"e","cell":3,"initial_failure":"grasp","steps":len(case.bot.rows),"result":"SUCCESS"}])
        rows(dataset/"actions.jsonl",case.bot.rows);rows(dataset/"planner_v09b.jsonl",case.logs)
        case.store.retain([])
        with patch("builtins.print"):return verify(dataset)
    def test_discovery_promotion_exact_replay(self):
        case=test_v14.Tests();case.setUp();self.addCleanup(case.doCleanups)
        d=case.root/"discover";r=self._cli(case,d,"ollama")
        self.assertEqual(r["raw_llm_capability_proposals"],1)
        self.assertEqual(r["grounded_intents"],1)
        self.assertEqual(r["unimplemented_capability_ideas_logged"],1)
        self.assertEqual(r["llm_derived_selections"],1)
        lib=case.root/"skills.json"
        with patch("builtins.print"):receipt=promote(d,lib)
        self.assertEqual(len(receipt["promoted"]),1)
        data=load_registry(lib);self.assertEqual(len(data["records"]),1)
        # Replay with fresh memory and new dataset, same simulator scope.
        other=test_v14.Tests();other.setUp();self.addCleanup(other.doCleanups)
        d2=other.root/"reuse";r2=self._cli(other,d2,"library",lib)
        self.assertEqual(r2["llm_calls"],0)
        self.assertEqual(r2["library_selections"],1)
        self.assertEqual(r2["library_reuse_success"],1)
        self.assertEqual(r2["llm_derived_selections"],0)
        self.assertEqual(r2["raw_llm_capability_proposals"],0)
        # Different seed / changed observation cannot match a stored macro.
        events=[json.loads(l) for l in (d2/"assistance_v15.jsonl").read_text().splitlines()]
        req=next(x["request"] for x in events if x["kind"]=="NEEDS_ASSISTANCE")
        scope=data["records"][0]["scope"]
        self.assertFalse(matches(data,req,{**scope,"seed":scope["seed"]+1}))
        altered=copy.deepcopy(req); key=next(k for k,v in altered["observation"].items() if type(v) is float)
        altered["observation"][key]+=1.
        self.assertFalse(matches(data,altered,scope))
        # Modified on-disk library evidence fails identity check.
        data["records"][0]["actions"][-1]="RETRY_GRASP"
        lib.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,"registry identity"):load_registry(lib)
    def test_promote_existing_v146_dataset(self):
        import iam_carp_v09b as engine
        import iam_carp_v146 as entry
        from carp_v146_provider import AutomaticProvider as OldProvider
        from test_v09c import Memory
        case=test_v14.Tests();case.setUp();self.addCleanup(case.doCleanups)
        d=case.root/"v146"
        def transport(url,payload,headers,timeout,local):
            return {"done":True,"done_reason":"stop","message":{"content":'{"alternatives":[["RETRY_GRASP_HIGH"]]}' }}
        def provider(kind,model,timeout,emit,**kwargs):return OldProvider(kind,model,timeout,emit,transport,**kwargs)
        def main():
            def plan(s,b):return engine.rank_plans(s,b,case.scorer,max_depth=5,limit=5)
            self.assertEqual(engine.run_recovery(case.bot,plan,case.mem,Memory(),case.audit,lambda _:None),"SUCCESS")
        argv=["iam_carp_v146.py","--iam-root",str(case.root),"--dataset",str(d),
              "--provider","ollama","--llm-model","mock","--assist-after","0","--backend","stub",
              "--candidate-context","hidden","--arbitration-mode","intent-only","--memory-file",str(case.mem_path)]
        with patch.object(engine,"main",main),patch.object(entry,"AutomaticProvider",provider),patch("sys.argv",argv),patch("builtins.print"):entry.main()
        def rows(path,data):path.write_text("".join(json.dumps(x)+"\n" for x in data))
        rows(d/"trials.jsonl",[{"metrics":{"success":True,"collisions_total":0,"transfers_ok":1}}])
        rows(d/"episode_outcomes_v07c.jsonl",[{"episode":"e","cell":3,"initial_failure":"grasp","steps":len(case.bot.rows),"result":"SUCCESS"}])
        rows(d/"actions.jsonl",case.bot.rows);rows(d/"planner_v09b.jsonl",case.logs)
        case.store.retain([])
        lib=case.root/"skills.json"
        with patch("builtins.print"):receipt=promote(d,lib)
        self.assertEqual(len(receipt["promoted"]),1)
        self.assertEqual(load_registry(lib)["records"][0]["source"]["version"],"1.4.6")
        # Promotion is idempotent for the same evidence.
        with patch("builtins.print"):self.assertFalse(promote(d,lib)["promoted"])
        other=test_v14.Tests();other.setUp();self.addCleanup(other.doCleanups)
        self.assertEqual(self._cli(other,other.root/"from146","library",lib)["library_reuse_success"],1)
    def test_expansion_audit_tamper(self):
        case=test_v14.Tests();case.setUp();self.addCleanup(case.doCleanups)
        d=case.root/"discover";self._cli(case,d,"ollama")
        path=d/"assistance_v15.jsonl";events=[json.loads(x) for x in path.read_text().splitlines()]
        next(x for x in events if x["kind"]=="ASSIST_CAPABILITIES")["expansions"]=[]
        path.write_text("".join(json.dumps(x)+"\n" for x in events))
        with self.assertRaisesRegex(ValueError,"Capability grounding mismatch"):verify(d)

if __name__=="__main__":unittest.main(verbosity=2)
