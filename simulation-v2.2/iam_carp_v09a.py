"""V09A live registry validation + shadow plan previews, existing V08B control."""
import json,sys
from pathlib import Path
from carp_v09a_registry import bind,previews,state_flags,RegistryError

def append(path,row):
    with path.open("a",encoding="utf-8") as f:f.write(json.dumps(row,allow_nan=False)+"\n")

def guard_adapter(base,family,audit):
    class RegistryAdapter(base):
        def available_skills(self):
            offers=list(super().available_skills())
            try: registered=bind(offers,family)
            except RegistryError as exc:
                audit({"kind":"registry_error","episode":self.episode,"reason":str(exc)})
                raise
            state=state_flags(self.observe())
            key=(self.step,tuple(state.items()),tuple((b.name,b.preconditions) for b in registered))
            if getattr(self,"_registry_key",None)!=key:
                self._registry_key=key
                audit({"kind":"offer","episode":self.episode,"cell":self.cid,"step":self.step,
                      "state":state,"skills":[b.describe() for b in registered]})
            return offers   # Preserve existing ordering, legacy execution and policy.
    return RegistryAdapter

def main():
    import iam_carp_v07c as c
    import iam_carp_v08b as b
    import iam_carp_v04 as v4
    def value(flag):return sys.argv[sys.argv.index(flag)+1]
    root=Path(value("--dataset")).resolve();root.mkdir(parents=True,exist_ok=True)
    family=value("--scenario");audit=lambda row:append(root/"registry_v09a.jsonl",row)
    original=c.make_checkpoint_adapter
    def make(*args,**kwargs):return guard_adapter(original(*args,**kwargs),family,audit)
    c.make_checkpoint_adapter=make
    generate=v4.IAMPlanner.generate
    def generate_with_registry(self,s,goal,skills):
        offers=list(skills)
        try:
            registered=bind(offers,family)
            candidates=previews(s,registered,max_depth=self.depth,limit=5)
        except RegistryError as exc:
            audit({"kind":"registry_error","reason":str(exc)});raise
        selected=generate(self,s,goal,offers)
        row={"kind":"plan","state":state_flags(s),"offered":[x.name for x in registered],
             "preview_candidates":candidates,"executing_v08b_plan":[x.name for x in selected]}
        audit(row)
        print("[V09A REGISTRY]",json.dumps({"offers":row["offered"],
              "preview_count":len(candidates),"executing":row["executing_v08b_plan"]}),flush=True)
        return selected   # Shadow preview is NOT an executing plan.
    v4.IAMPlanner.generate=generate_with_registry
    b.main()

if __name__=="__main__":main()
