"""V08A1: persistent memory injected into existing V07C/D recovery loop."""
import argparse,sys,hashlib,json
from pathlib import Path
from carp_v08a1_memory import AdaptiveExperienceMemory

def main():
    p=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    p.add_argument('--memory-file',type=Path,required=True)
    p.add_argument('--memory-capacity',type=int,default=100)
    p.add_argument('--sequential-burst',action='store_true')
    a,rest=p.parse_known_args()
    def value(k,default=None):return rest[rest.index(k)+1] if k in rest else default
    import iam_carp_v07c as c
    import iam_carp_v04 as v4
    if a.sequential_burst:
        from carp_v07d_skills import make_adapter
        c.make_adapter=make_adapter
    family=value('--scenario');policy=value('--recovery-policy')
    if a.sequential_burst and family!='perception':p.error('Sequential burst scope is perception only')
    scope={'family':family,'policy':policy,'burst':'sequential9' if a.sequential_burst else 'original','backend':value('--backend'),'version':'0.8A1'}
    # Bind the memory to the existing planner prior and implementation.
    here=Path(__file__).resolve().parent
    scope['hashes']={n:hashlib.sha256((here/n).read_bytes()).hexdigest() for n in ['model.json','carp.py','iam_carp_v04.py','carp_v07a_skills.py','carp_v07d_skills.py','iam_carp_v07c.py','carp_v08a1_memory.py','iam_carp_v08a1.py']}
    memory=AdaptiveExperienceMemory(a.memory_file.resolve(),scope,a.memory_capacity)
    before=len(memory.records)
    v4.Memory=lambda *args,**kwargs:memory
    sys.argv=[sys.argv[0],*rest]
    try:c.main()
    finally:
        print('[V08A1 MEMORY]',json.dumps({'before':before,'after':len(memory.records),'file':str(memory.path)}),flush=True)
if __name__=='__main__':main()
