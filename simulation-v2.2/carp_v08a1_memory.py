"""Bounded persistent action memory; single writer, sequential missions only."""
import json, math, os, tempfile
from pathlib import Path
from dataclasses import asdict

class AdaptiveExperienceMemory:
    def __init__(self,path,scope,capacity=100):
        self.path=Path(path); self.scope=scope; self.capacity=capacity
        if not 1<=capacity<=10000: raise ValueError('Invalid capacity')
        self._records=[]
        if self.path.exists():
            data=json.loads(self.path.read_text(encoding='utf-8'))
            if data['schema']!=1 or data['scope']!=scope or data['capacity']!=capacity: raise ValueError('Memory configuration mismatch')
            self._records=data['records']
            if len(self._records)>capacity: raise ValueError('Memory exceeds capacity')
            for r in self._records:
                if type(r['ok']) is not bool or not all(math.isfinite(float(v)) for v in r['state'].values()): raise ValueError('Invalid memory record')
    @property
    def records(self):
        """Maintain the original carp.Memory tuple API, including after reload.

        JSON dictionaries are an internal persistence detail. In particular,
        iam_carp_v04.install unpacks and serializes each public record.
        """
        from carp import State, Skill
        return [(State(**r['state']), Skill(**r['action']),
                 State(**r['after']), r['ok']) for r in self._records]

    def retain(self,s,a,after,ok):
        # Unsafe outcomes are failures, never positive evidence.
        record={'state':asdict(s),'action':asdict(a),'after':asdict(after),'ok':bool(ok and after.safe)}
        records=(self._records+[record])[-self.capacity:]
        self.path.parent.mkdir(parents=True,exist_ok=True)
        fd,tmp=tempfile.mkstemp(dir=self.path.parent,prefix='.aem-',suffix='.tmp')
        try:
            with os.fdopen(fd,'w',encoding='utf-8') as f:
                json.dump({'schema':1,'scope':self.scope,'capacity':self.capacity,'records':records},f,allow_nan=False);f.flush();os.fsync(f.fileno())
            os.replace(tmp,self.path)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
        self._records=records
    def score(self,s,a,p):
        if not math.isfinite(p) or not 0<=p<=1: raise ValueError('Invalid prior')
        x=asdict(s); action=asdict(a); total=positive=0.
        for r in self._records:
            if r['action']!=action or r['state'].keys()!=x.keys():continue
            d=sum(abs(float(v)-float(r['state'][k])) for k,v in x.items())/len(x)
            w=max(0.,1-5*d);total+=w;positive+=w*r['ok']
        return (8*p+positive)/(8+total)
