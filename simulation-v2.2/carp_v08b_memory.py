"""Bounded, checkpoint-level verified experience; no model updates."""
import json, math, os
from pathlib import Path
SCALES={'dock_error_m':.05,'dock_yaw_error_rad':.25,'grasp_yaw_error_rad':.3,'object_displacement_norm':.3,'nearest_aabb_gap_norm':.3,'nearest_center_norm':.3,'tcp_grasp_distance_norm':.3}
class StrategyMemory:
    def __init__(self,path,scope,enabled=True):
        self.path=Path(path); self.scope=scope; self.enabled=enabled; self.records=[]
        if enabled and self.path.exists():
            d=json.loads(self.path.read_text());
            if d['scope']!=scope: raise ValueError('Memory scope mismatch')
            self.records=d['records'][-100:]
    def estimate(self,family,strategy,obs,p,t):
        wsum=ysum=tsum=0.
        for r in self.records:
            if r['family']!=family or r['strategy']!=strategy: continue
            old=r['observation']
            if old.get('initial_failure')!=obs.get('initial_failure') or any(old.get(k)!=obs.get(k) for k in obs if k.startswith('state_')): continue
            ds=[]
            for k,scale in SCALES.items():
                x,y=obs.get(k),old.get(k)
                if x is not None and y is not None and math.isfinite(float(x)) and math.isfinite(float(y)): ds.append(abs(float(x)-float(y))/scale)
            if len(ds)<4: continue
            w=math.exp(-sum(ds)/len(ds)); wsum+=w; ysum+=w*r['success']; tsum+=w*r['seconds']
        return {'p':(8*p+ysum)/(8+wsum),'t':(8*t+tsum)/(8+wsum),'weight':wsum}
    def retain(self,rows):
        if not self.enabled:return
        self.records=(self.records+rows)[-100:]
        self.path.parent.mkdir(parents=True,exist_ok=True)
        tmp=self.path.with_suffix('.tmp');tmp.write_text(json.dumps({'scope':self.scope,'records':self.records},allow_nan=False));os.replace(tmp,self.path)
