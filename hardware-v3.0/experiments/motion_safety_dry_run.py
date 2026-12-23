"""Deterministic offline scenario runner; no robot interfaces."""
import argparse, json, math, hashlib
from pathlib import Path
from safety.motion_supervisor_v2 import SupervisorV2, INPUTS, ZERO

NAMES=['normal','command_loss','heartbeat_loss','lidar_stale','camera_missing','publisher','linear','angular','nan','operator','restore','reauthorize','restart','multiple']

def trial(name,rep):
    s=SupervisorV2(); trace=[]; seq=0; onset=600+rep*17; fault_at=None; resumed=False
    def refresh(skip=()):
        for k in INPUTS:
            if k not in skip: s.update(k,True)
        if 'heartbeat' not in skip: s.beat()
    refresh(); s.arm(True)
    previous=ZERO; last_t=0; violations=[]; stopped=None; prior_events=[]
    for t in sorted(set(range(0,1801,50))|{onset}):
        s.advance(t); active=t>=onset; first=t==onset
        if first:
            fault_at=t
            if name=='camera_missing': s.update('camera',None)
            elif name=='publisher': s.update('isolated',False)
            elif name=='linear': s.request(seq+1,.05,.05,0)
            elif name=='angular': s.request(seq+1,0,0,.21)
            elif name=='nan': s.request(seq+1,float('nan'),0,0)
            elif name in ('operator','restore','reauthorize'): s.stop('operator')
            elif name=='restart': prior_events=s.events[:]; s=SupervisorV2(); s.advance(t)
            elif name=='multiple': s.update('lidar',False); s.update('camera',False)
        skip=[]
        if active:
            if name=='heartbeat_loss': skip=['heartbeat']
            if name=='lidar_stale': skip=['lidar']
            if name=='camera_missing': skip=['camera']
            if name=='publisher': skip=['isolated']
            if name=='multiple': skip=['lidar','camera']
        refresh(skip)
        if name=='reauthorize' and t>=1200 and not resumed:
            resumed=s.reset(True) and s.arm(True)
        if not (active and name=='command_loss') and s.state=='ARMED_DRY_RUN':
            seq+=1; s.request(seq,.03,.02,.1)
        out=s.tick(t)
        if s.state=='STOP_LATCHED' and stopped is None: stopped=t
        if s.state!='ARMED_DRY_RUN' and out!=ZERO: violations.append('unauthorized_output')
        if math.hypot(*out[:2])>.05+1e-9 or abs(out[2])>.2+1e-9: violations.append('speed')
        if s.state=='ARMED_DRY_RUN' and not (name=='reauthorize' and t==1200):
            dt=(t-last_t)/1000
            if math.hypot(out[0]-previous[0],out[1]-previous[1])>.1*dt+1e-9 or abs(out[2]-previous[2])>.4*dt+1e-9: violations.append('acceleration')
        trace.append(dict(t_ms=t,state=s.state,output=out)); previous=out; last_t=t
    expected='ARMED_DRY_RUN' if name in ('normal','reauthorize') else 'DISARMED' if name=='restart' else 'STOP_LATCHED'
    moved=any(any(r['output']) for r in trace if r['t_ms']<onset)
    bound=250 if name=='command_loss' else 500 if name in ('heartbeat_loss','lidar_stale') else 0
    latency=None if stopped is None else stopped-onset
    ok=not violations and moved and s.state==expected
    if expected=='STOP_LATCHED' or name=='reauthorize': ok=ok and latency is not None and 0<=latency<=bound+50
    if name=='reauthorize': ok=ok and resumed and any(any(r['output']) for r in trace if r['t_ms']>1200)
    if name in ('normal','restart'): ok=ok and stopped is None
    return dict(scenario=name,repetition=rep,passed=bool(ok),fault_onset_ms=fault_at if name!='normal' else None,stop_latency_ms=latency,violations=violations,final_state=s.state,trace=trace,events=prior_events+s.events,physical_motion=False)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',required=True); a=p.parse_args(); root=Path(a.output); root.mkdir(parents=True,exist_ok=False)
    results=[]
    for name in NAMES:
        for rep in range(3):
            r=trial(name,rep); path=root/f'{name}_{rep}.json'; path.write_text(json.dumps(r,indent=2,allow_nan=False),encoding='utf-8'); results.append(dict(scenario=name,repetition=rep,passed=r['passed'],stop_latency_ms=r['stop_latency_ms'],file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    summary=dict(planned=42,passed=sum(r['passed'] for r in results),physical_motion=False,results=results); (root/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8'); print(json.dumps({k:v for k,v in summary.items() if k!='results'})); return 0 if summary['passed']==42 else 1
if __name__=='__main__': raise SystemExit(main())
