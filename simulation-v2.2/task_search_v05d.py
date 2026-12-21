"""Provisional symbolic beam search; no learned mission-level scores."""
from dataclasses import dataclass
import math
@dataclass(frozen=True)
class State:
    station: str='A'
    held: int=0
    restored: bool=False
    clear: bool=False
    done: bool=False

def search(fraction, relocation, width=8, depth=10, risk_weight=3., initial=None):
    def edges(s):
        if s.done: return
        if s.station=='A' and s.held==0:
            if fraction>0 or s.clear:
                yield 'PICK_TARGET',State('A',3,s.restored,s.clear),1.
            if relocation and not s.restored:
                yield 'NAVIGATE_B',State('B',0,False,False),1.
        if s.station=='B' and s.held==0 and relocation and not s.restored:
            yield 'PICK_BLOCKER',State('B',1),1.
        if s.station=='B' and s.held==1:
            yield 'PLACE_BLOCKER',State('B',0,True),1.
        if s.station=='B' and s.held==0 and s.restored and not s.clear:
            yield 'VERIFY_CLEARANCE',State('B',0,True,True),.1
        if s.station=='B' and s.held==0 and s.clear:
            yield 'NAVIGATE_A',State('A',0,True,True),1.
        if s.station=='A' and s.held==3:
            yield 'TRANSPORT_TARGET',State('B',3,s.restored,s.clear),1.
        if s.station=='B' and s.held==3:
            # Coverage is a heuristic robustness proxy, NOT calibrated probability.
            risk=0. if s.clear else -math.log(max(fraction,1e-6))
            yield 'PLACE_TARGET',State('B',0,s.restored,s.clear,True),1.+risk_weight*risk
    beam=[(0.,(),initial or State())]; goals=[]
    for _ in range(depth):
        nxt=[]
        for cost,path,s in beam:
            for action,t,c in edges(s):
                item=(cost+c,path+(action,),t)
                (goals if t.done else nxt).append(item)
        beam=sorted(nxt,key=lambda x:x[0])[:width]
        if not beam: break
    return [{'cost':c,'skills':list(p),'strategy':'restore_nominal' if 'PICK_BLOCKER' in p else 'adjust'} for c,p,_ in sorted(goals,key=lambda x:x[0])]
