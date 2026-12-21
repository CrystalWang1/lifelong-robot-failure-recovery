"""Stratified scene sampling; unchanged V05D execution and safety."""
import sys
import numpy as np
import iam_carp_v05d as previous
import iam_carp_v05c3 as scenes
import iam_carp_v05c4d1 as dest

def count_free(model, boxes):
    from mission.arm_safety import box_T, obb_aabb, obb_overlap
    half=np.asarray(model.cell_size)/2
    R=boxes[3][:3,:3]; x0,y0,x1,y1=model.table_aabb['B']; n=0
    for p in dest.candidates(model.dest3):
        T=box_T(p,R); lo,hi=obb_aabb(T,half)
        if lo[0]<x0 or lo[1]<y0 or hi[0]>x1 or hi[1]>y1: continue
        if not any(obb_overlap(T,half,B,half,margin=.002) for k,B in boxes.items() if k!=3): n+=1
    return n

def family(n):
    return 'blocked' if n==0 else 'constrained' if n<=20 else 'partial' if n<161 else 'clear'

def main():
    scenario=sys.argv[sys.argv.index('--scenario')+1]
    if scenario in ('partial','constrained','blocked'):
        def choose(model,draw,policy,limit=500):
            if policy!='valid': raise ValueError('Stratified sampling requires valid scenes')
            for i in range(1,limit+1):
                offsets=draw(); boxes,outside,pairs=scenes.assess(model,offsets)
                if outside or pairs: continue
                n=count_free(model,boxes)
                if family(n)==scenario:
                    print(f'[V06A STRATUM] {scenario} free={n} draws={i}',flush=True)
                    return offsets,boxes,outside,pairs,i
            raise RuntimeError(f'No {scenario} scene in {limit} draws')
        scenes.choose=choose
    previous.run()
if __name__=='__main__': main()
