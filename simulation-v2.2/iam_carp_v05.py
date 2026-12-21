"""Instrument validated V04 without changing its recovery policy."""
import argparse, json, sys, uuid, time, math
from pathlib import Path
from dataclasses import asdict
import numpy as np
import iam_carp_v04 as v4


def append(path, row):
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(row, allow_nan=False, default=lambda x: x.item() if isinstance(x,np.generic) else str(x))+'\n')


def geometry(robot):
    pose=np.asarray(robot.backend.base_pose(),dtype=float)
    station=robot.session.cell_table(robot.cid)
    nominal=np.asarray(robot.session.model.stations[station],dtype=float)
    target=robot.target
    return {'base_x':float(pose[0]),'base_y':float(pose[1]),'base_yaw':float(pose[2]),
            'dock_error_m':float(np.linalg.norm(pose[:2]-nominal[:2])),
            'dock_yaw_error_rad':float(math.atan2(math.sin(pose[2]-nominal[2]),math.cos(pose[2]-nominal[2]))),
            'target_xyz':None if target is None else np.asarray(target).tolist(),
            'arm_q':np.asarray(robot.backend.arm_q()).tolist()}


def main():
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--dataset',required=True); p.add_argument('--scenario',default='manual')
    args,rest=p.parse_known_args(); out=Path(args.dataset).resolve(); out.mkdir(parents=True,exist_ok=True)
    run=uuid.uuid4().hex; context={'trial':None,'seed':None}; original=v4.IAMAdapter
    class RecordingAdapter(original):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw); self.episode=uuid.uuid4().hex; self.step=0
        def execute(self,a):
            before=self.observe(); geo=geometry(self); t=float(self.backend.t); wall=time.perf_counter(); injected=self.injected; self.step+=1
            error=None
            try: super().execute(a)
            except Exception as exc:
                error=repr(exc); raise
            finally:
                after=self.observe(); ok=bool(error is None and after.safe and self.verify(before,a,after))
                append(out/'actions.jsonl',{'run':run,**context,'scenario':args.scenario,'episode':self.episode,'step':self.step,'cell':self.cid,'action':a.name,'before':asdict(before),'after':asdict(after),'geometry_before':geo,'geometry_after':geometry(self),'verified':ok,'safe_after':after.safe,'injected_action':bool(self.injected and not injected),'injection_mode':self.inject,'sim_seconds':float(self.backend.t)-t,'wall_seconds':time.perf_counter()-wall,'error':error,'last_failure':self.last_failure})
    original_install=v4.install
    def install(*a,**kw):
        from mission import session
        old=session.run_trial
        def trial(s,i,command):
            context.update(trial=i,seed=int(s.args.seed+i))
            result=old(s,i,command)
            append(out/'trials.jsonl',{'run':run,**context,'scenario':args.scenario,'metrics':result[0]})
            return result
        session.run_trial=trial
        original_install(*a,**kw)
    v4.IAMAdapter=RecordingAdapter; v4.install=install
    append(out/'runs.jsonl',{'run':run,'scenario':args.scenario,'argv':rest})
    sys.argv=[sys.argv[0],*rest,'--log',str(out/f'episodes_{run}.jsonl')]
    v4.main()
if __name__=='__main__': main()
