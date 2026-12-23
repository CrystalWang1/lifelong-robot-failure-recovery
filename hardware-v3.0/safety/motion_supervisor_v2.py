"""Offline policy only. Times are simulated integer milliseconds."""
import json
import math
from pathlib import Path

ZERO = (0., 0., 0.)
INPUTS = ('lidar', 'camera', 'localization', 'isolated', 'obstacle_clear')
CAPS = dict(linear_speed=.05, angular_speed=.2, linear_acceleration=.1,
            angular_acceleration=.4, command_timeout=.25, heartbeat_timeout=.5,
            health_timeout=.5, tick_period=.05)

class SupervisorV2:
    def __init__(self, limits=None):
        self.limits = dict(limits if limits is not None else json.loads((Path(__file__).resolve().parents[1]/'config/motion_safety_limits_v2.json').read_text()))
        if set(self.limits) != set(CAPS)|{'physical_motion_enabled'} or self.limits['physical_motion_enabled'] is not False:
            raise ValueError('invalid configuration')
        for k, cap in CAPS.items():
            v = self.limits[k]
            if type(v) not in (int,float) or not math.isfinite(v) or not 0 < v <= cap:
                raise ValueError(k)
        self.state='DISARMED'; self.now=0; self.health={}; self.heartbeat=None
        self.command=None; self.sequence=-1; self.output=ZERO; self.last_tick=0; self.events=[]
        self.log('startup')
    def log(self, reason):
        self.events.append(dict(t_ms=self.now,state=self.state,reason=reason,output=self.output,physical_motion=False))
    def stop(self, reason):
        self.state='STOP_LATCHED'; self.output=ZERO; self.command=None; self.log(reason); return False
    def faults(self):
        f=[]
        for k in INPUTS:
            v=self.health.get(k)
            if v is None or v[1] is not True: f.append(k+'_unhealthy')
            elif self.now-v[0]>=1000*self.limits['health_timeout']: f.append(k+'_stale')
        if self.heartbeat is None or self.now-self.heartbeat>=1000*self.limits['heartbeat_timeout']: f.append('heartbeat_expired')
        return f
    def advance(self,t):
        if type(t) is not int or t<self.now: return self.stop('invalid_clock')
        self.now=t
        if self.state=='ARMED_DRY_RUN':
            f=self.faults()
            if self.command is None or t-self.command[0]>=1000*self.limits['command_timeout']: f.append('command_expired')
            if f: return self.stop('|'.join(f))
        return True
    def update(self,k,value):
        if k not in INPUTS: return self.stop('unknown_health_input')
        self.health[k]=(self.now,value is True)
        if self.state=='ARMED_DRY_RUN' and value is not True: return self.stop(k+'_unhealthy')
        return value is True
    def beat(self): self.heartbeat=self.now
    def arm(self,authorized=False):
        if self.state!='DISARMED' or authorized is not True or self.faults(): self.log('arm_rejected'); return False
        self.state='ARMED_DRY_RUN'; self.command=(self.now,ZERO); self.last_tick=self.now; self.log('armed'); return True
    def reset(self,authorized=False):
        if self.state!='STOP_LATCHED' or authorized is not True or self.faults(): self.log('reset_rejected'); return False
        self.state='DISARMED'; self.command=None; self.log('reset'); return True
    def request(self,seq,x,y,w):
        if self.state!='ARMED_DRY_RUN': self.log('request_rejected'); return False
        if self.faults(): return self.stop('|'.join(self.faults()))
        if type(seq) is not int or seq<=self.sequence: return self.stop('invalid_sequence')
        if not all(type(v) in (int,float) and math.isfinite(v) for v in (x,y,w)): return self.stop('invalid_command')
        if math.hypot(x,y)>self.limits['linear_speed']: return self.stop('linear_limit')
        if abs(w)>self.limits['angular_speed']: return self.stop('angular_limit')
        self.sequence=seq; self.command=(self.now,(x,y,w)); return True
    def tick(self,t):
        if not self.advance(t) or self.state!='ARMED_DRY_RUN': return ZERO
        dt=min((t-self.last_tick)/1000,self.limits['tick_period']); self.last_tick=t
        x,y,w=self.command[1]; a,b,c=self.output; d=math.hypot(x-a,y-b)
        f=min(1.,self.limits['linear_acceleration']*dt/d) if d else 1.
        dw=self.limits['angular_acceleration']*dt
        self.output=(a+(x-a)*f,b+(y-b)*f,c+max(-dw,min(dw,w-c))); self.log('tick'); return self.output
