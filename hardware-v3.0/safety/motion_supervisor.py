"""Offline policy prototype. No ROS, network, or actuator interface."""
import math
import json
from pathlib import Path

class Supervisor:
    def __init__(self):
        self.limits=json.loads((Path(__file__).resolve().parents[1]/'config/motion_safety_limits.json').read_text())
        self.state='DISARMED'; self.now=0.; self.health=None; self.heartbeat=None; self.command=None; self.last=(0.,0.,0.); self.last_tick=0.; self.events=[]
    def log(self, reason):
        self.events.append(dict(time=self.now,state=self.state,reason=reason,simulated_output=self.last,physical_motion=False))
    def stop(self, reason):
        self.state='STOP_LATCHED'; self.last=(0.,0.,0.); self.command=None; self.log(reason); return False
    def advance(self,t):
        if not isinstance(t,(int,float)) or isinstance(t,bool) or not math.isfinite(t) or t<self.now:
            return self.stop('invalid_clock')
        self.now=t
        if self.state=='ARMED_DRY_RUN':
            if not self.ready(): return self.stop('health_or_heartbeat_invalid')
            if self.command is None or t-self.command[0]>=self.limits['command_timeout']: return self.stop('command_expired')
        return True
    def ready(self):
        return self.health is not None and self.health[1] and self.now-self.health[0]<self.limits['health_timeout'] and self.heartbeat is not None and self.now-self.heartbeat<self.limits['heartbeat_timeout']
    def update_health(self, *, lidar, localization, isolated, obstacle_clear):
        self.health=(self.now,all(v is True for v in (lidar,localization,isolated,obstacle_clear)))
        if self.state=='ARMED_DRY_RUN' and not self.health[1]: return self.stop('unsafe_health')
        return self.health[1]
    def beat(self): self.heartbeat=self.now
    def arm(self, authorized=False):
        if self.state!='DISARMED' or authorized is not True or not self.ready(): self.log('arm_rejected'); return False
        self.state='ARMED_DRY_RUN'; self.command=(self.now,(0.,0.,0.)); self.last_tick=self.now; self.log('armed_simulation'); return True
    def reset(self, authorized=False):
        if self.state!='STOP_LATCHED' or authorized is not True or not self.ready(): return False
        self.state='DISARMED'; self.command=None; self.log('manual_reset'); return True
    def request(self,x,y,w):
        if self.state!='ARMED_DRY_RUN': self.log('disarmed_request'); return False
        if not self.ready(): return self.stop('health_or_heartbeat_invalid')
        if not all(type(v) in (int,float) and math.isfinite(v) for v in (x,y,w)): return self.stop('invalid_command')
        if math.hypot(x,y)>self.limits['linear_speed'] or abs(w)>self.limits['angular_speed']: return self.stop('speed_limit')
        self.command=(self.now,(x,y,w)); return True
    def tick(self,t):
        if not self.advance(t) or self.state!='ARMED_DRY_RUN': return (0.,0.,0.)
        dt=min(t-self.last_tick,self.limits['tick_period']); self.last_tick=t
        x,y,w=self.command[1]; a,b,c=self.last; dx,dy=x-a,y-b; d=math.hypot(dx,dy); lim=self.limits['linear_acceleration']*dt
        f=min(1.,lim/d) if d else 1.; dw=self.limits['angular_acceleration']*dt
        self.last=(a+dx*f,b+dy*f,c+max(-dw,min(dw,w-c))); self.log('simulated_tick'); return self.last
