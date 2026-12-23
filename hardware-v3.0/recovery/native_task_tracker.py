"""Conservative advisory task tracking; monotonic receipt times only."""
class Tracker:
    def __init__(self):
        self.reset(None)
    def reset(self, identity):
        self.identity=identity; self.goal=None; self.status=None; self.stamp=None; self.feedback=None; self.attempts=0; self.conflict=False
    def status_update(self, entries, now):
        active=[(g,s) for g,s in entries if s in (1,2,3)]
        if len(active)>1 or len({g for g,s in entries})!=len(entries):
            self.conflict=True; return
        if self.conflict: return
        if active:
            g,s=active[0]
            if self.goal!=g:
                self.goal=g; self.feedback=None; self.attempts=0
            elif self.status in (4,5,6) or (self.status==3 and s!=3):
                self.conflict=True; return
            self.status=s; self.stamp=now
        elif self.goal is not None:
            matches=[s for g,s in entries if g==self.goal and s in (4,5,6)]
            if matches:
                if self.status in (4,5,6) and self.status!=matches[0]: self.conflict=True; return
                self.status=matches[0]; self.stamp=now
            else: self.goal=None; self.status=None; self.feedback=None
    def feedback_update(self, goal, count, now):
        if goal!=self.goal or self.status not in (1,2,3): return
        if count<0 or (self.feedback is not None and count<self.feedback[1]):
            self.conflict=True; return
        if self.feedback is not None: self.attempts+=count-self.feedback[1]
        self.feedback=(now,count)
    def assess(self, now, freshness=2.0):
        if self.conflict or self.goal is None or self.stamp is None: return 'NATIVE_UNKNOWN'
        if self.status in (4,5,6):
            return {4:'NATIVE_TASK_SUCCEEDED',5:'NATIVE_CANCELED',6:'NATIVE_UNSUCCESSFUL'}[self.status] if 0<=now-self.stamp<=freshness else 'NATIVE_UNKNOWN'
        if self.status==3: return 'NATIVE_CANCELING' if 0<=now-self.stamp<=freshness else 'NATIVE_UNKNOWN'
        if self.feedback is None or not 0<=now-self.feedback[0]<=freshness: return 'NATIVE_UNKNOWN'
        return 'NATIVE_EXECUTING'
