"""Observation-only state machine. All times are local monotonic receipt times."""
import math

UNKNOWN = "NATIVE_UNKNOWN"
INACTIVE = "NATIVE_INACTIVE"
EXECUTING = "NATIVE_EXECUTING"
CANCELING = "NATIVE_CANCELING"
TERMINAL = {4: "NATIVE_TASK_SUCCEEDED", 5: "NATIVE_CANCELED", 6: "NATIVE_UNSUCCESSFUL"}
ACTIVE = {1, 2, 3}


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


class Tracker:
    def __init__(self):
        self.reset(None)

    def reset(self, identity):
        self.identity = identity
        self.goal = self.status = self.status_at = self.terminal_at = None
        self.feedback_at = self.counter = self.last_at = None
        self.attempts = 0
        self.conflict = None
        self.empty_at = None
        self.seen_terminal = set()

    def _time(self, now):
        if not finite(now) or (self.last_at is not None and now < self.last_at):
            self.conflict = "nonmonotonic_receipt"
            return False
        self.last_at = now
        return self.identity is not None and not self.conflict

    def status_update(self, entries, now):
        if not self._time(now):
            return
        entries = list(entries)
        if any(not isinstance(g, str) or not g or type(s) is not int or s not in range(1, 7)
               for g, s in entries) or len({g for g, _ in entries}) != len(entries):
            self.conflict = "invalid_or_duplicate_status"
            return
        active = [(g, s) for g, s in entries if s in ACTIVE]
        if len(active) > 1:
            self.conflict = "multiple_active_goals"
            return
        by_id = dict(entries)
        if self.goal is not None and self.status in ACTIVE:
            incoming = by_id.get(self.goal)
            if incoming is None or (incoming in ACTIVE and active and active[0][0] != self.goal):
                self.conflict = "active_goal_disappeared"
                return
            if incoming < self.status or (self.status == 3 and incoming == 4):
                self.conflict = "status_regression"
                return
            if incoming in TERMINAL:
                self.status = incoming
                self.terminal_at = now
                self.status_at = now
                self.seen_terminal.add(self.goal)
        elif self.goal is not None and self.status in TERMINAL:
            incoming = by_id.get(self.goal)
            if incoming is not None and incoming != self.status:
                self.conflict = "terminal_changed"
                return
        for g, s in entries:
            if s in TERMINAL:
                self.seen_terminal.add(g)
        if active:
            g, s = active[0]
            if g in self.seen_terminal:
                self.conflict = "terminal_goal_reappeared"
                return
            if self.goal != g:
                self.goal = g
                self.feedback_at = self.counter = self.terminal_at = None
                self.attempts = 0
            self.status = s
            self.status_at = now
            self.empty_at = None
        elif self.goal is None and not entries:
            self.empty_at = now
        elif self.goal is None:
            # A retained terminal snapshot is not a locally observed transition.
            self.empty_at = None

    def feedback_update(self, goal, count, now):
        if not self._time(now) or goal != self.goal or self.status not in ACTIVE:
            return
        if type(count) is not int or count < 0 or (self.counter is not None and count < self.counter):
            self.conflict = "invalid_or_regressing_recovery_counter"
            return
        if self.counter is not None:
            self.attempts += count - self.counter
        self.counter = count
        self.feedback_at = now

    def view(self, now, feedback_freshness=2.0, terminal_freshness=2.0):
        state, reason = UNKNOWN, "no_current_goal_evidence"
        def fresh(at, limit):
            return at is not None and finite(now) and 0 <= now - at <= limit
        if self.conflict:
            reason = self.conflict
        elif self.identity is None or not finite(now) or (self.last_at is not None and now < self.last_at):
            reason = "no_continuous_identity_or_invalid_time"
        elif self.status in TERMINAL:
            if fresh(self.terminal_at, terminal_freshness):
                state, reason = TERMINAL[self.status], "observed_active_to_terminal"
            else:
                reason = "terminal_evidence_expired"
        elif self.status == 3:
            if fresh(self.status_at, feedback_freshness) or fresh(self.feedback_at, feedback_freshness):
                state, reason = CANCELING, "observed_canceling"
            else:
                reason = "canceling_evidence_expired"
        elif self.status == 2 and fresh(self.feedback_at, feedback_freshness):
            state, reason = EXECUTING, "matching_fresh_feedback"
        elif self.status in ACTIVE:
            reason = "active_goal_without_fresh_execution_evidence"
        elif fresh(self.empty_at, feedback_freshness):
            state, reason = INACTIVE, "recent_explicit_empty_status"
        return dict(state=state, reason=reason, goal_id=self.goal, status_code=self.status,
                    active_goal_observed=self.status in ACTIVE, status_received_sec=self.status_at,
                    terminal_received_sec=self.terminal_at, feedback_received_sec=self.feedback_at,
                    recovery_counter=self.counter, recovery_counter_increase=self.attempts,
                    conflict=self.conflict)
