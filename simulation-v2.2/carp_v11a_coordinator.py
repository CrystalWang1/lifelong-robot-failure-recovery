"""Mission-level recovery handoff contract. No hardware commands or reset APIs.
A future asynchronous hardware adapter must provide authoritative terminal/idle
acknowledgement and an independently enforced command arbiter.
"""
from dataclasses import dataclass
from enum import Enum
from threading import Lock

class NativeStatus(str,Enum):
    ACTIVE="ACTIVE"
    SUCCEEDED="SUCCEEDED"
    FAILED="FAILED"
    UNKNOWN="UNKNOWN"

class Result(str,Enum):
    WAIT_NATIVE="WAIT_NATIVE"
    NATIVE_SUCCESS="NATIVE_SUCCESS"
    CARP_SUCCESS="CARP_SUCCESS"
    SAFE_STOP="SAFE_STOP"
    BUSY="BUSY"

# These are application faults, not fault codes from arbitrary hardware.
RECOVERABLE=frozenset(("grasp","perception","motion","path_refused"))

@dataclass(frozen=True)
class NativeReport:
    status: NativeStatus
    failure: str|None
    evidence: str

@dataclass(frozen=True)
class ControllerState:
    # Must be affirmative readings, not defaults inferred from absent fields.
    safe: bool
    native_released: bool
    goal_verified: bool

class Lease:
    def __init__(self,coordinator,probe):
        self._coordinator=coordinator;self._probe=probe;self._active=True
    @property
    def owns(self):return self._active and self._coordinator.owner=="carp"
    def may_execute(self):
        if not self.owns:return False
        try:
            s=self._probe()
            return s.safe is True and s.native_released is True and s.goal_verified is False
        except Exception:return False
    def close(self):self._active=False
    def require(self):
        if not self.may_execute():raise RuntimeError("Coordinator execution permission lost")

class RecoveryCoordinator:
    """Synchronous handoff; does not claim to be hardware safety-rated.
    One instance per exclusive control domain. WAIT_NATIVE never starts ML-CARP.
    The caller owns waiting/cancel acknowledgement and the independent safety system.
    """
    def __init__(self):
        self._lock=Lock();self.owner="mission";self._latched=False
    def handle(self,report,probe,execute_carp,audit):
        # No competing episode, even if called reentrantly.
        if not self._lock.acquire(blocking=False):
            audit({"state":"BUSY","owner":"occupied","reason":"handoff already active"})
            return Result.BUSY
        lease=None
        def event(state,**details):
            audit({"state":state,"owner":self.owner,**details})
        def stop(reason):
            self._latched=True;self.owner="none";event("SAFE_STOP",reason=reason)
            return Result.SAFE_STOP
        try:
            if self._latched:return stop("coordinator stopped; explicit external review required")
            self.owner="native"
            event("NATIVE_REPORT",status=report.status.value,failure=report.failure,evidence=report.evidence)
            s=probe()
            if s.safe is not True:return stop("unsafe or safety unconfirmed; no CARP command")
            if report.status is NativeStatus.ACTIVE:
                event("WAIT_NATIVE",reason="native action not terminal")
                return Result.WAIT_NATIVE
            if report.status is NativeStatus.UNKNOWN:return stop("native terminal status unknown")
            if s.native_released is not True:return stop("native command channel not released")
            if report.status is NativeStatus.SUCCEEDED:
                if s.goal_verified is not True:return stop("native success not independently verified")
                self.owner="mission";event("RESUME_MISSION",source="native")
                return Result.NATIVE_SUCCESS
            if report.status is not NativeStatus.FAILED:return stop("unrecognized native status")
            if report.failure not in RECOVERABLE:return stop("unsupported or safety-related failure")
            if s.goal_verified is not False:return stop("failed native status conflicts with verified goal")
            self.owner="carp";lease=Lease(self,probe)
            if not lease.may_execute():return stop("handoff changed before grant")
            event("CARP_ACQUIRED",safe=True,native_released=True)
            result=execute_carp(lease)
            lease.close();self.owner="none"
            event("CARP_RETURNED",result=result)
            if result!="SUCCESS":return stop("CARP did not verify recovery")
            final=probe()
            if final.safe is not True or final.native_released is not True or final.goal_verified is not True:
                return stop("post-recovery state not verified")
            self.owner="mission";event("RESUME_MISSION",source="carp")
            return Result.CARP_SUCCESS
        except Exception as exc:
            self.owner="none";self._latched=True
            # If audit itself fails, propagate instead of claiming an auditable result.
            event("ERROR",reason=f"{type(exc).__name__}: {exc}")
            return stop("coordinator exception")
        finally:
            if lease is not None:lease.close()
            self._lock.release()
