"""Minimal V1.1B coordination contract, built on V1.1A.
No actuator, safety reset, vendor API, online model update or physical safety
function is implemented here. All permissions are observations supplied by a
platform adapter; independent safety and command arbitration remain external.
"""
from dataclasses import dataclass
from collections.abc import Callable
from carp_v11a_coordinator import (ControllerState, NativeReport, NativeStatus,
                                    RecoveryCoordinator, Result)

@dataclass(frozen=True)
class ComponentStatus:
    name: str
    status_fresh: bool | None
    motion_permitted: bool | None
    native_released: bool | None

@dataclass(frozen=True)
class ControlSnapshot:
    task_id: str
    report: NativeReport
    components: tuple[ComponentStatus, ...]
    system_status_fresh: bool | None
    system_motion_permitted: bool | None
    handoff_confirmed: bool | None
    goal_verified: bool | None

DENIED = ControllerState(safe=False, native_released=False, goal_verified=None)

class CoordinationInterface:
    """One instance per exclusive command domain.
    Application integration supplies one read-only snapshot callback and the
    existing lease-guarded recovery callback. This interface is synchronous.
    """
    def __init__(self, required_components: tuple[str, ...],
                 coordinator: RecoveryCoordinator | None = None):
        if (not required_components or
            any(not isinstance(n, str) or not n.strip() for n in required_components) or
            len(set(required_components)) != len(required_components)):
            raise ValueError("Specify unique required component names")
        self.required = frozenset(required_components)
        self.coordinator = coordinator if coordinator is not None else RecoveryCoordinator()

    def _validate(self, snapshot, task_id):
        if not isinstance(snapshot, ControlSnapshot) or snapshot.task_id != task_id:
            raise ValueError("Snapshot missing or for a different task")
        report = snapshot.report
        if not isinstance(report, NativeReport) or not isinstance(report.status, NativeStatus):
            raise ValueError("Native task result unknown")
        if not isinstance(report.evidence, str) or not report.evidence.strip():
            raise ValueError("Missing native task evidence")
        if report.status is NativeStatus.FAILED and not isinstance(report.failure, str):
            raise ValueError("Missing classified failure")
        if not isinstance(snapshot.components, tuple) or any(
                not isinstance(c, ComponentStatus) for c in snapshot.components):
            raise ValueError("Missing component status")
        names = [c.name for c in snapshot.components]
        if len(names) != len(set(names)) or frozenset(names) != self.required:
            raise ValueError("Missing, duplicate or unexpected component status")
        return snapshot

    def _state(self, s):
        # Only explicit True is permission. None, stale and malformed flags deny.
        safe = (s.system_status_fresh is True and s.system_motion_permitted is True
                and all(c.status_fresh is True and c.motion_permitted is True
                        for c in s.components))
        released = (safe and s.handoff_confirmed is True
                    and all(c.native_released is True for c in s.components))
        goal = s.goal_verified if type(s.goal_verified) is bool else None
        return ControllerState(safe=safe, native_released=released, goal_verified=goal)

    def coordinate(self, task_id: str, read_status: Callable[[], ControlSnapshot],
                   execute_recovery: Callable, audit: Callable) -> Result:
        """Return WAIT_NATIVE, NATIVE_SUCCESS, CARP_SUCCESS, SAFE_STOP or BUSY.
        Every permission check obtains another snapshot. Report is scoped to the
        original failed native application task (not an individual CARP skill).
        Unknown/changed information cannot authorize a recovery or mission resume.
        """
        note = [None]
        def event(row):
            audit({**row, "interface": "1.1B", "task_id": task_id,
                   **({"interface_note": note[0]} if note[0] else {})})
        try:
            if not isinstance(task_id, str) or not task_id.strip():
                raise ValueError("Task ID required")
            initial = self._validate(read_status(), task_id)
        except Exception as exc:
            note[0] = f"Initial status unavailable: {type(exc).__name__}: {exc}"
            return self.coordinator.handle(
                NativeReport(NativeStatus.UNKNOWN, None, "adapter status unavailable"),
                lambda: DENIED, execute_recovery, event)

        # Compare status and failure rather than the human-readable evidence.
        original = (initial.report.status, initial.report.failure)
        revoked = False
        initial_state = self._state(initial)
        # An unsafe/stale initial sample must not be discarded just because the
        # next sample reports permission. For a terminal report, also require
        # an affirmative release and known goal state on the initial sample.
        if not initial_state.safe or (
            initial.report.status in (NativeStatus.FAILED, NativeStatus.SUCCEEDED)
            and (not initial_state.native_released or
                 initial_state.goal_verified is not (initial.report.status is NativeStatus.SUCCEEDED))
        ):
            revoked = True
            note[0] = "Initial safety, handoff or goal state unconfirmed"

        def probe():
            nonlocal revoked
            if revoked:
                return DENIED
            try:
                s = self._validate(read_status(), task_id)
                if (s.report.status, s.report.failure) != original:
                    raise ValueError("Native task ownership/result changed; new status needed")
                state = self._state(s)
                # Active native recovery is allowed to be busy: V1.1A waits.
                # A terminal report must remain released and known.
                if not state.safe:
                    raise ValueError("Component or integrated-system permission absent")
                if initial.report.status is not NativeStatus.ACTIVE and (
                    not state.native_released or state.goal_verified is None
                ):
                    raise ValueError("Handoff or goal state unconfirmed")
                return state
            except Exception as exc:
                revoked = True
                note[0] = f"Status authorization withheld: {type(exc).__name__}: {exc}"
                return DENIED
        return self.coordinator.handle(initial.report, probe, execute_recovery, event)
