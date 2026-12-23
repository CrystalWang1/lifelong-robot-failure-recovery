"""Conservative, observation-only navigation assessment."""
import math


def assess(snapshot):
    result = dict(navigation_status='NATIVE_UNKNOWN',
                  native_application_task_status='NATIVE_UNKNOWN',
                  native_failure_confirmed=False, intervention_authorized=False,
                  physical_motion_enabled=False, observation_only=True,
                  recovery_eligibility_review=False)
    def finish(state, reason):
        result.update(navigation_status=state, reason=reason)
        return result
    if snapshot.get('stable') is not True or snapshot.get('valid') is not True:
        return finish('NATIVE_UNKNOWN', 'graph_unstable_or_invalid')
    if snapshot.get('navigation_absent') is True:
        return finish('NATIVE_INACTIVE', 'no_navigation_interfaces_discovered')
    if snapshot.get('unique_server') is not True:
        return finish('NATIVE_UNKNOWN', 'server_identity_unresolved')
    goals = snapshot.get('goals', [])
    if len(goals) != 1:
        return finish('NATIVE_UNKNOWN', 'goal_identity_unresolved')
    g = goals[0]
    age = g.get('age_sec')
    if type(age) not in (int,float) or not math.isfinite(age) or not 0 <= age <= 2 or not g.get('goal_id'):
        return finish('NATIVE_UNKNOWN', 'stale_or_invalid_goal')
    status = g.get('status')
    if type(status) is not int:
        return finish('NATIVE_UNKNOWN', 'invalid_status')
    if status == 3:
        return finish('NATIVE_CANCELING', 'cancel_in_progress')
    if status == 5:
        return finish('NATIVE_CANCELED', 'cancel_reported')
    if g.get('observed_active') is not True:
        return finish('NATIVE_UNKNOWN', 'goal_not_observed_active')
    if status == 4:
        return finish('NATIVE_TASK_SUCCEEDED', 'native_report_only')
    if status == 6:
        result['recovery_eligibility_review'] = True
        return finish('NATIVE_UNSUCCESSFUL', 'goal_aborted_cause_unverified')
    if status in (1,2):
        return finish('NATIVE_EXECUTING', 'goal_active_recovery_phase_unverified')
    return finish('NATIVE_UNKNOWN', 'unrecognized_status')
