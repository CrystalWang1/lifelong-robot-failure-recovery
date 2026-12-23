def assess(graph, tracker, now):
    state='NATIVE_UNKNOWN'
    if graph.get('healthy') and graph.get('stable'):
        if graph.get('absent'): state='NATIVE_INACTIVE'
        elif graph.get('identity') and tracker.identity==graph['identity']: state=tracker.assess(now)
    return dict(navigation_status=state,native_application_task_status='NATIVE_UNKNOWN',native_failure_confirmed=False,intervention_authorized=False,physical_motion_enabled=False,observation_only=True,recovery_eligibility_review=False,recovery_counter_increase=tracker.attempts)
