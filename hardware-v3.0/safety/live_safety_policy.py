import math

def number(x):
    return type(x) in (int,float) and math.isfinite(x)

def normalize_diagnostic(value):
    if isinstance(value, (bytes, bytearray)):
        value = value[0] if len(value) == 1 else None
    return value if type(value) is int and value in (0, 1, 2, 3) else None


def aggregate_diagnostics(values):
    levels = [normalize_diagnostic(v) for v in values]
    failures = [v for v in levels if v is not None and v > 0]
    if failures:
        return max(failures)
    if not levels or any(v is None for v in levels):
        return None
    return 0


def evaluate(t, graph, stable, diagnostic, motor, cfg):
    r={}
    def put(k,v): r[k]='PASS' if v is True else 'FAIL' if v is False else 'UNKNOWN'
    valid=isinstance(t,dict) and t.get('schema_version')==2 and t.get('motion_interface') is False
    put('telemetry_schema',valid)
    sensors=t.get('sensors',{}) if valid else {}
    for name in ('lidar','camera','odometry'):
        s=sensors.get(name,{})
        a=s.get('age_sec')
        put(name+'_fresh',s.get('status')=='receiving' and 0<=a<=cfg['freshness_sec'] if number(a) else None)
    p=sensors.get('lidar',{}).get('data',{}).get('valid_percent')
    put('lidar_quality',cfg['lidar_valid_percent']<=p<=100 if number(p) else None)
    loc=t.get('localization',{}) if valid else {}
    put('localization_reliability',False if loc.get('navigation_validated') is False or loc.get('known_heading_drift') is True else None)
    put('graph_stability',True if stable else None)
    for topic, allowed in cfg['allowed_publishers'].items():
        endpoints=graph.get(topic)
        names=[e['name'] for e in endpoints] if endpoints is not None else []
        known=[n for n in names if 'UNKNOWN' not in n]
        unexpected=any(n not in allowed for n in known) or len(known)>len(allowed)
        put('routing:'+topic,False if unexpected else True if stable and endpoints is not None and sorted(names)==sorted(allowed) else None)
    diagnostic = normalize_diagnostic(diagnostic)

    put('ekf_diagnostics',False if diagnostic is not None and diagnostic>=1 else True if diagnostic==0 else None)
    put('motor_command_activity',False if motor is True else None)
    for k in ('measured_wheel_motion','obstacle_clearance','hardware_watchdog','physical_stop'): put(k,None)
    return {'checks':r,'motion_ready':False,'physical_motion_enabled':False}
