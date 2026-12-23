import argparse,json,time,urllib.request
from pathlib import Path
from .live_safety_policy import evaluate,number,aggregate_diagnostics

def main():
    import rclpy
    from rclpy.node import Node
    from diagnostic_msgs.msg import DiagnosticArray
    from ros_robot_controller_msgs.msg import MotorsState
    from rclpy.qos import qos_profile_sensor_data
    p=argparse.ArgumentParser(); p.add_argument('--duration',type=float,default=120); p.add_argument('--output',required=True); a=p.parse_args()
    if not number(a.duration) or not 0<a.duration<=3600: p.error('duration must be 0–3600 seconds')
    cfg=json.loads((Path(__file__).resolve().parents[1]/'config/live_safety_thresholds.json').read_text())
    out=Path(a.output); out.mkdir(parents=True,exist_ok=False)
    rclpy.init(); node=Node('mlcarp_live_safety_monitor',enable_rosout=False,start_parameter_services=False)
    diag=[None,0]; motor=[None,0]; motor_count=0; nonzero_count=0
    def on_diag(msg):
        levels=[s.level for s in msg.status if 'ekf_filter_node' in s.name]
        diag[:]=[aggregate_diagnostics(levels),time.monotonic()]
    def on_motor(msg):
        nonlocal motor_count,nonzero_count
        motor_count+=1
        active=any(not number(x.rps) or x.rps!=0 for x in msg.data)
        nonzero_count+=int(active); motor[:]=[active,time.monotonic()]
    node.create_subscription(DiagnosticArray,'/diagnostics',on_diag,qos_profile_sensor_data)
    node.create_subscription(MotorsState,'/ros_robot_controller/set_motor',on_motor,qos_profile_sensor_data)
    start=time.monotonic(); next_sample=start; next_graph=start; graph={}; previous=None; streak=0; count=0; errors=0; totals={}; last=None; last_stamp=None
    completed=False
    termination_error=None
    try:
        with (out/'observations.jsonl').open('x') as f:
            while time.monotonic()-start<a.duration:
                rclpy.spin_once(node,timeout_sec=0.02); now=time.monotonic()
                if now>=next_graph:
                    graph={topic:sorted([{'name':e.node_namespace.rstrip('/')+'/'+e.node_name,'gid':bytes(e.endpoint_gid).hex()} for e in node.get_publishers_info_by_topic(topic)],key=lambda e:(e['name'],e['gid'])) for topic in cfg['allowed_publishers']}
                    streak=streak+1 if graph==previous else 1; previous=graph; next_graph=now+1
                if now<next_sample: continue
                next_sample=now+0.2
                try:
                    with urllib.request.urlopen('http://127.0.0.1:8082/telemetry',timeout=0.4) as response: t=json.load(response)
                    stamp=t.get('timestamp_unix')
                    if not number(stamp) or abs(time.time()-stamp)>0.5 or (last_stamp is not None and stamp<=last_stamp): raise ValueError('invalid or repeated telemetry timestamp')
                    json.dumps(t, allow_nan=False)
                    if not isinstance(t.get('sensors'), dict):
                        raise ValueError('invalid sensors object')
                    if not isinstance(t.get('localization'), dict):
                        raise ValueError('invalid localization object')
                    for sensor in t['sensors'].values():
                        if not isinstance(sensor, dict):
                            raise ValueError('invalid sensor object')
                        if not isinstance(sensor.get('data', {}), dict):
                            raise ValueError('invalid sensor data')
                    last_stamp=stamp
                    for s in t.get('sensors',{}).values(): s.get('data',{}).pop('ranges',None)
                except Exception: t={}; errors+=1
                now=time.monotonic(); stable=now-start>=cfg['startup_sec'] and streak>=cfg['stable_samples']
                result=evaluate(t,graph,stable,diag[0] if now-diag[1]<=15 else None,motor[0] if now-motor[1]<=0.5 else None,cfg)
                record={'elapsed_sec':now-start,'telemetry':t,'graph':graph,'graph_streak':streak,'diagnostic':diag[0],'diagnostic_age_sec':now-diag[1] if diag[1] else None,'motor_messages':motor_count,'nonzero_motor_messages':nonzero_count,**result}
                f.write(json.dumps(record,allow_nan=False)+'\n'); f.flush(); count+=1
                for k,v in result['checks'].items(): totals.setdefault(k,{}); totals[k][v]=totals[k].get(v,0)+1
                if result!=last: print(json.dumps({'elapsed_sec':round(now-start,2),**result}),flush=True); last=result
        completed=True
    except BaseException as exc:
        termination_error=type(exc).__name__ + ': ' + str(exc)
        raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        summary={'completed':completed,'requested_duration_sec':a.duration,'termination_error':termination_error,'samples':count,'telemetry_errors':errors,'elapsed_sec':time.monotonic()-start,'motor_messages':motor_count,'nonzero_motor_messages':nonzero_count,'check_counts':totals,'motion_ready':False,'physical_motion_enabled':False}
        (out/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
