"""Real ROS2 synthetic action fixtures. Never loads drivers or commands actuators."""
import os
import signal
import subprocess
import sys
import threading
import time
import json
from pathlib import Path
from .native_lifecycle_contract import A,B,BT,NAMESPACE,CONFIG,PROFILE,ENV,check_environment,check_pins,check_profile,safe_rows,allowed_topic

OBSERVER = "/mlcarp_native_observer_v3"

class Trial:
    def __init__(self, case, root):
        check_environment()
        check_pins()
        check_profile()
        import rclpy
        from rclpy.node import Node
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.action import ActionServer, ActionClient, GoalResponse, CancelResponse
        from rclpy.callback_groups import ReentrantCallbackGroup
        from nav2_msgs.action import NavigateToPose, NavigateThroughPoses
        from nav2_msgs.msg import BehaviorTreeLog, BehaviorTreeStatusChange
        self.rclpy=rclpy
        self.Node=Node
        self.ActionServer,self.ActionClient=ActionServer,ActionClient
        self.GoalResponse,self.CancelResponse=GoalResponse,CancelResponse
        self.Group=ReentrantCallbackGroup
        self.types={A:NavigateToPose,B:NavigateThroughPoses}
        self.BTLog,self.BTEvent=BehaviorTreeLog,BehaviorTreeStatusChange
        self.case,self.root=case,Path(root)
        self.out=self.root/"observer"
        self.nodes={}
        self.retiring=set()
        self.servers={}
        self.clients={}
        self.controls={}
        self.child=None
        self.thread=None
        self.executor=None
        self.stream=None
        self.event_file=None
        self.event_lock=threading.Lock()
        self.taps={}
        self.stopped=False
        self.rclpy.init(args=[])
        try:
            self.Executor=MultiThreadedExecutor
            self.executor=self.Executor(num_threads=6)
            self.guard=self.node("guard")
            self.thread=threading.Thread(target=self.executor.spin,daemon=True)
            self.thread.start()
            self.event_file=(self.root/"stimulus.jsonl").open("x",encoding="utf-8")
            # Require a quiet discovery interval before creating any test server.
            end=time.monotonic()+5
            while time.monotonic()<end:
                self.graph_guard(allow_observer=False)
                time.sleep(.1)
            self.mark("isolation_verified", environment={k:os.environ[k] for k in ENV})
        except BaseException:
            self.close()
            raise

    def mark(self,event,**data):
        with self.event_lock:
            row=dict(event=event,monotonic_sec=time.monotonic(),**data)
            self.event_file.write(json.dumps(row,allow_nan=False)+"\n")
            self.event_file.flush()

    def node(self,name):
        n=self.Node(name,namespace=NAMESPACE,enable_rosout=False,start_parameter_services=False)
        self.nodes[name]=n
        self.executor.add_node(n)
        return n

    def graph_guard(self,allow_observer=True):
        check_environment()
        known={NAMESPACE+"/"+n for n in self.nodes} | self.retiring
        if allow_observer and self.child is not None:
            known.add(OBSERVER)
        actual=[ns.rstrip("/")+"/"+n for n,ns in self.guard.get_node_names_and_namespaces()]
        if set(actual)-known or len(actual)!=len(set(actual)):
            raise RuntimeError("unexpected/duplicate node in test domain: "+repr(actual))
        topics=[n for n,_ in self.guard.get_topic_names_and_types()]
        if any(not allowed_topic(n) for n in topics):
            raise RuntimeError("unexpected topic: "+repr(topics))
        services=[n for n,_ in self.guard.get_service_names_and_types()]
        allowed={a+"/_action/"+s for a in (A,B) for s in ("send_goal","get_result","cancel_goal")}
        if set(services)-allowed:
            raise RuntimeError("unexpected service: "+repr(services))
        return actual

    def tick(self):
        self.graph_guard()
        if self.child is not None and self.child.poll() not in (None,0):
            raise RuntimeError("observer exited early: "+str(self.child.returncode))
        time.sleep(.1)

    def wait(self,predicate,timeout=15):
        end=time.monotonic()+timeout
        while time.monotonic()<end:
            self.tick()
            value=predicate()
            if value:
                return value
        raise TimeoutError("condition not observed in time")

    def rows(self):
        return safe_rows(self.out/"observations.jsonl")

    def latest(self,predicate,timeout=15):
        return self.wait(lambda: (r if predicate(r) else None) if (rows:=self.rows()) and (r:=rows[-1]) else None,timeout)

    def dwell(self,seconds):
        end=time.monotonic()+seconds
        while time.monotonic()<end:
            self.tick()

    def server(self,name,action):
        n=self.node(name)
        cls=self.types[action]
        c=dict(feedback=True,count=0,finish=None,done=threading.Event())
        self.controls[name]=c
        def execute(goal):
            try:
                deadline=time.monotonic()+55
                while time.monotonic()<deadline:
                    finish=c["finish"]
                    if finish=="cancel" and goal.is_cancel_requested:
                        goal.canceled()
                        break
                    if finish=="success":
                        goal.succeed()
                        break
                    if finish=="abort":
                        goal.abort()
                        break
                    if c["feedback"]:
                        fb=cls.Feedback()
                        fb.number_of_recoveries=c["count"]
                        goal.publish_feedback(fb)
                    time.sleep(.15)
                else:
                    goal.abort()
                return cls.Result()
            finally:
                c["done"].set()
        s=self.ActionServer(n,cls,action,execute_callback=execute,
            goal_callback=lambda _: self.GoalResponse.ACCEPT,
            cancel_callback=lambda _: self.CancelResponse.ACCEPT,
            callback_group=self.Group(),result_timeout=120)
        self.servers[name]=s
        if action not in self.taps:
            from action_msgs.msg import GoalStatusArray
            from rclpy.qos import qos_profile_action_status_default
            def tap(msg):
                self.mark("wire_status",action=action,entries=[
                    [bytes(x.goal_info.goal_id.uuid).hex(),int(x.status)] for x in msg.status_list])
            self.taps[action]=self.guard.create_subscription(
                GoalStatusArray,action+"/_action/status",tap,qos_profile_action_status_default)
        return s

    def send(self,name,action,label):
        # Never dispatch into a duplicate-server graph or an unexpected namespace.
        self.graph_guard()
        if action not in (A,B) or name not in self.servers:
            raise RuntimeError("invalid synthetic action")
        client=self.ActionClient(self.guard,self.types[action],action,callback_group=self.Group())
        self.clients[label]=client
        def unique():
            for suffix in ("status","feedback"):
                e=self.guard.get_publishers_info_by_topic(action+"/_action/"+suffix)
                if len(e)!=1 or e[0].node_name!=name or e[0].node_namespace!=NAMESPACE:
                    return False
            return client.server_is_ready()
        self.wait(unique)
        self.mark("goal_request",label=label,action=action)
        f=client.send_goal_async(self.types[action].Goal())
        self.wait(f.done)
        g=f.result()
        if not g.accepted:
            raise RuntimeError("synthetic goal rejected")
        self.mark("goal_accepted",label=label,action=action,goal_id=bytes(g.goal_id.uuid).hex())
        return g

    def finish(self,name,g,kind,label="a"):
        if kind not in ("success","abort","cancel"):
            raise ValueError(kind)
        self.mark("terminal_request",label=label,kind=kind)
        self.controls[name]["finish"]=kind
        f=g.get_result_async()
        self.wait(f.done)
        result=f.result()
        expected={"success":4,"cancel":5,"abort":6}[kind]
        if result.status!=expected:
            raise RuntimeError("unexpected result status "+str(result.status))
        self.mark("terminal_done",label=label,status=int(result.status))

    def republish(self,name):
        # Humble has no public status-republish API. Do not create a second
        # status publisher (that would invalidate the graph under test).
        h=self.servers[name]._handle
        if not callable(getattr(h,"publish_status",None)):
            raise RuntimeError("Humble status republish API unavailable")
        h.publish_status()

    def start_observer(self,duration):
        self.stream=(self.root/"observer_console.txt").open("x",encoding="utf-8")
        self.child=subprocess.Popen([sys.executable,"-m","recovery.native_recovery_observer_v3",
             "--config",str(CONFIG),"--profile",PROFILE,"--duration",str(duration),"--output",str(self.out)],
             stdin=subprocess.DEVNULL,stdout=self.stream,stderr=subprocess.STDOUT,env=os.environ.copy())
        self.mark("observer_started",pid=self.child.pid,duration=duration)

    def run(self):
        n=int(self.case[1:])
        for name in ("infra_a","infra_b","infra_c")[:2 if n==1 else 3]:
            self.node(name)
        if n>=3:
            self.server("server_a",A)
        if n in (3,12):
            self.server("server_b",B)
        if n==13:
            self.server("duplicate",A)
        if n==6:
            pub=self.guard.create_publisher(self.BTLog,BT,10)
        if n==9:
            historical=self.send("server_a",A,"historical")
            self.finish("server_a",historical,"abort","historical")
            self.republish("server_a")
            self.mark("historical_completed")
        self.start_observer(36 if n in (14,17,18) else 27)
        if n==1:
            self.latest(lambda r:r["graph"]["required_nodes"].get(NAMESPACE+"/infra_a")==1 and
                        r["graph"]["required_nodes"].get(NAMESPACE+"/infra_b")==1)
            self.dwell(6)
        elif n==13:
            def duplicate():
                e=self.guard.get_publishers_info_by_topic(A+"/_action/status")
                return sorted(x.node_name for x in e) if len(e)==2 else None
            names=self.wait(duplicate)
            self.mark("duplicate_confirmed",owners=names)
            self.latest(lambda r:r["graph_stable"] and r["graph"]["actions"][A]["state"]=="unknown")
        else:
            required=[A,B] if n in (3,12) else [A] if n>=4 else []
            self.latest(lambda r:r["graph_stable"] and all(r["graph"]["actions"][a]["state"]=="present" for a in required))
            self.mark("stable_observed")
        if n==3:
            # No fabricated empty status; periodic empty status is not guaranteed.
            self.dwell(3)
        elif n==9:
            for _ in range(5):
                self.republish("server_a")
                self.mark("status_republished",label="historical")
                self.dwell(.7)
        elif n>=4 and n!=13:
            g=self.send("server_a",A,"a")
            self.latest(lambda r:r["actions"][A]["state"]=="NATIVE_EXECUTING")
            self.mark("executing_observed")
            if n==5:
                self.mark("counter_increase",value=3)
                self.controls["server_a"]["count"]=3
                self.latest(lambda r:r["actions"][A]["recovery_counter_increase"]==3)
            elif n==6:
                self.mark("bt_begin")
                for _ in range(6):
                    event=self.BTEvent()
                    event.node_name="synthetic_recovery"
                    event.previous_status="IDLE"
                    event.current_status="RUNNING"
                    event.timestamp=self.guard.get_clock().now().to_msg()
                    msg=self.BTLog()
                    msg.timestamp=event.timestamp
                    msg.event_log=[event]
                    pub.publish(msg)
                    self.dwell(.4)
                self.mark("bt_end")
            elif n in (7,8,18):
                self.finish("server_a",g,"abort" if n==8 else "success")
                if n==18:
                    self.latest(lambda r:r["actions"][A]["state"]=="NATIVE_TASK_SUCCEEDED")
                    for _ in range(8):
                        self.republish("server_a")
                        self.mark("status_republished",label="a")
                        self.dwell(.65)
            elif n in (10,11):
                self.mark("cancel_request")
                f=g.cancel_goal_async()
                self.wait(f.done)
                if not f.result().goals_canceling:
                    raise RuntimeError("cancel not accepted")
                self.mark("cancel_accepted")
                self.latest(lambda r:r["actions"][A]["state"]=="NATIVE_CANCELING")
                if n==11:
                    self.finish("server_a",g,"cancel")
                else:
                    self.dwell(3)
            elif n==12:
                b=self.send("server_b",B,"b")
                self.latest(lambda r:all(r["actions"][a]["state"]=="NATIVE_EXECUTING" for a in (A,B)))
                self.mark("both_executing_observed")
            elif n==14:
                # Complete the fixture goal before destroying its server, then
                # recreate the same name with new DDS endpoints.
                self.finish("server_a",g,"abort")
                self.dwell(.3)
                self.mark("restart_begin")
                # Quiesce this fixture's executor before destroying its DDS entities.
                if not self.executor.shutdown(timeout_sec=5):
                    raise RuntimeError("fixture executor did not quiesce")
                self.thread.join(timeout=5)
                if self.thread.is_alive():
                    raise RuntimeError("fixture executor thread still active")
                self.servers.pop("server_a").destroy()
                self.retiring.add(NAMESPACE+"/server_a")
                old=self.nodes.pop("server_a")
                self.executor.remove_node(old)
                old.destroy_node()
                # Reattach remaining fixture nodes only; never touch the factory executor.
                for node in self.nodes.values():
                    self.executor.remove_node(node)
                self.executor=self.Executor(num_threads=6)
                for node in self.nodes.values():
                    self.executor.add_node(node)
                self.thread=threading.Thread(target=self.executor.spin,daemon=True)
                self.thread.start()
                self.controls.pop("server_a")
                self.wait(lambda: NAMESPACE+"/server_a" not in self.graph_guard(),timeout=8)
                self.retiring.clear()
                self.server("server_a",A)
                self.mark("restart_created")
                self.latest(lambda r:r["graph_stable"] and r["graph"]["actions"][A]["state"]=="present")
            elif n==15:
                self.mark("feedback_paused")
                self.controls["server_a"]["feedback"]=False
                self.latest(lambda r:r["actions"][A]["reason"]=="active_goal_without_fresh_execution_evidence")
            elif n==16:
                self.controls["server_a"]["count"]=4
                self.latest(lambda r:r["actions"][A]["recovery_counter"]==4)
                self.mark("counter_regressed",value=1)
                self.controls["server_a"]["count"]=1
                self.latest(lambda r:r["actions"][A]["conflict"]=="invalid_or_regressing_recovery_counter")
            elif n==17:
                self.mark("observer_pause")
                os.kill(self.child.pid,signal.SIGSTOP)
                self.stopped=True
                self.dwell(3.5)
                os.kill(self.child.pid,signal.SIGCONT)
                self.stopped=False
                self.mark("observer_resume")
                self.latest(lambda r:not r["graph_stable"] and r["navigation_status"]=="NATIVE_UNKNOWN")
        self.wait(lambda:self.child.poll() is not None,timeout=45)
        if self.child.returncode!=0:
            raise RuntimeError("observer failed")
        self.mark("observer_completed",returncode=self.child.returncode)

    def close(self):
        # Stop only the observer child and fixture-owned nodes; never stop vendor processes.
        if self.child is not None and self.child.poll() is None:
            if self.stopped:
                os.kill(self.child.pid,signal.SIGCONT)
            self.child.terminate()
            try:self.child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.child.kill(); self.child.wait()
        for c in self.controls.values():
            c["finish"]="abort"
        if self.executor is not None:
            if not self.executor.shutdown(timeout_sec=5):
                raise RuntimeError("fixture executor cleanup timed out")
        if self.thread is not None:
            self.thread.join(timeout=5)
            if self.thread.is_alive():
                raise RuntimeError("fixture executor thread still active")
        for c in self.clients.values():c.destroy()
        for s in self.servers.values():s.destroy()
        for n in list(self.nodes.values()):n.destroy_node()
        if self.rclpy.ok():self.rclpy.shutdown()
        if self.stream:self.stream.close()
        if self.event_file:self.event_file.close()
