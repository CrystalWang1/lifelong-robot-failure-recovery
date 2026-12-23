import unittest
from types import SimpleNamespace
from recovery.native_recovery_assessor_v3 import load_profile
from recovery.native_recovery_observer_v3 import scan_graph


class Node:
    def __init__(self, p):
        self.nodes = [(n[1:], "/") for n in p["required_nodes"]]
        self.actions = {}
        self.servers = {}
        self.topics = {}
        self.endpoints = {}

    def add(self, name, kind, owner="bt_navigator", gid=1):
        if (owner, "/") not in self.nodes:
            self.nodes.append((owner, "/"))
        self.actions[name] = [kind]
        self.servers.setdefault(owner, []).append((name, [kind]))
        for i, (suffix, msg) in enumerate((("status", "action_msgs/msg/GoalStatusArray"),
                                            ("feedback", kind+"_FeedbackMessage"))):
            topic=name+"/_action/"+suffix
            self.topics[topic]=[msg]
            self.endpoints[topic]=[SimpleNamespace(node_name=owner,node_namespace="/",topic_type=msg,endpoint_gid=bytes([gid+i]))]

    def get_node_names_and_namespaces(self):
        return self.nodes

    def get_topic_names_and_types(self):
        return list(self.topics.items())

    def get_publishers_info_by_topic(self, topic):
        return self.endpoints.get(topic, [])


class GraphTests(unittest.TestCase):
    def setUp(self):
        _,self.p=load_profile()
        self.n=Node(self.p)
        self.a,self.b=self.p["actions"]

    def scan(self):
        return scan_graph(self.n, lambda n: list(n.actions.items()),
                          lambda n,name,ns: n.servers.get(name,[]), self.p)

    def add(self, action):
        self.n.add(action,self.p["actions"][action])

    def test_absent(self):
        r=self.scan()
        self.assertTrue(r["healthy"])
        self.assertEqual(r["actions"][self.a]["state"],"absent")

    def test_required_duplicate(self):
        self.n.nodes.append(self.n.nodes[0])
        self.assertFalse(self.scan()["healthy"])

    def test_two_actions(self):
        self.add(self.a)
        self.add(self.b)
        r=self.scan()
        self.assertTrue(all(v["state"]=="present" for v in r["actions"].values()))

    def test_duplicate_endpoint(self):
        self.add(self.a)
        ep=self.n.endpoints[self.a+"/_action/status"]
        ep.append(ep[0])
        self.assertEqual(self.scan()["actions"][self.a]["state"],"unknown")

    def test_wrong_type(self):
        self.add(self.a)
        self.n.endpoints[self.a+"/_action/status"][0].topic_type="bad"
        self.assertEqual(self.scan()["actions"][self.a]["state"],"unknown")

    def test_unknown_owner(self):
        self.add(self.a)
        self.n.endpoints[self.a+"/_action/status"][0].node_name="_NODE_NAME_UNKNOWN_"
        self.assertEqual(self.scan()["actions"][self.a]["state"],"unknown")

    def test_gid_change(self):
        self.add(self.a)
        old=self.scan()["actions"][self.a]["identity"]
        self.n.endpoints[self.a+"/_action/status"][0].endpoint_gid=b"\x10"
        self.assertNotEqual(old,self.scan()["actions"][self.a]["identity"])

    def test_remnant(self):
        self.n.topics[self.a+"/_action/status"]=["action_msgs/msg/GoalStatusArray"]
        self.assertEqual(self.scan()["actions"][self.a]["state"],"unknown")

    def test_nav_node_only(self):
        self.n.nodes.append(("bt_navigator","/"))
        self.assertEqual(self.scan()["actions"][self.a]["state"],"unknown")

    def test_unconfigured_action(self):
        self.n.add("/other/navigate_to_pose",self.p["actions"][self.a])
        self.assertIn("/other/navigate_to_pose",self.scan()["unconfigured_navigation"])

    def test_server_duplicate(self):
        self.add(self.a)
        self.n.nodes.append(("second","/"))
        self.n.servers["second"]=[(self.a,[self.p["actions"][self.a]])]
        self.assertEqual(self.scan()["actions"][self.a]["state"],"unknown")

    def test_type_multiple(self):
        self.add(self.a)
        self.n.actions[self.a].append("other")
        self.assertEqual(self.scan()["actions"][self.a]["state"],"unknown")

    def test_bt_unique(self):
        self.add(self.a)
        ep=SimpleNamespace(node_name="bt_navigator",node_namespace="/",
                           topic_type="nav2_msgs/msg/BehaviorTreeLog",endpoint_gid=b"\x15")
        self.n.endpoints[self.p["behavior_tree_topic"]]=[ep]
        self.assertIsNotNone(self.scan()["bt_identity"])
        self.n.endpoints[self.p["behavior_tree_topic"]].append(ep)
        self.assertIsNone(self.scan()["bt_identity"])
