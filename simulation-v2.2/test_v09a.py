import unittest
from dataclasses import dataclass
from carp_v09a_registry import CATALOG,bind,previews,RegistryError
from iam_carp_v09a import guard_adapter

@dataclass
class Offer:
    name:str
    pre:dict
    effects:dict
    cost:float

def offer(name,pre=None):
    c=CATALOG[name]
    return Offer(name,dict(c.preconditions) if pre is None else pre,dict(c.legacy_effects),c.cost)
def flags(**kw):
    return {**dict(visible=False,reachable=False,trajectory=False,grasped=False,viewpoint=False,safe=True),**kw}

class Tests(unittest.TestCase):
    def test_eight_contracts(self):
        self.assertEqual(len(CATALOG),8)
        self.assertEqual(len(bind([offer(n) for n in CATALOG])),8)
    def test_never_invents_skill(self):
        self.assertEqual(previews(flags(),bind([offer("REPLAN_ARM"),offer("RETRY_GRASP")])),[])
    def test_alternative_paths(self):
        names=["REACQUIRE_OBJECT","REPLAN_ARM","RETRY_GRASP","RETRY_GRASP_HIGH","RETRY_GRASP_HIGHER"]
        paths=previews(flags(),bind([offer(n) for n in names]))
        self.assertEqual(len(paths),3)
        self.assertEqual(paths[0]["actions"],names[:3])
        self.assertTrue(all(p["predicted_terminal_state"]["grasped"] for p in paths))
    def test_redock_precondition(self):
        skills=bind([offer("REDOCK_BASE"),offer("REACQUIRE_OBJECT",{"viewpoint":True}),offer("REPLAN_ARM"),offer("RETRY_GRASP")])
        self.assertEqual(previews(flags(),skills)[0]["actions"],[x.name for x in skills])
        self.assertEqual(previews(flags(),skills,max_depth=3),[])
    def test_reacquire_invalidates_ik(self):
        skill=bind([offer("REACQUIRE_OBJECT")])[0]
        self.assertFalse(skill.predict_success(flags(visible=True,reachable=True,trajectory=True))["trajectory"])
    def test_unsafe_and_terminal(self):
        skills=bind([offer(n) for n in CATALOG])
        self.assertEqual(previews(flags(safe=False),skills),[])
        self.assertEqual(previews(flags(grasped=True),skills),[])
    def test_bad_offers(self):
        with self.assertRaises(RegistryError):bind([Offer("UNKNOWN",{}, {},1)])
        with self.assertRaises(RegistryError):bind([offer("RETRY_GRASP",{})])
        with self.assertRaises(RegistryError):bind([offer("RETRY_GRASP")]*2)
        with self.assertRaises(RegistryError):bind([offer("REACQUIRE_BURST")],"yaw")
        bad=offer("REPLAN_ARM");bad.effects={"safe":True}
        with self.assertRaises(RegistryError):bind([bad])
    def test_real_adapter_offers(self):
        # Exercise real production available_skills implementations without motion.
        from iam_carp_v04 import IAMAdapter
        from carp_v07a_skills import make_adapter
        from carp_v07d_skills import make_adapter as sequential_adapter
        for family,cls in (("yaw",IAMAdapter),("yaw",make_adapter("yaw",lambda x:None)),
                           ("dock",make_adapter("redock",lambda x:None)),
                           ("perception",sequential_adapter("burst",lambda x:None))):
            for attempted in (False,True):
                for failed in (False,True):
                    a=cls.__new__(cls)
                    a.failures={"REPLAN_ARM":1} if failed else {}
                    a.redocked=False;a.target=None;a.v07_attempted=attempted
                    offers=a.available_skills()
                    self.assertEqual([s.name for s in bind(offers,family)],[s.name for s in offers])
    def test_live_guard_passthrough(self):
        class Adapter:
            episode="test";cid=3;step=0
            def available_skills(self):return self.offers
            def observe(self):return flags()
        log=[];a=guard_adapter(Adapter,"yaw",log.append)()
        a.offers=[offer("RETRY_GRASP"),offer("REACQUIRE_OBJECT")]
        self.assertEqual(a.available_skills(),a.offers)
        self.assertEqual(a.available_skills()[0] is a.offers[0],True)
        self.assertEqual(len(log),1)
        a.offers=[offer("RETRY_GRASP",{})]
        with self.assertRaises(RegistryError):a.available_skills()
        self.assertEqual(log[-1]["kind"],"registry_error")
if __name__=="__main__":unittest.main(verbosity=2)
