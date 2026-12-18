import copy
import json
import unittest

import numpy as np

from research.re_representation.package_alignment.alignment import (
    Alignment, IDENTITY, SIZE, fit, interact, remap,
)
from research.re_representation.package_alignment.stress import reflection_check
from static_agent_training.experimental import agent_s_bridge, agent_s_expectation_bridge, agent_s_plus
from static_agent_training.experimental.agent_s_plus_environment import RewiredNumberLine
from tests import test_agent_s_bridge_resident as fixtures


class AlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bridge = fixtures.BridgeResidentTests().models()[0]
        plus = agent_s_plus.AgentSPlus(bridge.parents[0])
        data = bridge.to_data()
        data.update(schema_version=agent_s_expectation_bridge.AgentSExpectationBridge.schema,
                    emission_logits=[[0.0] for k in bridge.term_ids],
                    expectation_logits=[[0.2]*24 for k in bridge.term_ids])
        data["regions"] = data["controller"]["regions"] = 2
        expectation = agent_s_expectation_bridge.AgentSExpectationBridge.from_data(data)
        cls.models = (plus,bridge,expectation)
        cls.spec = RewiredNumberLine.create(298)
        cls.tasks = [(i, -i) for i in range(-20,21) if i]*3

    def test_native_recorder_preserves_execution(self):
        for model, api in zip(self.models,(agent_s_plus,agent_s_bridge,agent_s_expectation_bridge)):
            before = copy.deepcopy(model.to_data())
            for env in (None,self.spec):
                opts=dict(seed=873,environment=env or "original")
                if api is agent_s_expectation_bridge:
                    expected = api.evaluate(api.create(model),self.tasks,learning=False,
                                            specialist_learning=False,**opts)
                else:
                    expected = api.evaluate(model,self.tasks,learning="off",**opts)
                r, profile = interact(model,self.tasks,opts["seed"],env)
                for key in ("successes","logical_beta_steps","rounds","actions","tested","correct",
                            "pooled_arrivals","size_failures","budget_failures"):
                    self.assertEqual(expected[key],r[key],key)
                self.assertEqual(profile[0],len(self.tasks))
                self.assertLessEqual(profile[577:].sum()/24,r["actions"])
            self.assertEqual(model.to_data(),before)

    def test_external_frame_equivariance(self):
        for model in self.models:
            original, ref = interact(model,self.tasks,37)
            adapted = remap(model,self.spec.permutation)
            changed, new = interact(adapted,self.tasks,37,self.spec)
            for k in ("successes","rounds","actions","logical_beta_steps","tested"):
                self.assertEqual(original[k],changed[k])
            p = list(self.spec.permutation)
            np.testing.assert_array_equal(new[1:577].reshape(24,24),
                                          ref[1:577].reshape(24,24)[p,:][:,p])
            np.testing.assert_array_equal(new[577:].reshape(9,24,4),
                                          ref[577:].reshape(9,24,4)[:,p,:])
            self.assertEqual(remap(adapted,np.argsort(p).tolist()).to_data(),model.to_data())

    def test_counts_only_feedback_separated_by_one_action(self):
        model = self.models[0]
        result = agent_s_plus.evaluate(model,self.tasks,seed=328,trace=True)
        _, profile = interact(model,self.tasks,328)
        trace = result["trace"]
        expected = np.zeros((9,24,4))
        last_episode = -1
        from itertools import groupby
        for (episode,_),events in groupby(trace,lambda x:(x["episode"],x["round"])):
            if episode!=last_episode:
                prev = int.from_bytes(model.base.world().reset(self.tasks[episode]),"big")
                pending = []
                last_episode = episode
            events=list(events)
            pending.extend(int(x["signal"],16)-112 for x in events if x["mode"]=="action")
            reading=next((int(x["observation"],16) for x in events if x["observation"] is not None),None)
            if reading is not None:
                if len(pending)==1:
                    for j in range(24):
                        expected[pending[0],j,2*((prev>>(23-j))&1)+((reading>>(23-j))&1)]+=1
                prev=reading
                pending=[]
        self.assertGreater(expected.sum(),0)
        np.testing.assert_array_equal(profile[577:].reshape(9,24,4),expected)

    def test_recover_distinct_coordinates_and_continue_without_reset(self):
        rng = np.random.default_rng(40)
        x = (rng.random((4000,24))<np.linspace(.03,.96,24)).astype(float)
        def profile(x):
            r = np.zeros(SIZE)
            r[0]=len(x)
            r[1:577]=(x.T@x).ravel()
            return r
        ref=profile(x)
        obs=profile(x[:,self.spec.permutation])
        p,cost=fit(ref,obs)
        self.assertEqual(p,self.spec.permutation)
        self.assertAlmostEqual(cost,0.)
        a=Alignment(ref)
        a.observe(obs)
        b=Alignment.from_data(json.loads(json.dumps(a.to_data())))
        self.assertEqual(a.to_data(),b.to_data())
        for frame in (a,b):
            frame.observe(ref)
        self.assertEqual(a.to_data(),b.to_data())
        self.assertEqual(b.permutation,IDENTITY)
        with self.assertRaises(ValueError):
            fit(ref,obs,tuple(reversed(IDENTITY)))
        with self.assertRaises(ValueError):
            fit(ref,np.zeros(SIZE))

    def test_incompatible_observation_does_not_install_a_permutation(self):
        ref = np.zeros(SIZE)
        ref[0] = 10000
        ref[1] = 6000
        obs = np.zeros(SIZE)
        obs[0] = 10000
        obs[1 + 2*24 + 2] = 10000
        learner = Alignment(ref,checked=True)
        proposed, _ = fit(ref,obs)
        self.assertNotEqual(proposed, IDENTITY)
        learner.observe(obs)
        self.assertEqual(learner.permutation,IDENTITY)
        self.assertEqual(learner.rejected,1)
        self.assertEqual(Alignment.from_data(learner.to_data()).to_data(),learner.to_data())

    def test_calibration_counts_and_package_continuation(self):
        import tempfile
        from pathlib import Path
        from research.re_representation.package_alignment.package import CalibratedPackage
        model=self.models[1]
        tasks = self.tasks*4
        package=CalibratedPackage.ground(model,tasks,41,subsets=True)
        world=model.parents[0].world()
        x=np.array([list(world.reset(t)) for t in tasks],dtype=np.uint8)
        x=np.unpackbits(x,axis=1).astype(float)
        for i,counts in enumerate(package.frame.conditional):
            xx=x[x[:,i]>0]
            self.assertEqual(counts[0],len(xx))
            np.testing.assert_array_equal(counts[1:577].reshape(24,24),xx.T@xx)
        saved=copy.deepcopy(package.to_data())
        package.block(tasks,17,self.spec,learning=False)
        self.assertEqual(saved,package.to_data())
        package.block(tasks,43,self.spec)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"package.json.gz"
            package.save(path)
            clone=CalibratedPackage.restore(path)
            with self.assertRaises(FileExistsError):
                package.save(path)
            self.assertEqual(clone.block(tasks,44,self.spec),package.block(tasks,44,self.spec))
            self.assertEqual(clone.to_data(),package.to_data())

    def test_window_and_fresh_checks_survive_resume(self):
        ref = np.zeros(SIZE)
        ref[0] = 10000
        ref[1] = 10000
        changed = np.zeros(SIZE)
        changed[0] = 500
        changed[1 + 2*24 + 2] = 500
        learner = Alignment(ref,checked=True,window=1000)
        learner.observe(changed)
        self.assertEqual(learner.permutation,IDENTITY)
        clone = Alignment.from_data(json.loads(json.dumps(learner.to_data())))
        for f in (learner,clone):
            f.observe(changed)
            self.assertEqual(f.permutation[2],0)
            f.observe(ref/20)
            f.observe(ref/20)
            self.assertEqual(f.permutation,IDENTITY)
            self.assertEqual(f.recent[0],1000)
        self.assertEqual(learner.to_data(),clone.to_data())
        for gate in ("confirm","protect"):
            a=Alignment(ref,checked=True,**{gate:True})
            a.observe(changed*100)
            self.assertEqual(a.permutation[2],0)
            self.assertEqual(Alignment.from_data(a.to_data()).to_data(),a.to_data())
        with self.assertRaises(ValueError):
            Alignment(ref,checked=True,confirm=True,protect=True)
        with self.assertRaises(ValueError):
            Alignment(ref,window=-1)

    def test_reflection_is_an_observational_symmetry(self):
        self.assertEqual(reflection_check(),1640)
