import random
import unittest
from static_agent_training.experimental.agent_z import Structure,Chain
from static_agent_training.experimental.agent_z_plus import AgentZPlus
from static_agent_training.experimental.agent_z_plus_merge import merge_agents
from static_agent_training.experimental.agent_z_kernels import NativeKernels,PythonKernels
from static_agent_training.experimental.agent_z_environment import NeighborNumberLine
from static_agent_training.experimental.agent_z_experiment import evaluate
from static_agent_training.initialize import I,K,pair_id


class EvolvedModeTests(unittest.TestCase):
    def test_prediction_bytes_cannot_change_emission_type(self):
        key=pair_id(I,I);structure=Structure({key:(I,I)},{key:key})
        row=[-1000.]*16+[1000. if (0x78>>(7-j))&1 else -1000. for j in range(8)]
        model=AgentZPlus(structure,[[0.]*25],[row],regions=1,
                        action_logits=[[0.]*9],mode_logits=[[-1000.]])
        world=NeighborNumberLine();world.reset((0,20))
        _,feedback,_=model.step((Chain(0,key),),world,random.Random(1))
        self.assertEqual(world.position,0)
        self.assertEqual(world.remaining,12)
        self.assertEqual(feedback.recipients,{0})
        self.assertEqual(model.mode_logits,[[-1000.]])
        self.assertEqual(model.action_logits,[[0.]*9])

    def test_python_native_parity_and_frozen_gate(self):
        structure,_=Structure.develop([(I,K)],max_transitions=3)
        rng=random.Random(5)
        embedding=[[rng.gauss(0,.5) for _ in range(25)] for _ in structure.pairs]
        continuation=[[rng.gauss(0,.5) for _ in range(24)] for _ in structure.pairs]
        actions=[[rng.gauss(0,.5) for _ in range(9)] for _ in structure.pairs]
        modes=[[rng.gauss(0,.5)] for _ in structure.pairs]
        models=[AgentZPlus(structure,embedding,continuation,regions=2,kernels=k,
                          action_logits=actions,mode_logits=modes)
                for k in (PythonKernels(),NativeKernels())]
        for mode in ('off','empirical','structural','both'):
            for policy in ('batch','vote'):
                opts=dict(seed=8,learning=mode,action_policy=policy,return_weights=True)
                a,b=[evaluate(m,[(-20,20),(12,-8),(0,4)],**opts) for m in models]
                for key in ('embedding','continuation'):
                    for left,right in zip(a.pop(key),b.pop(key)):
                        for x,y in zip(left,right):
                            self.assertAlmostEqual(x,y,places=12)
                self.assertEqual(a,b)
                for m in models:
                    self.assertEqual(m.mode_logits,modes)
                    self.assertEqual(m.action_logits,actions)
        saved=models[0].to_data()
        self.assertEqual(AgentZPlus.from_data(saved).to_data(),saved)
        self.assertEqual(merge_agents(*models).mode_logits,modes)

    def test_actions_still_execute_when_prediction_bits_favor_zero(self):
        key=pair_id(I,I);structure=Structure({key:(I,I)},{key:key})
        mapping=NeighborNumberLine().actions
        heads=[1000. if mapping[c]==5 else -1000. for c in sorted(mapping)]
        for kernels in (PythonKernels(),NativeKernels()):
            model=AgentZPlus(structure,[[0.]*25],[[-1000.]*24],regions=1,kernels=kernels,
                            action_logits=[heads],mode_logits=[[1000.]])
            result=evaluate(model,[(-20,20)],seed=1,learning='both')
            self.assertEqual(result['successes'],1)
            self.assertEqual(result['rounds'],8)
