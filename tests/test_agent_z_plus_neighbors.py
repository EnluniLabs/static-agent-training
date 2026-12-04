import random
import unittest
from static_agent_training.experimental.agent_z import Structure
from static_agent_training.experimental.agent_z_plus import AgentZPlus
from static_agent_training.experimental.agent_z_environment import NeighborNumberLine
from static_agent_training.experimental.agent_z_kernels import NativeKernels,PythonKernels
from static_agent_training.experimental.agent_z_experiment import evaluate
from static_agent_training.initialize import I,K


class NeighborInputTests(unittest.TestCase):
    def test_measurements(self):
        world=NeighborNumberLine()
        seen=set()
        for position in range(-20,21):
            for goal in range(-20,21):
                signal=world.reset((position,goal))
                seen.add(signal)
                self.assertEqual(signal[:2],bytes((position&255,(goal-position)&255)))
                expected=0
                for d in (-2,-1,1,2):
                    point=position+d
                    expected=(expected<<2)|(2 if not -20<=point<=20 else int(point==goal))
                self.assertEqual(signal[2],expected)
                self.assertNotIn(signal[-1:],world.actions)
        self.assertEqual(len(seen),1681)

    def test_native_parity(self):
        structure,_=Structure.develop([(I,K)],max_transitions=3)
        rng=random.Random(3)
        embedding=[[rng.gauss(0,.5) for _ in range(25)] for _ in structure.pairs]
        continuation=[[rng.gauss(0,.5) for _ in range(24)] for _ in structure.pairs]
        a=AgentZPlus(structure,embedding,continuation,kernels=PythonKernels())
        b=AgentZPlus(structure,embedding,continuation,kernels=NativeKernels())
        for policy in ('batch','vote'):
            for mode in ('off','empirical','structural','both'):
                opts=dict(seed=17,learning=mode,action_policy=policy,return_weights=True)
                x=evaluate(a,[(-20,20),(19,17),(1,-3)],**opts)
                y=evaluate(b,[(-20,20),(19,17),(1,-3)],**opts)
                for key in ('embedding','continuation'):
                    for left,right in zip(x.pop(key),y.pop(key)):
                        for v,w in zip(left,right):
                            self.assertAlmostEqual(v,w,places=12)
                self.assertEqual(x,y)
