import random
import unittest
from static_agent_training.experimental.agent_z import Structure,bits
from static_agent_training.experimental.agent_z_plus import AgentZPlus
from static_agent_training.experimental.agent_z_environment import BalancedNeighborNumberLine
from static_agent_training.experimental.agent_z_kernels import PythonKernels,NativeKernels
from static_agent_training.experimental.agent_z_experiment import evaluate,sample_mirrored_tasks,partitions
from static_agent_training.initialize import I,K


class BalancedInterfaceTests(unittest.TestCase):
    def test_reflection_preserves_feature_counts_in_each_partition(self):
        world=BalancedNeighborNumberLine();seen=set()
        for x in range(-20,21):
            for y in range(-20,21):
                signal=world.reset((x,y));seen.add(signal)
                a=bits(signal,24);b=bits(world.reset((-x,-y)),24)
                for r in range(2):
                    self.assertEqual(sum(a[r::2]),sum(b[r::2]))
        self.assertEqual(len(seen),1681)

    def test_training_and_heldout_tasks_are_exact_reflections(self):
        split=partitions(7,include_zero=True)
        for name in ('training','assessment'):
            for seed in ('7:test','7:train:0','7:train:999'):
                right=sample_mirrored_tasks(seed,500,split[name],right_only=True)
                left=sample_mirrored_tasks(seed,500,[-g for g in split[name]],left_only=True)
                self.assertEqual(left,[(-x,-y) for x,y in right])

    def test_native_parity(self):
        graph,_=Structure.develop([(I,K)],max_transitions=3)
        rng=random.Random(7)
        e=[[rng.gauss(0,.5) for _ in range(25)] for _ in graph.pairs]
        c=[[rng.gauss(0,.5) for _ in range(24)] for _ in graph.pairs]
        a=[[rng.gauss(0,.5) for _ in range(9)] for _ in graph.pairs]
        g=[[rng.gauss(0,.5)] for _ in graph.pairs]
        models=[AgentZPlus(graph,e,c,action_logits=a,mode_logits=g,balanced_input=True,kernels=k)
                for k in (PythonKernels(),NativeKernels())]
        for mode in ('off','empirical','structural','both'):
            for policy in ('batch','vote'):
                opts=dict(seed=31,learning=mode,action_policy=policy,return_weights=True,efficiency_bonus=.1)
                x,y=[evaluate(m,[(-20,20),(19,-18),(0,2)],**opts) for m in models]
                for name in ('embedding','continuation'):
                    for left,right in zip(x.pop(name),y.pop(name)):
                        for v,w in zip(left,right):self.assertAlmostEqual(v,w,places=12)
                self.assertEqual(x['successes'],y['successes'])
                self.assertEqual(x['rounds'],y['rounds'])
                self.assertAlmostEqual(x['fitness'],y['fitness'])
        saved=models[0].to_data()
        self.assertEqual(AgentZPlus.from_data(saved).to_data(),saved)
