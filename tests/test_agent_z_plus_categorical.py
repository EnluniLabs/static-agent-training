import random
import unittest
from static_agent_training.experimental.agent_z import Structure
from static_agent_training.experimental.agent_z_plus import AgentZPlus
from static_agent_training.experimental.agent_z_plus_merge import merge_agents
from static_agent_training.experimental.agent_z_experiment import evaluate
from static_agent_training.experimental.agent_z_environment import NeighborNumberLine
from static_agent_training.experimental.agent_z_kernels import NativeKernels,PythonKernels
from static_agent_training.initialize import I,K,pair_id


class CategoricalActionTests(unittest.TestCase):
    def test_each_five_step_action_is_independently_selectable(self):
        key=pair_id(I,I)
        structure=Structure({key:(I,I)},{key:key})
        codes=sorted(NeighborNumberLine().actions)
        mapping=NeighborNumberLine().actions
        # Existing bit distribution always requests an action through the +1 wire.
        continuation=[0.]*16+[1000. if (0x78>>(7-j))&1 else -1000. for j in range(8)]
        for move,task in [(5,(-20,20)),(-5,(20,-20))]:
            head=[1000. if mapping[wire]==move else -1000. for wire in codes]
            for kernels in (PythonKernels(),NativeKernels()):
                model=AgentZPlus(structure,[[0.]*25],[continuation],regions=1,
                                 kernels=kernels,action_logits=[head])
                original=model.to_data()
                result=evaluate(model,[task],seed=7,learning='both')
                self.assertEqual(result['successes'],1)
                self.assertEqual(result['rounds'],8)
                self.assertEqual(model.to_data(),original)
                self.assertEqual(AgentZPlus.from_data(original).to_data(),original)

    def test_python_native_parity_and_frozen_action_heads(self):
        structure,_=Structure.develop([(I,K)],max_transitions=3)
        rng=random.Random(4)
        embedding=[[rng.gauss(0,.5) for _ in range(25)] for _ in structure.pairs]
        continuation=[[rng.gauss(0,.5) for _ in range(24)] for _ in structure.pairs]
        heads=[[rng.gauss(0,.5) for _ in range(9)] for _ in structure.pairs]
        models=[AgentZPlus(structure,embedding,continuation,action_logits=heads,kernels=k)
                for k in (PythonKernels(),NativeKernels())]
        for mode in ('off','empirical','structural','both'):
            for policy in ('batch','vote'):
                opts=dict(seed=19,learning=mode,action_policy=policy,return_weights=True)
                a,b=[evaluate(m,[(-20,20),(18,-13),(0,5)],**opts) for m in models]
                for key in ('embedding','continuation'):
                    for x,y in zip(a.pop(key),b.pop(key)):
                        for v,w in zip(x,y):
                            self.assertAlmostEqual(v,w,places=12)
                self.assertEqual(a,b)
                for model in models:
                    self.assertEqual(model.action_logits,heads)
        self.assertEqual(merge_agents(*models).action_logits,heads)
