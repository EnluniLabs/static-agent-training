import unittest
from static_agent_training.experimental.agent_z import Structure
from static_agent_training.experimental.agent_z_plus import AgentZPlus
from static_agent_training.experimental.agent_z_kernels import NativeKernels,PythonKernels
from static_agent_training.experimental.agent_z_environment import NeighborNumberLine
from static_agent_training.experimental.agent_z_experiment import evaluate
from static_agent_training.initialize import I,pair_id


class EfficiencyTests(unittest.TestCase):
    def test_success_only_bonus_and_native_parity(self):
        key=pair_id(I,I);graph=Structure({key:(I,I)},{key:key})
        moves=NeighborNumberLine().actions
        for move,task,score in [(1,(0,10),1+.1*2/12),(5,(0,10),1+.1*10/12),
                                (1,(-20,20),0.)]:
            head=[1000. if moves[c]==move else -1000. for c in sorted(moves)]
            for kernel in (PythonKernels(),NativeKernels()):
                m=AgentZPlus(graph,[[0.]*25],[[0.]*24],regions=1,kernels=kernel,
                             action_logits=[head],mode_logits=[[1000.]])
                r=evaluate(m,[task],seed=7,learning='off',efficiency_bonus=.1)
                self.assertAlmostEqual(r['fitness'],score)
