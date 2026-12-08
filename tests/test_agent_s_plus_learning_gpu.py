import random,unittest
from static_agent_training.initialize import I,K,pair_id,term_id
from static_agent_training.experimental.agent_s import AgentS
from static_agent_training.experimental.agent_s_plus import AgentSPlus
from static_agent_training.experimental.agent_s_plus_feedback_clock import evaluate
class LearningGPUParityTests(unittest.TestCase):
 def test_native_gpu_online_cover_and_decay(self):
  try:
   import cupy as cp
   if not cp.cuda.runtime.getDeviceCount():self.skipTest('No CUDA GPU')
  except ImportError:self.skipTest('CuPy unavailable')
  from static_agent_training.experimental.agent_s_plus_learning_gpu import scores,adapted
  import numpy as np
  terms={term_id(I):I,term_id(K):K};pairs={pair_id(I,I):(I,I),pair_id(K,I):(K,I)};rng=random.Random(11)
  m=AgentSPlus(AgentS(pairs,[[rng.gauss(0,.5) for _ in range(25)] for _ in pairs],[[rng.gauss(0,2) for _ in range(24)] for _ in terms],[[rng.gauss(0,1) for _ in range(9)] for _ in terms],[[0.] for _ in terms],terms=terms,width=24,balanced_input=True,regions=2));before=m.to_data();tasks=[(-10,10),(10,-10),(0,-3),(2,2)]*5
  cpu=evaluate(m,tasks,seed=31,clock='local',feedback_half_life=100);gpu=scores([m],tasks,seed=31,feedback_half_life=100)[0]
  for k in gpu:
   if k in cpu:self.assertEqual(cpu[k],gpu[k],k)
  self.assertEqual(gpu,scores([m],tasks,seed=31,feedback_half_life=100,_cached_costs=False)[0]);self.assertEqual(gpu,scores([m],tasks,seed=31,feedback_half_life=100,_cooperative=True)[0]);self.assertEqual(cpu['state']['permutation'],gpu['_cover_state']['permutation']);np.testing.assert_allclose(cpu['state']['evidence'],gpu['_cover_state']['evidence'],rtol=1e-11,atol=1e-9);self.assertEqual(m.to_data(),before);self.assertEqual(adapted(m,gpu).base.to_data(),m.base.to_data())
