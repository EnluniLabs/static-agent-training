import unittest
from static_agent_training.initialize import I,K,pair_id,term_id
from static_agent_training.experimental.agent_s import AgentS
from static_agent_training.experimental.agent_s_plus import AgentSPlus,evaluate
from static_agent_training.experimental.agent_s_frozen_gpu import FrozenBatch
class FrozenBatchTests(unittest.TestCase):
 def models(self):
  pairs={pair_id(I,I):(I,I),pair_id(I,K):(I,K),pair_id(K,I):(K,I)};terms={term_id(I):I,term_id(K):K};models=[]
  for seed in [1,2]:
   import random
   r=random.Random(seed);models.append(AgentSPlus(AgentS(pairs,[[r.gauss(0,.5) for _ in range(25)] for _ in pairs],[[r.gauss(0,.5) for _ in range(24)] for _ in terms],[[r.gauss(0,.5) for _ in range(9)] for _ in terms],[[0.] for _ in terms],terms=terms,width=24,regions=2,balanced_input=True,reduction_budget=3)))
  return models
 def check(self,backend):
  models=self.models();before=[m.to_data() for m in models];jobs=[(i,task,f'gpu-parity:{i}:{j}') for i in range(2) for j,task in enumerate([(0,-3),(0,3),(-20,20),(20,-20),(4,4),(0,1)])]
  batch=FrozenBatch(models,backend=backend);result=batch.evaluate(jobs,trace=True,check_probabilities=backend=='gpu')
  for k,(i,task,seed) in enumerate(jobs):
   ref=evaluate(models[i],[task],seed=seed,learning='off',trace=True)
   for name,value in result['rows'][k].items():self.assertEqual(value,ref[name],(backend,k,name))
   self.assertEqual(result['traces'][k],ref['trace'],(backend,k))
  self.assertEqual(before,[m.to_data() for m in models]);return result
 def test_cpu_batch_exact_native_trace(self):self.check('cpu')
 def test_gpu_batch_native_trace(self):
  try:
   import cupy as cp
   cp.cuda.runtime.getDeviceCount()
  except Exception as e:self.skipTest(str(e))
  self.check('gpu')
