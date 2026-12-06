import unittest
from tests.test_agent_s_frozen_gpu import FrozenBatchTests
from static_agent_training.experimental.agent_s_plus import evaluate
class ResidentTests(unittest.TestCase):
 def test_complete_trace_parity_and_prefixes(self):
  try:
   from static_agent_training.experimental.agent_s_frozen_resident import ResidentFrozen
   import cupy as cp
   cp.cuda.runtime.getDeviceCount()
  except Exception as e:self.skipTest(str(e))
  models=FrozenBatchTests().models();backend=ResidentFrozen(models);checked=backend.check_prefixes([0,1,2,3,4,6,32,64,128]);self.assertGreater(checked,0)
  jobs=[(i,t,f'resident:{i}:{j}') for i in range(2) for j,t in enumerate([(0,-3),(0,3),(-20,20),(20,-20),(4,4),(0,1)])];result=backend.evaluate(jobs,trace=True)
  for k,(i,t,s) in enumerate(jobs):
   ref=evaluate(models[i],[t],seed=s,learning='off',trace=True)
   self.assertEqual(result['traces'][k],ref['trace'],k)
   for name,value in result['rows'][k].items():self.assertEqual(value,ref[name],(k,name))
