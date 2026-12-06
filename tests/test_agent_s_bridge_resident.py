import unittest,random
from static_agent_training.initialize import I,K,pair_id,term_id
from static_agent_training.experimental.agent_s import AgentS
from static_agent_training.experimental.agent_s_bridge import AgentSBridge,evaluate
class BridgeResidentTests(unittest.TestCase):
 def models(self):
  rng=random.Random(19);pairs={pair_id(I,I):(I,I),pair_id(I,K):(I,K),pair_id(K,I):(K,I)};terms={term_id(I):I,term_id(K):K}
  parents=[AgentS(pairs,[[rng.gauss(0,.5) for _ in range(25)] for q in pairs],[[rng.gauss(0,.5) for _ in range(24)] for t in terms],[[rng.gauss(0,.5) for _ in range(9)] for t in terms],[[0.] for t in terms],terms=terms,width=24,regions=2,balanced_input=True,reduction_budget=3) for _ in range(2)];models=[]
  for _ in range(2):
   n=sum(len(p.ids) for p in parents)+len(pairs);models.append(AgentSBridge(parents,pairs,terms,[[rng.gauss(0,.5) for _ in range(25)] for q in pairs],[[rng.gauss(0,.5) for _ in range(n)] for t in terms],reduction_budget=3))
  return models
 def test_native_trace_and_population_parity(self):
  try:
   from static_agent_training.experimental.agent_s_bridge_resident import ResidentBridge
   import cupy as cp
   cp.cuda.runtime.getDeviceCount()
  except Exception as e:self.skipTest(str(e))
  models=self.models();before=[m.to_data() for m in models];gpu=ResidentBridge(models);jobs=[(i,t,f'bridge-gpu:{i}:{j}') for i in range(2) for j,t in enumerate([(0,-3),(0,3),(-20,20),(20,-20),(4,4),(0,1)])];rows=gpu.evaluate(jobs,trace=True)
  for k,(i,t,s) in enumerate(jobs):
   ref=evaluate(models[i],[t],seed=s,trace=True,learning='off');self.assertEqual(rows['traces'][k],ref['trace'],k)
   for name,value in rows['rows'][k].items():self.assertEqual(value,ref[name],(k,name))
  tasks=[(0,-3),(0,3),(-20,20),(20,-20)];seeds=[f'aggregate:{i}' for i in range(4)];aggregate=gpu.evaluate_population(tasks,episode_seeds=seeds)
  for i,m in enumerate(models):
   ref=[evaluate(m,[t],seed=s,learning='off') for t,s in zip(tasks,seeds)]
   for k,v in aggregate['rows'][i].items():self.assertEqual(v,4 if k=='episodes' else sum(x[k] for x in ref))
  self.assertEqual(before,[m.to_data() for m in models])

class SerialBridgeTests(unittest.TestCase):
 def test_native_continuous_stream_exact(self):
  try:
   from static_agent_training.experimental.agent_s_bridge_resident import ResidentBridge
   import cupy as cp
   cp.cuda.runtime.getDeviceCount()
  except Exception as e:self.skipTest(str(e))
  models=BridgeResidentTests().models();gpu=ResidentBridge(models);tasks=[(0,-3),(0,3),(4,4),(-20,20),(20,-20)]*3;result=gpu.evaluate_serial_population(tasks,seed='legacy-serial',trace=True)
  for i,m in enumerate(models):
   ref=evaluate(m,tasks,seed='legacy-serial',learning='off',trace=True)
   self.assertEqual(result['traces'][i],ref['trace'],i)
   for k,v in result['rows'][i].items():self.assertEqual(v,ref[k],(i,k))
