import copy,random,unittest
from static_agent_training.evolution import TrainingConfig
from static_agent_training.experimental.agent_s_bridge_experiment import build
from static_agent_training.experimental.agent_s_bridge import evaluate as frozen
from static_agent_training.experimental.agent_s_plus_input_bridge import create,evaluate,materialize
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experimental.agent_s import AgentS
from pathlib import Path

class InputBridgeTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  p=Path('builds/agent-s-plus/build-001/bridging/frozen-specialists')
  if not p.exists():raise unittest.SkipTest('Archived build specialists unavailable')
  parents=[AgentS.from_data(read_z_artifact(p/(s+'-frozen.json.gz'))) for s in ['left','right']]
  # Normal closed identity term gives an interpretable coherent self-loop.
  identity=('lam',('var',0))
  # Use the repository generator so AST conventions stay native.
  from static_agent_training.initialize import generate_term
  rng=random.Random(11);cfg=TrainingConfig();seeds=[(generate_term(rng,cfg.mutation.generator),generate_term(rng,cfg.mutation.generator)) for _ in range(cfg.initial_pairs)]
  cls.model,_=build(seeds,[cfg.chain_budget]*len(seeds),rng,cfg,parents=parents)
  cls.state=create(cls.model);cls.tasks=[(-10,8),(10,-8),(-3,4),(3,-4)]*5
 def test_disabled_matches_frozen_and_preserves_state(self):
  state=copy.deepcopy(self.state);a=evaluate(state,self.tasks,seed=31,learning=False);b=frozen(self.model,self.tasks,seed=31)
  for key in b:self.assertEqual(a[key],b[key],key)
  self.assertEqual(a['state'],state);self.assertEqual(state,self.state)
 def test_only_bridge_input_operator_changes(self):
  state=copy.deepcopy(self.state);a=evaluate(state,self.tasks,seed=31)
  self.assertGreater(a['bridge_tested'],0);self.assertGreater(a['cover_updates'],0);self.assertEqual(a['state']['source'],state['source']);self.assertEqual(state,self.state);self.assertEqual(sorted(a['state']['permutation']),list(range(24)))
  m=materialize(a['state']);self.assertEqual([p.to_data() for p in m.parents],[p.to_data() for p in self.model.parents]);self.assertEqual(m.target_logits,self.model.target_logits);self.assertEqual(m.structure,self.model.structure)
 def test_evidence_uses_actual_frozen_prediction_and_feedback(self):
  import math,numpy as np
  a=evaluate(self.state,self.tasks,seed=31,trace=True)
  evidence=np.zeros((24,24));count=0;decay=2**(-1/10000)
  for event in a['trace']:
   if event['kind']!='inherited' or event['observation'] is None:continue
   bank=self.model.parents[event['bank']];z=bank.expectations[bank.output_index[event['result']]];obs=int(event['observation'],16)
   evidence*=decay;count=max(1,int(math.floor(count*decay+.5))) if count else 0;supported=False
   for i,x in enumerate(z):
    for j in range(24):
     y=(obs>>(23-j))&1;v=max(0.,math.log(2)-(max(x,0)-x*y+math.log1p(math.exp(-abs(x)))));evidence[i,j]+=v;supported|=v>0
   if supported:count+=1
  np.testing.assert_allclose(a['state']['evidence'],evidence,rtol=1e-13,atol=1e-13);self.assertEqual(a['state']['evidence_count'],count)
 def test_no_executed_expectation_gives_no_update(self):
  a=evaluate(self.state,[(0,0)],seed=4)
  self.assertEqual(a['tested'],0);self.assertEqual(a['state'],self.state)
 def test_native_gpu_parity_and_continuation(self):
  from static_agent_training.experimental.agent_s_plus_input_bridge_gpu import scores
  import numpy as np
  for enabled in [False,True]:
   cpu=evaluate(self.state,self.tasks,seed=31,learning=enabled);gpu=scores([self.state,self.state],self.tasks,seed=31,learning=enabled)
   for g in gpu:
    for key in ['successes','actions','tested','correct','rounds','emitted','logical_beta_steps','cover_updates']:self.assertEqual(cpu[key],g[key],key)
    self.assertEqual(cpu['state']['permutation'],g['state']['permutation']);self.assertEqual(cpu['state']['evidence_count'],g['state']['evidence_count']);np.testing.assert_allclose(cpu['state']['evidence'],g['state']['evidence'],rtol=1e-12,atol=1e-12)
   a=evaluate(cpu['state'],self.tasks,seed=42,learning=enabled);b=scores([gpu[0]['state']],self.tasks,seed=42,learning=enabled)[0];self.assertEqual(a['successes'],b['successes']);self.assertEqual(a['state']['permutation'],b['state']['permutation'])
   reference=scores([self.state],self.tasks,seed=31,learning=enabled,_reference=True)[0]
   self.assertEqual(reference['state']['permutation'],gpu[0]['state']['permutation']);self.assertEqual(reference['successes'],gpu[0]['successes']);np.testing.assert_allclose(reference['state']['evidence'],gpu[0]['state']['evidence'],rtol=1e-13,atol=1e-13)
if __name__=='__main__':unittest.main()
