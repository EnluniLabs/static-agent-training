import copy,random,unittest
from static_agent_training.evolution import TrainingConfig
from static_agent_training.experimental.agent_s_bridge_experiment import build
from static_agent_training.experimental.agent_s_bridge import evaluate as frozen
from static_agent_training.experimental.agent_s_plus_learning_bridge import create,evaluate,materialize
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experimental.agent_s import AgentS
from pathlib import Path

class LearningBridgeTests(unittest.TestCase):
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
 def test_learning_combinations_native_gpu_and_isolation(self):
  from static_agent_training.experimental.agent_s_plus_learning_bridge_gpu import scores
  import numpy as np
  for bridge in [False,True]:
   for banks in [False,True]:
    initial=copy.deepcopy(self.state);cpu=evaluate(initial,self.tasks,seed=31,bridge_learning=bridge,specialist_learning=banks);gpu=scores([initial,initial],self.tasks,seed=31,bridge_learning=bridge,specialist_learning=banks)
    self.assertEqual(len(gpu),2);self.assertEqual(initial,self.state);self.assertEqual(cpu['state']['source'],self.state['source'])
    for g in gpu:
     for key in ['successes','actions','tested','correct','rounds','emitted','logical_beta_steps','cover_updates','bank_cover_updates','bank_tested']:self.assertEqual(cpu[key],g[key],(bridge,banks,key))
     self.assertEqual(cpu['state']['permutation'],g['state']['permutation']);np.testing.assert_allclose(cpu['state']['evidence'],g['state']['evidence'],rtol=1e-12,atol=1e-12)
     for a,b in zip(cpu['state']['bank_covers'],g['state']['bank_covers']):
      self.assertEqual(a['permutation'],b['permutation']);self.assertEqual(a['evidence_count'],b['evidence_count']);np.testing.assert_allclose(a['evidence'],b['evidence'],rtol=1e-12,atol=1e-12);self.assertEqual(a['source'],b['source'])
    if not bridge:self.assertEqual(cpu['state']['permutation'],self.state['permutation']);self.assertEqual(cpu['state']['evidence'],self.state['evidence'])
    if not banks:self.assertEqual(cpu['state']['bank_covers'],self.state['bank_covers'])
    if not bridge and not banks:self.assertEqual(cpu['state'],self.state);self.assertEqual(cpu['successes'],frozen(self.model,self.tasks,seed=31)['successes'])
    for cover,parent in zip(cpu['state']['bank_covers'],self.model.parents):
     self.assertEqual(cover['source'],parent.to_data())
    m=materialize(cpu['state']);self.assertEqual(m.target_logits,self.model.target_logits);self.assertEqual(m.structure,self.model.structure)
    cont=evaluate(cpu['state'],self.tasks,seed=42,bridge_learning=bridge,specialist_learning=banks);cg=scores([gpu[0]['state']],self.tasks,seed=42,bridge_learning=bridge,specialist_learning=banks)[0]
    self.assertEqual(cont['successes'],cg['successes']);self.assertEqual(cont['state']['permutation'],cg['state']['permutation'])
 def test_fresh_population_setup_matches_restored_state_path(self):
  from static_agent_training.experimental.agent_s_plus_learning_bridge_gpu import scores,scores_initial
  import numpy as np
  a=scores([self.state],self.tasks,seed=31)[0];b=scores_initial([self.model],self.tasks,seed=31)[0]
  for k in a:
   if k!='state':self.assertEqual(a[k],b[k],k)
  self.assertEqual(a['state']['permutation'],b['state']['permutation'])
  for x,y in zip(a['state']['bank_covers'],b['state']['bank_covers']):self.assertEqual(x['permutation'],y['permutation']);np.testing.assert_allclose(x['evidence'],y['evidence'],rtol=1e-13,atol=1e-13)
  with self.assertRaises(ValueError):scores([a['state']],self.tasks,seed=31,_models=[self.model])
if __name__=='__main__':unittest.main()
