import copy,random,unittest
from static_agent_training.evolution import TrainingConfig
from static_agent_training.experimental.agent_s_expectation_bridge import build
from static_agent_training.experimental.agent_s_bridge import evaluate as frozen
from static_agent_training.experimental.agent_s_expectation_bridge import AgentSExpectationBridge,create,evaluate,materialize
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experimental.agent_s import AgentS
from pathlib import Path

class ExpectationBridgeTests(unittest.TestCase):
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
 def test_native_gpu_parity_and_multiple_candidate_results(self):
  from static_agent_training.experimental.agent_s_expectation_bridge_gpu import scores,scores_initial
  import numpy as np
  for learning in [False,True]:
   cpu=evaluate(self.state,self.tasks,seed=31,learning=learning);gpu=scores_initial([self.model,self.model],self.tasks,seed=31,bridge_learning=learning)
   self.assertEqual(len(gpu),2)
   for g in gpu:
    for key in ['successes','rounds','actions','emitted','tested','correct','logical_beta_steps','internal_emissions','cover_updates','bridge_tested','bridge_correct','bridge_activation_emissions']:self.assertEqual(cpu[key],g[key],key)
    self.assertEqual(cpu['state']['permutation'],g['state']['permutation']);np.testing.assert_allclose(cpu['state']['evidence'],g['state']['evidence'],rtol=1e-13,atol=1e-13)
    self.assertEqual(g['state']['source'],self.state['source']);self.assertEqual(g['state']['bank_covers'],self.state['bank_covers'])
   a=evaluate(cpu['state'],self.tasks,seed=42,learning=learning);b=scores([gpu[0]['state']],self.tasks,seed=42,bridge_learning=learning)[0];self.assertEqual(a['successes'],b['successes']);self.assertEqual(a['state']['permutation'],b['state']['permutation'])
   if not learning:self.assertEqual(cpu['state'],self.state)
 def test_bridge_expectation_cannot_become_physical_action(self):
  d=self.model.to_data();d['emission_logits']=[[-1000.] for _ in self.model.term_ids];d['expectation_logits']=[[1000. if (112>>(23-j))&1 else -1000. for j in range(24)] for _ in self.model.term_ids];m=AgentSExpectationBridge.from_data(d);state=create(m);before=copy.deepcopy(state);r=evaluate(state,self.tasks,seed=31,trace=True)
  self.assertGreater(r['bridge_tested'],0);self.assertEqual(r['bridge_activation_emissions'],0);self.assertEqual(r['actions'],0);self.assertGreater(r['cover_updates'],0);self.assertEqual(state,before)
  self.assertTrue(all(e['mode']=='expectation' for e in r['trace'] if e['bank']<0 and e['status']=='NORMAL'))
  effective=materialize(r['state']);p=r['state']['permutation'];self.assertEqual(effective.core.expectations,[[v[j] for j in p] for v in m.core.expectations]);self.assertEqual(effective.target_logits,m.target_logits);self.assertEqual(effective.core.mode_logits,m.core.mode_logits);self.assertEqual(effective.structure,m.structure);self.assertEqual([x.to_data() for x in effective.parents],[x.to_data() for x in m.parents])
 def test_downstream_expectations_do_not_update_bridge(self):
  d=self.model.to_data();d['emission_logits']=[[1000.] for _ in self.model.term_ids];m=AgentSExpectationBridge.from_data(d);state=create(m);r=evaluate(state,self.tasks,seed=31,trace=True)
  self.assertEqual(r['bridge_tested'],0);self.assertEqual(r['cover_updates'],0);self.assertEqual(r['state'],state);self.assertGreater(r['bridge_activation_emissions'],0)
 def test_own_feedback_matches_the_covering_objective(self):
  import math,numpy as np
  r=evaluate(self.state,self.tasks,seed=31,trace=True);ev=np.zeros((24,24));factor=2**(-1/10000);count=0
  for event in r['trace']:
   if event['kind']!='bridge' or event['observation'] is None:continue
   z=self.model.core.expectations[self.model.output_index[event['result']]];obs=int(event['observation'],16);ev*=factor;count=max(1,int(math.floor(count*factor+.5))) if count else 0;supported=False
   for i,x in enumerate(z):
    for j in range(24):
     y=(obs>>(23-j))&1;v=max(0.,math.log(2)-(max(x,0)-x*y+math.log1p(math.exp(-abs(x)))));ev[i,j]+=v;supported|=v>0
   if supported:count+=1
  self.assertEqual(r['state']['evidence_count'],count);np.testing.assert_allclose(r['state']['evidence'],ev,rtol=1e-13,atol=1e-13)
 def test_opt_in_specialist_learning_native_gpu(self):
  from static_agent_training.experimental.agent_s_expectation_bridge_gpu import scores
  import numpy as np
  for bridge in [False,True]:
   cpu=evaluate(self.state,self.tasks,seed=31,learning=bridge,specialist_learning=True);gpu=scores([self.state,self.state],self.tasks,seed=31,bridge_learning=bridge,specialist_learning=True)
   self.assertEqual(len(gpu),2)
   for g in gpu:
    for k in ['successes','actions','tested','correct','rounds','emitted','cover_updates','bridge_tested','bridge_correct','bank_tested','bank_cover_updates']:self.assertEqual(cpu[k],g[k],k)
    self.assertEqual(cpu['state']['permutation'],g['state']['permutation']);np.testing.assert_allclose(cpu['state']['evidence'],g['state']['evidence'],rtol=1e-12,atol=1e-12)
    for a,b in zip(cpu['state']['bank_covers'],g['state']['bank_covers']):self.assertEqual(a['permutation'],b['permutation']);np.testing.assert_allclose(a['evidence'],b['evidence'],rtol=1e-12,atol=1e-12)
   self.assertGreater(sum(cpu['bank_cover_updates']),0)
   a=evaluate(cpu['state'],self.tasks,seed=42,learning=bridge,specialist_learning=True);b=scores([gpu[0]['state']],self.tasks,seed=42,bridge_learning=bridge,specialist_learning=True)[0];self.assertEqual(a['successes'],b['successes']);self.assertEqual(a['state']['permutation'],b['state']['permutation'])
   self.assertEqual(cpu['state']['source'],self.state['source'])
 def test_rewired_environment_is_external_and_frozen(self):
  from static_agent_training.experimental.agent_s_plus_environment import RewiredNumberLine
  identity=RewiredNumberLine(tuple(range(24)))
  a=evaluate(self.state,self.tasks,seed=31,learning=False);b=evaluate(self.state,self.tasks,seed=31,learning=False,environment=identity)
  for k in ['successes','actions','tested','correct','rounds']:self.assertEqual(a[k],b[k])
  c=evaluate(self.state,self.tasks,seed=31,learning=False,environment=RewiredNumberLine.create(),trace=True)
  self.assertEqual(c['state'],self.state)
  self.assertNotEqual([e['observation'] for e in c['trace'] if e['observation']],[e['observation'] for e in evaluate(self.state,self.tasks,seed=31,learning=False,trace=True)['trace'] if e['observation']])
 def test_serialization_and_head_evolution(self):
  self.assertEqual(AgentSExpectationBridge.from_data(self.model.to_data()).to_data(),self.model.to_data())
  from static_agent_training.evolution import TrainingConfig
  parent=self.model;rng=random.Random(51);cfg=TrainingConfig();seeds=[tuple(v) for v in self.model.structure.pairs.values()][:1]
  child,_=build(seeds,[cfg.chain_budget],rng,cfg,parents=list(parent.parents),parent=parent,mutate_weights=False,inherited_structure=(parent.structure,[]))
  self.assertEqual(child.core.expectations,parent.core.expectations);self.assertEqual(child.core.mode_logits,parent.core.mode_logits)
if __name__=='__main__':unittest.main()
