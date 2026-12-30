import json,math,unittest
from static_agent_training.initialize import I,K,S,pair_id,term_id
from static_agent_training.experimental.agent_s import AgentS,evaluate as baseline
from static_agent_training.experimental.agent_s_plus import AgentSPlus,evaluate,retained,represent
from static_agent_training.experimental.agent_s_plus_kernels import fit_cover

class AgentSPlusTests(unittest.TestCase):
 def model(self):
  extra=('abs',I);components=[I,K,S,extra];pairs={pair_id(I,t):(I,t) for t in components};terms={term_id(t):t for t in components}
  # Distinct column signatures across the first three term predictions.
  ordered=sorted(terms);rows=[[8. if (j>>c)&1 else -8. for j in range(8)] for c in range(3)]+[[float(j-3) for j in range(8)]]
  return AgentSPlus(AgentS(pairs,[[.1*(i+j) for j in range(9)] for i in range(len(pairs))],rows,[[0.]*9 for _ in terms],[[-1.] for _ in terms],terms=terms,width=8,balanced_input=False,regions=2))
 def test_identity_native_baseline_and_local_learning_agree(self):
  m=self.model();before=m.to_data();tasks=[(-20,20),(20,-20),(0,-3),(4,4)]*3
  for mode in ['off','local','local-legacy']:
   a=baseline(m.base,tasks,seed=81,learning='empirical' if mode=='local-legacy' else 'input-evidence' if mode=='local' else 'off',trace=True,return_weights=True)
   b=evaluate(m,tasks,seed=81,learning=mode,trace=True,return_state=True)
   for key,value in a.items():
    if key in ('embedding','expectations'):self.assertEqual(value,b['state'][key])
    else:self.assertEqual(value,b[key])
  self.assertEqual(before,m.to_data())
 def test_feedback_launches_into_an_occupied_region_and_pools_next_tick(self):
  pairs={pair_id(I,I):(I,I)}
  terms={term_id(I):I}
  m=AgentSPlus(AgentS(pairs,[[0.]*9],[[0.]*8],[[0.]*9],[[-1000.]],
                    terms=terms,width=8,balanced_input=False,regions=1))
  settings=dict(seed=10,round_limit=3,trace=True,learning='local')
  original=evaluate(m,[(0,-3)],**settings)
  expanded=evaluate(m,[(0,-3)],chains_per_region=2,**settings)
  self.assertEqual(expanded['trace'][0],original['trace'][0])
  self.assertEqual([r['pooled_chains'] for r in expanded['trace']],[1,2,2])
  self.assertEqual(expanded['pooled_arrivals'],2)
  self.assertEqual(expanded['trace'][1]['budget_before'],
                   expanded['trace'][0]['budget_after']+m.base.reduction_budget)
  self.assertEqual(expanded['tested'],3)
  self.assertEqual(evaluate(m,[(0,-3)],chains_per_region=1,**settings),original)
  with self.assertRaises(ValueError):
   evaluate(m,[(0,-3)],chains_per_region=17)
 def test_four_regions_and_four_live_slots(self):
  m=self.model()
  before=m.to_data()
  settings=dict(sensory_regions=4,chains_per_region=4,seed=7,trace=True,return_state=True)
  tasks=[(-20,20),(20,-20)]*3
  result=evaluate(m,tasks,**settings)
  self.assertEqual(result,evaluate(m,tasks,**settings))
  self.assertEqual(retained(result).regions,4)
  self.assertEqual(m.to_data(),before)
  self.assertEqual({r['region'] for r in result['trace']},{0,1,2,3})
  with self.assertRaises(ValueError):
   evaluate(m,tasks,sensory_regions=4,chains_per_region=5)
 def test_few_empirical_constraints_remap_unseen_output_globally(self):
  m=self.model();truth=[4,7,0,5,6,1,2,3];logits=m.base.expectations[:3]
  observations=[represent(sum(int(v>0)<<(7-j) for j,v in enumerate(row)),truth,8) for row in logits]
  adapted=fit_cover(m,logits,observations)
  self.assertEqual(adapted.permutation,truth)
  # Fourth output term was never included as learning evidence.
  self.assertEqual(adapted.expectations[3],[m.base.expectations[3][j] for j in truth])
  for q,row in enumerate(adapted.embedding):self.assertEqual(row,[m.base.embedding[q][0]]+[m.base.embedding[q][j+1] for j in truth])
  self.assertEqual(adapted.base.to_data(),m.base.to_data());self.assertEqual(adapted.structure.successors,m.structure.successors)
  self.assertEqual(adapted.reset_covering().to_data(),m.to_data())
  self.assertEqual(AgentSPlus.from_data(json.loads(json.dumps(adapted.to_data()))).to_data(),adapted.to_data())
 def test_incremental_fit_and_noncollapse_under_ambiguous_data(self):
  m=self.model();truth=[4,7,0,5,6,1,2,3];logits=m.base.expectations[:3];observations=[represent(sum(int(v>0)<<(7-j) for j,v in enumerate(row)),truth,8) for row in logits]
  a=fit_cover(m,logits,observations);b=m
  for row,obs in zip(logits,observations):b=fit_cover(b,[row],[obs])
  self.assertEqual(a.permutation,b.permutation);self.assertEqual(a.evidence,b.evidence)
  ambiguous=fit_cover(m,[[0.]*8]*20,[0]*20)
  self.assertEqual(ambiguous.permutation,list(range(8)));self.assertEqual(sorted(ambiguous.permutation),list(range(8)))
 def test_real_lifetime_feedback_updates_only_global_state(self):
  m=self.model();before=m.to_data();result=evaluate(m,[(0,-3),(10,-5)]*8,seed=8,learning='global',trace=True,return_state=True,environment_permutation=[4,7,0,5,6,1,2,3]);adapted=retained(result)
  self.assertGreater(result['tested'],0);self.assertEqual(adapted.evidence_count,result['tested'])
  self.assertGreater(result['cover_updates'],0);self.assertEqual(result['input_corrections'],0)
  self.assertEqual(m.to_data(),before);self.assertEqual(adapted.base.to_data(),m.base.to_data())
  self.assertEqual(sorted(adapted.permutation),list(range(8)))
  with self.assertRaises(ValueError):evaluate(adapted,[(0,-3)],learning='local')
  with self.assertRaises(ValueError):AgentSPlus(m.base,permutation=[0]*8)
 def test_unreliable_global_evidence_does_not_change_covering(self):
  m=self.model()
  for logits,observations in [([[0.]*8]*8,[0]*8),([[8.]*8]*8,[0]*8),([[-8.]*8]*8,[255]*8)]:
   changed=fit_cover(m,logits,observations)
   self.assertEqual(changed.permutation,m.permutation);self.assertEqual(changed.evidence,m.evidence);self.assertEqual(changed.evidence_count,0);self.assertEqual(changed.embedding,m.embedding);self.assertEqual(changed.expectations,m.expectations)
 def test_legacy_evidence_is_loaded_but_cannot_mix_with_new_objective(self):
  m=self.model();logits=m.base.expectations[:3];observations=[sum(int(v>0)<<(7-j) for j,v in enumerate(row)) for row in logits]
  legacy=fit_cover(m,logits,observations,objective='nll');data=legacy.to_data();data['schema_version']=AgentSPlus.legacy_schema;data.pop('cover_objective');restored=AgentSPlus.from_data(data)
  self.assertEqual(restored.cover_objective,'nll');self.assertEqual(restored.evidence,legacy.evidence)
  with self.assertRaises(ValueError):fit_cover(restored,logits,observations)
  with self.assertRaises(ValueError):evaluate(restored,[(0,-3)],learning='global')
  result=evaluate(restored,[(0,-3)],seed=2,learning='global-legacy',return_state=True)
  self.assertEqual(result['state']['cover_objective'],'nll')
  reset=restored.reset_covering();self.assertEqual(reset.cover_objective,'positive-support');self.assertEqual(reset.evidence_count,0)
 def test_fixed_splus_does_not_learn_the_silent_failure_route(self):
  # Same two-anchor failure case, exercised through S+'s native local path.
  omega=('abs',('app',('var',0),('var',0)));pairs={pair_id(I,I):(I,I),pair_id(omega,omega):(omega,omega)};terms={term_id(t):t for p in pairs.values() for t in p};z=math.log(.99/.01)
  base=AgentS(pairs,[[math.log(4) if q==pair_id(I,I) else 0.]+[0.]*8 for q in sorted(pairs)],[[(-z if j<7 else z) for j in range(8)] for _ in terms],[[0.]*9 for _ in terms],[[-1000.] for _ in terms],terms=terms,width=8,balanced_input=False,regions=1,reduction_budget=1)
  m=AgentSPlus(base);result=evaluate(m,[(0,1)]*1000,seed=7,learning='local',round_limit=1,return_state=True);adapted=retained(result)
  self.assertEqual(adapted.expectations,base.expectations)
  frozen=evaluate(adapted,[(0,1)]*1000,seed=8,learning='off',round_limit=1)
  self.assertGreater(frozen['tested']/1000,.98);self.assertEqual(adapted.base.to_data(),base.to_data())
 def test_native_training_off_and_checkpoint_resume(self):
  import tempfile
  from pathlib import Path
  from unittest.mock import patch
  from static_agent_training.experimental.agent_s_plus_training import run
  from static_agent_training.experimental.agent_s_experiment import run as baseline_run
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);options=dict(population=3,generations=2,episodes=4,learning='off',direction='left',seed=29,round_limit=8)
   original=baseline_run(directory=root/'original',**options)
   with patch('static_agent_training.experimental.agent_s_kernels.NativeS.evaluate',side_effect=AssertionError('S fallback')):
    whole=run(directory=root/'whole',**options)
    run(directory=root/'resume',**(options|dict(generations=1)))
    resumed=run(directory=root/'resume',resume=True,**options)
   self.assertEqual(whole['history'],resumed['history']);self.assertEqual(whole['champion'],resumed['champion'])
   # Only the S+ history records these two configuration defaults.
   expected=[row|dict(move_cap=12,aggressive_structure=False) for row in original['history']]
   self.assertEqual(whole['history'],expected)
   self.assertEqual(whole['champion']['source'],original['champion'])
if __name__=='__main__':unittest.main()
