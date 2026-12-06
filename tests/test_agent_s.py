import json,random,unittest
from unittest.mock import patch
from static_agent_training.experimental.agent_s import AgentS,evaluate
from static_agent_training.experimental.agent_s_kernels import NativeS
from static_agent_training.experimental.agent_z import Structure
from static_agent_training.initialize import I,K,S,pair_id,term_id

class AgentSTests(unittest.TestCase):
 def model(self,kernels=None,regions=2):
  structure,_=Structure.develop([(I,K),(I,I),(('abs',I),K),(S,K)],budget=24,max_transitions=8)
  terms={term_id(t):t for pair in structure.pairs.values() for t in pair};rng=random.Random(28);rows=lambda n,w:[[rng.gauss(0,.5) for _ in range(w)] for _ in range(n)]
  return AgentS(structure.pairs,rows(len(structure.pairs),25),rows(len(terms),24),rows(len(terms),9),rows(len(terms),1),regions=regions,terms=terms,kernels=kernels,reduction_seed=23)
 def test_native_normalization_and_orientation(self):
  a=self.model(NativeS());b=AgentS.from_data(a.to_data(),kernels=NativeS())
  self.assertEqual(a.plan,b.plan)
  q=a.index[pair_id(I,K)];self.assertEqual(a.term_ids[a.plan['result'][q]],term_id(K))
  self.assertEqual(a.ids[a.plan['next'][q]],pair_id(K,I))
 def test_native_lifetimes_reproducibility_and_inherited_immutability(self):
  for regions in [1,2,4]:
   a=self.model(NativeS(),regions);before=json.loads(json.dumps(a.to_data()));b=AgentS.from_data(before,kernels=NativeS())
   for learning in ['off','empirical']:
    opts=dict(seed=512,learning=learning,trace=True,return_weights=True,round_limit=24)
    x=evaluate(a,[(-20,20),(20,-20),(0,3),(3,3),(5,-2)]*3,**opts)
    with patch('static_agent_training.reduction.normalize',side_effect=AssertionError('Python normalization callback')):y=evaluate(b,[(-20,20),(20,-20),(0,3),(3,3),(5,-2)]*3,**opts)
    self.assertEqual({k:v for k,v in x.items() if k!='expectations'},{k:v for k,v in y.items() if k!='expectations'})
    self.assertEqual(x['expectations'],y['expectations'])
    self.assertEqual(before,json.loads(json.dumps(a.to_data())));self.assertEqual(before,json.loads(json.dumps(b.to_data())))
    if learning=='off':self.assertEqual(y['expectations'],b.expectations)
    else:self.assertNotEqual(y['expectations'],b.expectations)
 def test_shared_result_not_partner_specific_and_preupdate_gradient(self):
  a=self.model(NativeS());source=a.index[pair_id(I,I)]
  a.embedding=[[1000. if i==source and j==0 else 0. for j in range(25)] for i in range(len(a.ids))]
  a.mode_logits=[[-1000.] for _ in a.term_ids];a.expectations=[[0.]*24 for _ in a.term_ids]
  q1=a.index[pair_id(I,I)];q2=a.index[pair_id(('abs',I),K)]
  self.assertEqual(a.plan['result'][q1],a.plan['result'][q2])
  r=evaluate(a,[(0,1)],seed=2,learning='empirical',round_limit=1,trace=True,return_weights=True)
  self.assertEqual(r['tested'],1);self.assertEqual(r['pooled_arrivals'],1);c=a.plan['result'][source];observation=bytes.fromhex(r['trace'][0]['observation'])
  from static_agent_training.experimental.agent_z import bits
  self.assertEqual(r['expectations'][c],[.05*(v-.5) for v in bits(observation,24)])
  for i,row in enumerate(r['expectations']):
   if i!=c:self.assertEqual(row,[0.]*24)
 def test_failed_reductions_emit_nothing(self):
  omega=('abs',('app',('var',0),('var',0)))
  for pair,budget,max_nodes,status in [((omega,omega),3,256,'BUDGET'),((I,K),0,256,'BUDGET'),((I,K),8,2,'SIZE'),((K,I),8,256,'UNMAPPED')]:
   m=AgentS({pair_id(*pair):pair},[[0.]*9],[[0.]*8]*len({term_id(t) for t in pair}),[[0.]*9]*len({term_id(t) for t in pair}),[[0.]]*len({term_id(t) for t in pair}),width=8,balanced_input=False,regions=1,reduction_budget=budget,max_nodes=max_nodes)
   a=evaluate(m,[(0,1)],seed=5,trace=True)
   self.assertEqual(a['actions'],0);self.assertEqual(a['tested'],0);self.assertEqual(a['trace'][0]['status'],status);self.assertIsNone(a['trace'][0]['signal'])
   ref=AgentS.from_data(m.to_data(),kernels=NativeS());self.assertEqual(a,evaluate(ref,[(0,1)],seed=5,trace=True))
 def test_explicit_action_mode_and_action_only_no_learning(self):
  m=self.model();m.mode_logits=[[1000.] for _ in m.term_ids]
  r=evaluate(m,[(0,20)],seed=3,learning='empirical',trace=True,return_weights=True)
  self.assertGreater(r['actions'],0);self.assertEqual(r['tested'],0);self.assertEqual(r['expectations'],m.expectations)
  for e in r['trace']:
   if e['status']=='NORMAL':self.assertEqual(e['mode'],'action');self.assertIsNone(e['observation'])
 def test_empirical_input_and_output_learning_preserves_inherited_motor_and_structure(self):
  m=self.model();before=json.loads(json.dumps(m.to_data()));opts=dict(seed=11,trace=True,return_weights=True)
  a=evaluate(m,[(-20,20),(20,-20),(0,3)]*10,learning='off',**opts);b=evaluate(m,[(-20,20),(20,-20),(0,3)]*10,learning='empirical',**opts)
  self.assertEqual(a['embedding'],m.embedding);self.assertNotEqual(b['embedding'],m.embedding)
  self.assertNotEqual(a['expectations'],b['expectations']);self.assertGreater(b['input_corrections'],0)
  self.assertEqual(before,json.loads(json.dumps(m.to_data())))
 def test_input_only_learning_freezes_output_embeddings(self):
  model=self.model();before=model.to_data();r=evaluate(model,[(0,-3),(10,-10),(0,5)]*12,seed=11,learning='input',return_weights=True)
  self.assertGreater(r['input_corrections'],0);self.assertNotEqual(r['embedding'],before['embedding']);self.assertEqual(r['expectations'],before['expectations']);self.assertEqual(model.to_data(),before)
 def test_evidence_rule_credits_only_supported_predictions(self):
  import math
  pairs={pair_id(*p):p for p in [(I,I),(I,K)]};terms={term_id(t):t for pair in pairs.values() for t in pair};z=math.log(.99/.01)
  def model(good):
   rows=[[(-z if j<7 else z)*(1 if good else -1) for j in range(8)] for _ in terms]
   return AgentS(pairs,[[0.]*9 for _ in pairs],rows,[[0.]*9 for _ in terms],[[-1000.] for _ in terms],terms=terms,width=8,balanced_input=False,regions=1)
  good=model(True);r=evaluate(good,[(0,1)],seed=4,learning='input-evidence',round_limit=1,trace=True,return_weights=True);selected=good.index[r['trace'][0]['pair']];advantage=math.log(2)+math.log(.99)
  for q,row in enumerate(r['embedding']):
   delta=.05*advantage*((1 if q==selected else 0)-.5);self.assertAlmostEqual(row[0],delta);self.assertAlmostEqual(row[-1],delta)
  self.assertEqual(r['expectations'],good.expectations)
  bad=model(False);r=evaluate(bad,[(0,1)]*20,seed=4,learning='input-evidence',return_weights=True)
  self.assertEqual(r['embedding'],bad.embedding);self.assertEqual(r['expectations'],bad.expectations);self.assertEqual(r['input_corrections'],0)
 def test_evidence_rule_recomputes_current_origin_distribution(self):
  import math
  pairs={pair_id(*p):p for p in [(I,I),(I,K)]};terms={term_id(t):t for pair in pairs.values() for t in pair};z=math.log(.99/.01)
  model=AgentS(pairs,[[0.]*9 for _ in pairs],[[(-z if j<7 else z) for j in range(8)] for _ in terms],[[0.]*9 for _ in terms],[[-1000.] for _ in terms],terms=terms,width=8,balanced_input=False,regions=1)
  for seed in range(20):
   r=evaluate(model,[(0,1)],seed=seed,learning='input-evidence',round_limit=2,trace=True,return_weights=True)
   if r['trace'][0]['pair']==pair_id(I,I):break
  self.assertEqual(len(r['trace']),2);a=math.log(2)+math.log(.99);first=.05*a*.5;p_current=1/(1+math.exp(-4*first));expected=first+.05*a*(1-p_current);q=model.index[pair_id(I,I)]
  self.assertAlmostEqual(r['embedding'][q][0],expected);self.assertNotAlmostEqual(expected,first*2)
 def test_actual_activation_empirical_input_gradient(self):
  import math
  from static_agent_training.experimental.agent_z import bits
  pairs={pair_id(*p):p for p in [(I,I),(I,K)]};terms={term_id(t):t for p in pairs.values() for t in p}
  for regions in [1,2]:
   m=AgentS(pairs,[[0.]*9 for _ in pairs],[[0.]*8 for _ in terms],[[0.]*9 for _ in terms],[[-1000.] for _ in terms],terms=terms,width=8,balanced_input=False,regions=regions)
   for seed in range(20):
    result=evaluate(m,[(0,1)],seed=seed,learning='empirical',round_limit=1,trace=True,return_weights=True)
    if regions==1 or result['pooled_arrivals']==1:break
   self.assertEqual(len(result['trace']),1);selected=m.index[result['trace'][0]['pair']]
   self.assertEqual(result['input_corrections'],regions)
   for q,row in enumerate(result['embedding']):
    delta=-.05*math.log(2)*((1 if q==selected else 0)-.5)
    self.assertAlmostEqual(row[0],regions*delta)
    # Only the originating region containing the observed low bit has this feature.
    self.assertAlmostEqual(row[-1],delta)
    self.assertEqual(row[1:-1],[0.]*7)
   c=m.output_index[result['trace'][0]['result']]
   observed=bits(bytes.fromhex(result['trace'][0]['observation']),8)
   self.assertEqual(result['expectations'][c],[.05*(v-.5) for v in observed])
 def test_junction_pool_conserves_budget_and_extends_execution(self):
  # I I reduces in one step and returns to the same ordered pair.
  for regions,expected in [(1,1),(2,2),(4,4)]:
   data=dict(pairs={pair_id(I,I):(I,I)},embedding=[[0.]*9],expectations=[[0.]*8],action_logits=[[0.]*9],mode_logits=[[1000.]],width=8,balanced_input=False,regions=regions,reduction_budget=1)
   reference=AgentS(**data,kernels=NativeS());native=AgentS(**data,kernels=NativeS())
   a=evaluate(reference,[(0,20)],seed=7,round_limit=8,trace=True)
   self.assertEqual(a,evaluate(native,[(0,20)],seed=7,round_limit=8,trace=True))
   self.assertEqual(a['actions'],expected);self.assertEqual(a['logical_beta_steps'],expected)
   self.assertEqual(a['pooled_arrivals'],regions-1)
   self.assertEqual([r['budget_before'] for r in a['trace']],list(range(regions,-1,-1)))
   self.assertTrue(all(r['budget_after']==r['budget_before']-r['beta_steps'] for r in a['trace']))
 def test_pool_unlocks_reduction_not_affordable_individually(self):
  b=('abs',('app',I,('var',0)));pair=(b,I);terms={term_id(t):t for t in pair}
  for kernels in [NativeS()]:
   def make(regions):return AgentS({pair_id(*pair):pair},[[0.]*9],[[0.]*8]*len(terms),[[0.]*9]*len(terms),[[1000.]]*len(terms),terms=terms,width=8,balanced_input=False,regions=regions,reduction_budget=1,kernels=kernels)
   a=evaluate(make(1),[(0,20)],round_limit=1,trace=True);b=evaluate(make(2),[(0,20)],round_limit=1,trace=True)
   self.assertEqual(a['trace'][0]['status'],'BUDGET');self.assertEqual(a['actions'],0)
   self.assertEqual(b['trace'][0]['status'],'NORMAL');self.assertEqual(b['actions'],1);self.assertEqual(b['trace'][0]['beta_steps'],2)
 def test_independent_paths_pool_after_arriving_at_same_successor_pair(self):
  from static_agent_training.experimental.agent_z import bits
  b=('abs',I);pairs={pair_id(*p):p for p in [(b,K),(b,I),(I,b)]};terms={term_id(t):t for p in pairs.values() for t in p}
  ref=AgentS(pairs,[[0.]*25 for _ in pairs],[[0.]*24 for _ in terms],[[0.]*9 for _ in terms],[[1000.] for _ in terms],terms=terms,reduction_budget=4,kernels=NativeS())
  observed=bits(ref.world().reset((0,20)),24)
  ref.embedding=[[-1000.]+[0.]*24 for _ in ref.ids]
  for region,pair in enumerate([(b,K),(b,I)]):
   q=ref.index[pair_id(*pair)];ref.embedding[q]=[0.]*25
   feature=next(j for j,v in enumerate(observed) if v and j%2==region);ref.embedding[q][feature+1]=1000.
  opts=dict(seed=19,round_limit=2,trace=True)
  a=evaluate(ref,[(0,20)],**opts);native=AgentS.from_data(ref.to_data(),kernels=NativeS())
  self.assertEqual(a,evaluate(native,[(0,20)],**opts))
  self.assertEqual([x['pooled_chains'] for x in a['trace']],[1,1,2])
  self.assertEqual(a['trace'][-1]['pair'],pair_id(I,b));self.assertEqual(a['trace'][-1]['budget_before'],6)
 def test_shared_output_is_not_a_pair_junction(self):
  a=self.model(NativeS());q1=a.index[pair_id(I,I)];q2=a.index[pair_id(('abs',I),K)]
  a.mode_logits=[[-1000.] for _ in a.term_ids];a.expectations=[[0.]*24 for _ in a.term_ids]
  # Distinct pairs select the same result term; both must emit and learn.
  from static_agent_training.experimental.agent_z import bits
  observed=bits(a.world().reset((0,1)),24);a.embedding=[[-1000.]+[0.]*24 for _ in a.ids]
  for region,q in enumerate([q1,q2]):
   a.embedding[q]=[0.]*25
   feature=next(j for j,v in enumerate(observed) if v and j%2==region);a.embedding[q][feature+1]=1000.
  r=evaluate(a,[(0,1)],round_limit=1,learning='empirical',trace=True,return_weights=True)
  self.assertEqual(r['pooled_arrivals'],0);self.assertEqual(r['tested'],2)
  self.assertEqual(r['trace'][0]['result'],r['trace'][1]['result'])
  from static_agent_training.experimental.agent_z import bits
  target=bits(bytes.fromhex(r['trace'][0]['observation']),24);c=a.plan['result'][q1]
  self.assertEqual(r['expectations'][c],[.1*(v-.5) for v in target])
 def test_schema_and_validation(self):
  m=self.model();data=json.loads(json.dumps(m.to_data()));self.assertEqual(data,json.loads(json.dumps(AgentS.from_data(data).to_data())))
  self.assertNotIn('successors',data);self.assertNotIn('continuation',data)
  with self.assertRaises(ValueError):AgentS.from_data(dict(data,continuation=[]))
  with self.assertRaises(ValueError):evaluate(m,[(0,1)],learning='both')
  with self.assertRaises(ValueError):evaluate(m,[(0,21)])
if __name__=='__main__':unittest.main()
