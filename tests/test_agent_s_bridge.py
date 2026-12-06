import json,random,tempfile,unittest
from pathlib import Path
from static_agent_training.initialize import I,K,pair_id,term_id
from static_agent_training.experimental.agent_s import AgentS
from static_agent_training.experimental.agent_s_bridge import AgentSBridge,evaluate,identity
from static_agent_training.experimental.agent_s_bridge_experiment import run,build

class AgentSBridgeTests(unittest.TestCase):
 def specialist(self,move=-1,expect=False):
  # Single coherent identity loop, deliberately shared pair ID across banks.
  from static_agent_training.experimental.agent_z_environment import NumberLine
  alphabet=sorted(NumberLine().actions);slot=next(i for i,a in enumerate(alphabet) if NumberLine().actions[a]==move)
  return AgentS({pair_id(I,I):(I,I)},[[0.]*9],[[0.]*8],[[1000. if i==slot else -1000. for i in range(9)]],[[-1000. if expect else 1000.]],regions=2,width=8,balanced_input=False)
 def model(self,expect=False):
  parents=[self.specialist(-1,expect),self.specialist(1)]
  return AgentSBridge(parents,{pair_id(I,I):(I,I)},{term_id(I):I},[[0.]*9],[[1000.,-1000.,-1000.]])
 def test_native_internal_only_frozen_banks_and_roundtrip(self):
  m=self.model();before=json.loads(json.dumps(m.to_data()));r=evaluate(m,[(0,-3),(0,3)],seed=5,trace=True)
  self.assertEqual(r['successes'],1);self.assertEqual(before,json.loads(json.dumps(m.to_data())))
  self.assertEqual(r,evaluate(AgentSBridge.from_data(before),[(0,-3),(0,3)],seed=5,trace=True))
  self.assertNotIn('action_logits',before['controller']);self.assertNotIn('expectations',before['controller'])
  for e in r['trace']:
   if e['kind']=='internal':self.assertIsNone(e['signal']);self.assertIsNone(e['mode']);self.assertIsNotNone(e['target'])
   else:self.assertEqual(e['bank'],0)
  with self.assertRaises(ValueError):evaluate(m,[(0,-3)],learning='structural')
  before['parents'][0]['mode_logits'][0][0]=0
  with self.assertRaises(ValueError):AgentSBridge.from_data(before)
 def test_separate_bank_mappings_and_local_coactivation_pooling(self):
  m=self.model(expect=True);r=evaluate(m,[(0,-3)],seed=6,round_limit=3,trace=True)
  inherited=[e for e in r['trace'] if e['kind']=='inherited']
  self.assertTrue(inherited);self.assertTrue(all(e['bank']==0 for e in inherited));self.assertEqual(r['actions'],0)
  self.assertGreater(r['pooled_arrivals'],0);self.assertTrue(any(e['pooled_chains']==2 and e['budget_before']==191 for e in inherited))
  self.assertNotEqual(m.parents[0].mode_logits,m.parents[1].mode_logits)
 def test_empirical_origin_credit_and_adapted_state_roundtrip(self):
  from static_agent_training.experimental.agent_s_bridge import retain_lifetime
  base=self.model(expect=True);pairs={pair_id(*p):p for p in [(I,I),(I,K)]};terms={term_id(t):t for p in pairs.values() for t in p}
  routes=[[1000.]+[-1000.]*(sum(len(p.ids) for p in base.parents)+len(pairs)-1) for _ in terms]
  model=AgentSBridge(base.parents,pairs,terms,[[0.]*9 for _ in pairs],routes);before=model.to_data()
  result=evaluate(model,[(1,0)]*12,seed=18,learning='empirical',environment='lights-out-2x2',round_limit=8,return_weights=True,trace=True)
  self.assertGreater(result['input_corrections'],0);self.assertNotEqual(result['embedding'],model.embedding)
  self.assertNotEqual(result['bank_expectations'][0],model.parents[0].expectations)
  adapted=retain_lifetime(model,result);self.assertEqual(model.to_data(),before)
  self.assertEqual(adapted.target_logits,model.target_logits)
  for original,new in zip(model.parents,adapted.parents):
   self.assertEqual(original.mode_logits,new.mode_logits);self.assertEqual(original.action_logits,new.action_logits);self.assertEqual(original.pairs,new.pairs)
  restored=AgentSBridge.from_data(json.loads(json.dumps(adapted.to_data())))
  self.assertEqual(evaluate(adapted,[(0,-3),(0,3)],seed=8,trace=True),evaluate(restored,[(0,-3),(0,3)],seed=8,trace=True))
  frozen=evaluate(model,[(1,0)]*12,seed=18,learning='off',environment='lights-out-2x2',round_limit=8,return_weights=True)
  self.assertEqual(frozen['embedding'],model.embedding);self.assertEqual(frozen['bank_expectations'],[p.expectations for p in model.parents])
 def test_input_only_bridge_learning_freezes_all_bank_outputs(self):
  base=self.model(expect=True);pairs={pair_id(*p):p for p in [(I,I),(I,K)]};terms={term_id(t):t for p in pairs.values() for t in p};routes=[[1000.]+[-1000.]*(sum(len(p.ids) for p in base.parents)+len(pairs)-1) for _ in terms];model=AgentSBridge(base.parents,pairs,terms,[[0.]*9 for _ in pairs],routes);before=model.to_data()
  result=evaluate(model,[(0,-3)]*10,seed=11,learning='input',round_limit=8,return_weights=True)
  self.assertGreater(result['input_corrections'],0);self.assertNotEqual(result['embedding'],model.embedding);self.assertEqual(result['bank_expectations'],[p.expectations for p in model.parents]);self.assertEqual(model.to_data(),before)
 def test_native_puzzle_executes_existing_xor_mapping(self):
  from static_agent_training.experimental.agent_z_environment import LightsOut
  m=self.model();mapping={int.from_bytes(k,'big'):v for k,v in LightsOut(environment='lights-out-2x2').actions.items()}
  r=evaluate(m,[(15,0)],seed=11,environment='lights-out-2x2',trace=True)
  board=15
  for e in r['trace']:
   if e['kind']=='inherited' and e['mode']=='action':
    board^=mapping[int(e['signal'],16)];self.assertEqual(board,e['position'])
  self.assertEqual(r['successes'],int(board==0))
 def test_native_rewired_feedback_and_local_learning(self):
  from static_agent_training.experimental.agent_s_plus_environment import RewiredNumberLine
  parent=AgentS({pair_id(I,I):(I,I)},[[0.]*25],[[0.]*24],[[0.]*9],[[-1000.]])
  model=AgentSBridge([parent,parent],{pair_id(I,I):(I,I)},{term_id(I):I},[[0.]*25],[[1000.,-1000.,-1000.]])
  spec=RewiredNumberLine.create();before=model.to_data();task=(9,-6)
  result=evaluate(model,[task],seed=6,round_limit=1,trace=True,learning='empirical',environment=spec,return_weights=True)
  observed=[e['observation'] for e in result['trace'] if e['observation'] is not None]
  self.assertTrue(observed);self.assertTrue(all(o==spec.world().reset(task).hex() for o in observed))
  self.assertNotEqual(result['bank_expectations'][0],parent.expectations);self.assertEqual(model.to_data(),before)
  identity=evaluate(model,[task],seed=6,round_limit=1,trace=True)
  self.assertNotEqual(observed[0],next(e['observation'] for e in identity['trace'] if e['observation'] is not None))
 def test_native_evolution_resume(self):
  # Standard 24-bit bank interface used by evolutionary sessions.
  parents=[]
  for sign in [-1,1]:
   from static_agent_training.experimental.agent_z_environment import NumberLine
   slot=next(i for i,a in enumerate(sorted(NumberLine().actions)) if NumberLine().actions[a]==sign)
   parents.append(AgentS({pair_id(I,I):(I,I)},[[0.]*25],[[0.]*24],[[1000. if i==slot else -1000. for i in range(9)]],[[1000.]]))
  before=[identity(p) for p in parents]
  with tempfile.TemporaryDirectory() as tmp:
   base=Path(tmp);opts=dict(parents=parents,population=3,generations=2,episodes=4,round_limit=8,seed=55)
   a=run(directory=base/'whole',**opts)
   run(directory=base/'resume',**(opts|dict(generations=1)))
   b=run(directory=base/'resume',resume=True,**opts)
   self.assertEqual(a['champion'],b['champion']);self.assertEqual(a['history'],b['history'])
  self.assertEqual(before,[identity(p) for p in parents])
 def test_workspace_run_graph_assessment_playground(self):
  import time
  from static_agent_training.workspace import Workspace
  from static_agent_training.experiment import write_json
  from static_agent_training.populations import list_populations
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);w=Workspace(root);sources=[]
   model=AgentS({pair_id(I,I):(I,I)},[[0.]*25],[[0.]*24],[[0.]*9],[[0.]])
   for side in ['left','right']:
    source=root/'runs/populations'/f'{side}.json.gz'
    write_json(source,dict(schema_version='crt-agent-s-population-v1',name=side,config=dict(model='agent-s',environment='original'),source_type='generation',members=[dict(individual=model.to_data())]))
    sources.append('populations/'+source.name)
   job=w.post('/api/sessions',dict(kind='agent-s-bridge-training',name='S bridge test',config=dict(population=2,generations=1,episodes=3,parent_a=sources[0],parent_b=sources[1],learning='off',speciation=True)))
   def wait(job):
    deadline=time.monotonic()+30
    while time.monotonic()<deadline:
     status=w.sessions.get(job['id'])
     if status['state'] not in ('running','stopping'):
      self.assertEqual(status['state'],'completed',Path(job['log']).read_text());return
     time.sleep(.05)
    self.fail(Path(job['log']).read_text())
   wait(job);runpath=job['run'];self.assertEqual(w.detail(runpath)['kind'],'agent-s-bridge-training')
   snap=w.models.snapshots(runpath,'agent-s-bridge')[0]['id'];base=dict(snapshot=snap,lifetime_id='agent-s-bridge-workspace-test')
   graph=w.post('/api/brain-scan',base);self.assertTrue(any(n['id'].startswith('bank:0:') for n in graph['nodes']))
   attempt=w.post('/api/attempt',dict(base,start=0,goal=2,seed=5,learning=False));self.assertTrue(attempt['frames'][-1]['done'])
   saved=w.post('/api/save-population',dict(run=runpath,count=2));self.assertTrue(any(p['model']=='agent-s-bridge' for p in list_populations(root)))
   assessment=w.post('/api/sessions',dict(kind='assessment',name='S bridge frozen',config=dict(populations=[saved['id']],episodes=3)));wait(assessment)
   extended=w.post('/api/resume-run',dict(run=runpath,generations=2));wait(extended)
if __name__=='__main__':unittest.main()
