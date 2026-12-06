import json,random,tempfile,unittest
from pathlib import Path
from static_agent_training.initialize import I,K,pair_id,term_id
from static_agent_training.experimental.agent_s import AgentS
from static_agent_training.experimental.agent_j import AgentJ,build,evaluate,coherence
from static_agent_training.experimental.agent_j_bridge import AgentJBridge,evaluate as bridge_evaluate
from static_agent_training.evolution import TrainingConfig

class AgentJTests(unittest.TestCase):
 def model(self,coherent=False):
  pairs={pair_id(I,I):(I,I),pair_id(I,K):(I,K),pair_id(K,I):(K,I)};terms={term_id(I):I,term_id(K):K};rng=random.Random(9)
  s=AgentS(pairs,[[rng.gauss(0,.5) for _ in range(25)] for _ in pairs],[[rng.gauss(0,.5) for _ in range(24)] for _ in terms],[[rng.gauss(0,.5) for _ in range(9)] for _ in terms],[[0.] for _ in terms],terms=terms)
  links={q:s.ids[s.plan['next'][i]] if s.plan['next'][i]>=0 else None for i,q in enumerate(s.ids)} if coherent else {q:s.ids[(i+1)%len(s.ids)] for i,q in enumerate(s.ids)}
  return AgentJ(s,links)
 def bridge(self):
  m=self.model();controller=self.model();n=2*len(m.ids)+len(controller.ids);return AgentJBridge([m,m],controller,[[0.]*n for _ in controller.term_ids])
 def test_schema_links_and_serialization(self):
  m=self.model();self.assertEqual(AgentJ.from_data(json.loads(json.dumps(m.to_data()))).to_data(),m.to_data())
  with self.assertRaises(ValueError):AgentS.from_data(m.to_data())
  with self.assertRaises(ValueError):AgentJ(m.base,{q:'absent' for q in m.ids})
  self.assertLess(coherence(m)['fraction'],1.)
 def test_actual_sampled_execution_uses_evolved_links(self):
  m=self.model();before=m.to_data();r=evaluate(m,[(0,-3),(5,-4)]*4,seed=9,trace=True,learning='local',return_state=True)
  for e in r['trace']:
   if e['status']=='NORMAL':self.assertEqual(e['next_pair'],m.successors[e['pair']])
  self.assertEqual(m.to_data(),before);self.assertEqual(r['state']['successors'],dict(m.successors))
 def test_coherent_links_reproduce_s_plus(self):
  from static_agent_training.experimental.agent_s_plus import AgentSPlus,evaluate as plus_evaluate
  m=self.model(True);tasks=[(0,-3),(4,-8)]*3;a=evaluate(m,tasks,seed=16,trace=True);b=plus_evaluate(AgentSPlus(m.base),tasks,seed=16,trace=True);self.assertEqual(a,b)
 def test_native_and_gpu_trace(self):
  from static_agent_training.experimental.agent_s_frozen_resident import ResidentFrozen
  m=self.model();tasks=[(0,-3),(8,-4),(3,3)];jobs=[(0,t,f'J:{i}') for i,t in enumerate(tasks)];gpu=ResidentFrozen([m]).evaluate(jobs,trace=True)
  for i,(_,t,seed) in enumerate(jobs):
   cpu=evaluate(m,[t],seed=seed,trace=True);self.assertEqual(cpu['trace'],gpu['traces'][i])
   for k,v in gpu['rows'][i].items():self.assertEqual(v,cpu[k])
 def test_mutation_changes_links_and_never_adds_coherent_pairs(self):
  m=self.model();seeds=list(m.pairs.values());a,_=build(seeds,[64]*len(seeds),random.Random(3),TrainingConfig(),parent=m,mutate_weights=False,link_mutation_rate=0);self.assertEqual(dict(a.successors),dict(m.successors));self.assertEqual(set(a.ids),set(m.ids))
  b,_=build(seeds,[64]*len(seeds),random.Random(3),TrainingConfig(),parent=m,mutate_weights=False,link_mutation_rate=1);self.assertNotEqual(dict(b.successors),dict(m.successors))
 def test_native_gpu_bridge_and_frozen_banks(self):
  from static_agent_training.experimental.agent_s_bridge_resident import ResidentBridge
  m=self.bridge();before=m.to_data();self.assertFalse(any(k in before['controller'] for k in ('action_logits','mode_logits','expectations')));tasks=[(0,48),(24,3),(48,0)]*3;gpu=ResidentBridge([m],environment='grid-2d').evaluate_serial_population(tasks,seed=4,trace=True);cpu=bridge_evaluate(m,tasks,seed=4,trace=True,environment='grid-2d');self.assertEqual(cpu['trace'],gpu['traces'][0]);self.assertEqual(m.to_data(),before)
  for k,v in gpu['rows'][0].items():self.assertEqual(cpu[k],v)
  self.assertEqual(AgentJBridge.from_data(json.loads(json.dumps(before))).to_data(),before)
 def test_training_cpu_gpu_resume(self):
  from static_agent_training.experimental.agent_j_experiment import run
  from static_agent_training.experimental.agent_z_experiment import read_z_artifact
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);kw=dict(seed=11,population=4,episodes=8,generations=2,learning='off',direction='left')
   a=run(directory=root/'cpu',backend='cpu-batch',**kw);b=run(directory=root/'gpu',backend='gpu',**kw);self.assertEqual(a['history'],b['history']);self.assertEqual(a['champion'],b['champion'])
   x=read_z_artifact(root/'cpu/checkpoint.json.gz');y=read_z_artifact(root/'gpu/checkpoint.json.gz')
   for k in ['population','rng','niches']:self.assertEqual(x[k],y[k])
   run(directory=root/'gpu',backend='gpu',resume=True,**(kw|dict(generations=3)))

 def test_bridge_evolution_and_workspace(self):
  from static_agent_training.experimental.agent_j_bridge_experiment import run as bridge_run
  from static_agent_training.workspace import Workspace
  from static_agent_training.assessments import run_assessment
  from static_agent_training.experiment import write_json
  from static_agent_training.experimental.agent_z_experiment import read_z_artifact
  parents=[self.model(),self.model()]
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);kw=dict(parents=parents,seed=12,population=3,episodes=5,generations=2,environment='grid-2d',learning='off',backend='gpu')
   result=bridge_run(directory=root/'runs/jbridge',**kw);self.assertEqual(result['status'],'completed')
   frozen=[p.to_data() for p in parents]
   for row in read_z_artifact(root/'runs/jbridge/checkpoint.json.gz')['population']:self.assertEqual(row['individual']['parent_ids'],[__import__('static_agent_training.experimental.agent_s_bridge',fromlist=['identity']).identity(p) for p in parents])
   from static_agent_training.experimental.agent_j_experiment import run
   run(directory=root/'runs/j',seed=11,population=3,generations=1,episodes=5,learning='off',backend='gpu')
   w=Workspace(root);detail=w.detail('j');self.assertEqual(detail['kind'],'agent-j-training');snaps=w.models.snapshots('j','agent-j');self.assertTrue(snaps);snapshot=snaps[0]['id'];self.assertTrue(w.post('/api/brain-scan',dict(snapshot=snapshot,lifetime_id='agent-j-test-lifetime'))['nodes'])
   attempt=w.post('/api/attempt',dict(snapshot=snapshot,start=0,goal=2,seed=5,learning=False));self.assertTrue(attempt['frames'][-1]['done'])
   saved=w.post('/api/save-population',dict(run='j',count=2));pop=root/'runs'/saved['id'];r=run_assessment([pop],root/'runs/assess',episodes=4);self.assertEqual(r['status'],'completed')
   module,args=w.sessions.command('agent-j-training',dict(population=3,generations=1,episodes=4,learning='off'),root/'runs/new');self.assertEqual(module,'static_agent_training.experimental.agent_j_experiment');self.assertIn('gpu',args)
   with self.assertRaises(ValueError):w.sessions.command('agent-q-training',{},root/'runs/retired')
