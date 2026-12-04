import unittest,random,json
from .neural_graph import *
from research.coherence_controls.graphs import lambda_graph
from static_agent_training.experimental.agent_z import Structure
from static_agent_training.experimental.agent_z_plus import AgentZPlus
from static_agent_training.experimental.agent_z_kernels import PythonKernels
from static_agent_training.experimental.agent_z_experiment import evaluate

class NeuralControlTests(unittest.TestCase):
 def source(self,kernels):
  g=lambda_graph('oracle-control-proof');structure=Structure(g['lambda_pairs'],g['lambda_successors']);n=len(structure.pairs);rng=random.Random(53)
  rows=lambda w:[[rng.gauss(0,.5) for _ in range(w)] for _ in range(n)]
  return AgentZPlus(structure,rows(25),rows(24),action_logits=rows(9),mode_logits=rows(1),balanced_input=True,kernels=kernels)
 def canonical(self,result,model):
  out=dict(result)
  for round in out.get('trace',[]):
   for event in round:
    event['chain']['pair']=model.index[event['chain']['pair']]
    if event['successor'] is not None:event['successor']=model.index[event['successor']]
  return out
 def test_matrix_round_trip_and_invalid_branching(self):
  source=self.source(PythonKernels());control=compile_control(source)
  g=IndexedGraph.from_matrix(control.structure.matrix());self.assertEqual(g.targets,control.structure.targets)
  with self.assertRaises(ValueError):IndexedGraph.from_matrix([[1,0],[1,0]])
 def test_python_and_full_native_lifetimes_all_learning_modes(self):
  tasks=[(-20,20),(20,-20),(0,3),(4,-7),(-5,-4),(3,0)]
  for kernels in [PythonKernels(),NativeKernels()]:
   source=self.source(kernels);before=source.to_data();control=compile_control(source)
   for policy in ['batch','vote']:
    for mode in ['off','empirical','structural','both']:
     a=evaluate(source,tasks,seed=132,learning=mode,trace=True,return_weights=True,action_policy=policy)
     b=evaluate(control,tasks,seed=132,learning=mode,trace=True,return_weights=True,action_policy=policy)
     self.assertGreater(a['rounds'],0)
     self.assertTrue(any(a['trace']))
     if mode=='off':
      self.assertEqual(a['embedding'],source.embedding)
      self.assertEqual(a['continuation'],source.continuation)
     if mode=='empirical':
      self.assertEqual(a['embedding'],source.embedding)
      self.assertNotEqual(a['continuation'],source.continuation)
     if mode=='structural':self.assertEqual(a['continuation'],source.continuation)
     if mode=='both':self.assertNotEqual(a['continuation'],source.continuation)
     self.assertEqual(self.canonical(a,source),self.canonical(b,control))
   self.assertEqual(source.to_data(),before)
 def test_empirical_only_preserves_physical_trace(self):
  source=self.source(NativeKernels());tasks=[(-20,20),(20,-20),(0,3),(4,-7),(-5,-4),(3,0)]*4
  results=[]
  for mode in ['off','empirical']:
   r=source.kernels.evaluate(source,tasks,random.Random(132),round_limit=64,empirical_rate=.05 if mode=='empirical' else 0,structural_rate=0,trace=True,return_weights=True,playback=True,metrics=True)
   results.append(r)
  a,b=results
  for key in ['successes','rounds','actions','tested','successful_actions','world_frames','embedding']:self.assertEqual(a[key],b[key])
  self.assertNotEqual(a['continuation'],b['continuation'])
  def physical(r):
   return [[dict(chain=e['chain'],successor=e['successor'],action=e['signal'] if e['observation'] is None else None,observation=e['observation']) for e in row] for row in r['trace']]
  self.assertEqual(physical(a),physical(b))
 def test_serialization_has_no_lambda_terms(self):
  source=self.source(NativeKernels());control=compile_control(source);data=control.to_data()
  self.assertNotIn('pairs',data);self.assertNotIn('successors',data)
  restored=NeuralGraphControl.from_data(json.loads(json.dumps(data)))
  self.assertEqual(restored.to_data(),data)
