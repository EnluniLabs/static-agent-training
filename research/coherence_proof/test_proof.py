import unittest
from .finite_check import primitive_violations,measurement_violations,composition_violations

class ProofWitnessTests(unittest.TestCase):
 def test_arbitrary_renamed_system_composes(self):
  t={'plus':{i:(i+1)%3 for i in range(3)},'minus':{i:(i-1)%3 for i in range(3)}}
  e={i:'anonymous-'+str(i) for i in range(3)}
  f={a:{e[x]:e[y] for x,y in edges.items()} for a,edges in t.items()}
  self.assertEqual(primitive_violations(t,f,e),[])
  self.assertEqual(composition_violations(t,f,e,8),[])
  self.assertEqual(measurement_violations({i:i for i in e},e,{q:x for x,q in e.items()}),[])
 def test_coherent_identity_loop_not_faithful_to_toggle(self):
  t={'toggle':{0:1,1:0}};f={'toggle':{'identity':'identity'}};e={0:'identity',1:'identity'}
  self.assertEqual(primitive_violations(t,f,e),[])
  self.assertEqual(composition_violations(t,f,e,8),[])
  self.assertEqual(measurement_violations({0:0,1:1},e,{'identity':0}),[1])
 def test_single_successor_cannot_preserve_branch(self):
  t={'left':{0:-1},'right':{0:1}};e={x:x for x in [-1,0,1]}
  for next_state in [-1,0,1]:
   f={a:{0:next_state} for a in t}
   self.assertTrue(primitive_violations(t,f,e))
 def test_training_prefix_does_not_prove_future(self):
  t={'step':{0:1,1:2,2:3,3:3}};f={'step':{0:1,1:2,2:2,3:3}};e={i:i for i in range(4)}
  self.assertTrue(primitive_violations(t,f,e))
  self.assertTrue(composition_violations(t,f,e,3))
 def test_partial_domain_is_reported(self):
  t={'step':{0:1}};f={'step':{}};e={0:0,1:1}
  self.assertTrue(primitive_violations(t,f,e))
  self.assertTrue(composition_violations(t,f,e,1))
 def test_actual_lambda_identity_self_loop(self):
  from static_agent_training.experimental.agent_z import Structure
  from static_agent_training.initialize import pair_id
  identity=('abs',('var',0))
  graph,_=Structure.develop([(identity,identity)],budget=8,seed=0,max_nodes=32,max_transitions=2)
  q=pair_id(identity,identity)
  self.assertEqual(graph.successors[q],q)
