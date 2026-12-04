import unittest
from static_agent_training.experimental.agent_z import Structure
from static_agent_training.initialize import pair_id
from static_agent_training.reduction import normalize
I=('abs',('var',0))
K=('abs',('abs',('var',1)))
def app(a,b):return ('app',a,b)
def nf(t):
 r=normalize(t,256,seed=0,max_nodes=4096)
 assert r.status=='NORMAL'
 return r.term

def successor(b,a):return (nf(app(b,a)),b)

class LambdaConstraints(unittest.TestCase):
 def test_two_step_synchronization_in_actual_development(self):
  b,a=I,K;bp,ap=app(I,I),app(I,K)
  graph,_=Structure.develop([(b,a),(bp,ap)],budget=128,seed=7,max_nodes=4096,max_transitions=6)
  q=pair_id(b,a);qp=pair_id(bp,ap)
  self.assertNotEqual(q,qp)
  self.assertNotEqual(graph.successors[q],graph.successors[qp])
  self.assertEqual(graph.successors[graph.successors[q]],graph.successors[graph.successors[qp]])
 def test_identity_discriminates(self):
  self.assertEqual(successor(I,I),(I,I))
  self.assertEqual(successor(I,K),(K,I))
  self.assertNotEqual(successor(I,I),successor(I,K))
 def test_constant_function_merges(self):
  f=app(K,I)
  self.assertEqual(successor(f,I),successor(f,K))
  self.assertEqual(successor(f,I),(I,f))
 def test_wrong_junction_for_different_functions(self):
  self.assertNotEqual(successor(I,I),successor(app(K,I),I))
 def test_arbitrary_fixed_ids_can_violate_equivalent_seed_sync(self):
  # 0 and 1 label the beta-equivalent seeds used above; arbitrary graph
  # successors have no obligation to synchronize their two-step suffixes.
  edges={0:2,1:3,2:2,3:3}
  self.assertNotEqual(edges[edges[0]],edges[edges[1]])
