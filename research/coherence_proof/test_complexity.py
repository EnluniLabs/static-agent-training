import unittest
from static_agent_training.initialize import node_count
from .construction_probe import *

class ComplexityWitnessTests(unittest.TestCase):
 def test_exact_eight_contraction_wrapper(self):
  for program,state in [(push,[]),(push,[True,False]),(flip,[]),(flip,[True]),(inc,binary_bits(7))]:
   pc=code(program)
   value,encoded_cost=normal(db(apps(pc,S,K,word(state))))
   result,coherent_cost=normal(db(A(packet(pc,word(state)),packet(pc,word([])))))
   self.assertEqual(coherent_cost,encoded_cost+8)
   self.assertEqual(result[1][2][1][2],value)
 def test_exact_packet_size(self):
  hsize=node_count(db(H))
  for program in [push,flip,inc]:
   pc=code(program);m=node_count(db(pc))
   for state in [[],[False],[True,False,True]]:
    self.assertEqual(node_count(db(packet(pc,word(state)))),m+hsize+11+8*len(state))
