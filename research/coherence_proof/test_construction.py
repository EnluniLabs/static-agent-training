import unittest
from .construction_probe import *

class ConstructionTests(unittest.TestCase):
 def test_handler_closed_and_full_normal(self):
  term=db(H)
  self.assertTrue(is_closed(term))
  self.assertEqual(list(redexes(term)),[])
 def test_code_for_divergent_source_is_normal(self):
  delta=L('x',A(V('x'),V('x')));omega=A(delta,delta)
  term=db(code(omega))
  self.assertTrue(is_closed(term))
  self.assertEqual(list(redexes(term)),[])
 def test_compiler_hygiene(self):
  source=L('S',L('K',V('S')))
  pc=code(source)
  self.assertEqual(list(redexes(db(pc))),[])
  actual,_=normal(db(apps(pc,S,K,word([True]),word([False]))))
  self.assertEqual(actual,db(word([True])))
 def test_actual_recurrence_runs_three_programs(self):
  reports=run()
  self.assertEqual(len(reports),30)
  self.assertEqual({r['program'] for r in reports},{'push','toggle_empty_nonempty','binary_increment_recursive'})
 def test_recursive_source_need_not_be_normal(self):
  self.assertTrue(list(redexes(db(inc))))
  self.assertEqual(list(redexes(db(code(inc)))),[])
