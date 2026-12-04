import unittest,tempfile
from pathlib import Path
from .qualified_composition import *
from .models import initialize,load

class QualifiedTests(unittest.TestCase):
 def test_gate_and_metric(self):
  scores=[{k:{'success':v} for k,v in dict(left=.8,right=.01,left_long=.5,right_long=.0,mixed=.405).items()},{k:{'success':v} for k,v in dict(left=.01,right=.7,left_long=.0,right_long=.3,mixed=.355).items()}]
  self.assertEqual(qualification(scores),[])
  self.assertAlmostEqual(final_metrics({'mixed':{'success':.6},'left':{'success':.7},'right':{'success':.5},'left_long':{'success':.4},'right_long':{'success':.2}},scores)['gain'],.195)
  scores[0]['left']['success']=.1
  self.assertTrue(qualification(scores))
 def test_smoke_all_arms(self):
  parents=[convert_parent(Path('runs')/r/'snapshots/01000.json.gz') for r in PARENT_RUNS]
  from .models import SPECIALIST
  for p in parents:p.kernels=SPECIALIST
  scores=[evaluate_grid(p,1) for p in parents]
  payloads=[p.to_data() for p in parents]
  with tempfile.TemporaryDirectory() as directory:
   counts=[]
   for arm in ARMS:
    r=job(directory,101,arm,dict(population=4,generations=2,episodes=8,mutation_std=.1),payloads,scores,1)
    counts.append(r['trainable_parameters'])
    self.assertTrue(r['source_specialists_identical'])
    original=load(payloads[0]);self.assertEqual(original.to_data(),parents[0].to_data())
   self.assertEqual(len(set(counts)),1)
