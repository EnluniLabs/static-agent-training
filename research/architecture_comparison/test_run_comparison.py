import unittest,tempfile,random,json
from pathlib import Path
from .run_comparison import *

class ComparisonRunnerTests(unittest.TestCase):
 def test_initial_parameter_ceiling_and_immutable_evaluation(self):
  tasks=[(-4,2),(7,-3)]
  for arm in ARMS:
   member=initialize(arm,random.Random(19),16);before=data(member)
   self.assertLessEqual(count_parameters(member),59*16)
   evaluate(member,tasks,12,MODES[arm],return_weights=True)
   self.assertEqual(data(member),before)
   if arm=='anonymous_both':
    self.assertNotIn('pairs',before['model']);self.assertNotIn('successors',before['model'])
 def test_completed_cell_resume_and_empirical_invariance(self):
  settings=dict(population=3,generations=2,episodes=6,cap=16)
  with tempfile.TemporaryDirectory() as temp:
   off=cell(temp,23,'z_off',settings);emp=cell(temp,23,'z_empirical',settings)
   self.assertEqual(off['inherited_id'],emp['inherited_id'])
   self.assertEqual(off['before'],emp['before'])
   self.assertEqual([r['mean'] for r in off['history']],[r['mean'] for r in emp['history']])
   self.assertEqual(off,cell(temp,23,'z_off',settings))
   c=read_z_artifact(Path(temp)/'seed-23/z_off/checkpoint.json.gz');self.assertTrue(c['complete'])
   self.assertEqual(c['generation'],2)
 def test_configuration_mismatch_is_rejected(self):
  with tempfile.TemporaryDirectory() as temp:
   Path(temp,'config.json').write_text('{}')
   with self.assertRaises(ValueError):run(temp,seeds=[23],population=2,generations=1,episodes=4,cap=16)
