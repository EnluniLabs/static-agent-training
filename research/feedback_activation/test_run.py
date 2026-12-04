import tempfile,unittest,json
from pathlib import Path
from unittest.mock import patch
from .run import cell,initialize,ARMS
from research.architecture_comparison.run_comparison import identity,data
from .runtime import evaluate
import random

class RunnerTests(unittest.TestCase):
 def test_native_small_cells_resume_and_capacity(self):
  settings=dict(population=4,generations=2,episodes=8,cap=32,neural_budgets={'101':944})
  def assess(record,variant):
   if record['kind']=='z':r=evaluate(record['model'],[(0,1),(1,0)],7,'off',variant)
   else:r=record['model'].evaluate([(0,1),(1,0)],7,'off')
   return {s:dict(success=r['successes']/2,replicates=[]) for s in ['mixed','left','right','long']}
  with tempfile.TemporaryDirectory() as tmp,patch('research.feedback_activation.run.assess',side_effect=assess):
   for arm in ARMS:
    result=cell(tmp,101,arm,settings)
    self.assertEqual(len(result['history']),2)
    self.assertEqual(result['training_costs']['actions'],sum(r['costs']['actions'] for r in result['history']))
    self.assertEqual(result,cell(tmp,101,arm,settings))
    path=Path(tmp)/'seed-101'/arm/'FINAL.json';saved=json.loads(path.read_text());path.unlink()
    resumed=cell(tmp,101,arm,settings)
    for k in ['before','after','inherited_id','history','training_costs']:self.assertEqual(saved[k],resumed[k])
    self.assertLessEqual(result['parameters'],944 if arm.endswith('actual') else 1888)
 def test_variant_initialization_is_identical(self):
  settings=dict(cap=32,neural_budgets={'101':944})
  ids=[identity(data(initialize(arm,random.Random('same'),settings,101))) for arm in ARMS[:6]]
  self.assertEqual(len(set(ids)),1)
if __name__=='__main__':unittest.main()
