import json,tempfile,unittest
from pathlib import Path
from static_agent_training.experimental.agent_s_score_correlation import pearson,ranks,associations
from static_agent_training.experimental.agent_s_plus_training import run
from static_agent_training.experimental.agent_z_experiment import read_z_artifact

class ScoreCorrelationTests(unittest.TestCase):
 def test_known_correlations_and_ties(self):
  self.assertAlmostEqual(pearson([1,2,3],[2,4,6]),1.)
  self.assertAlmostEqual(pearson([1,2,3],[6,4,2]),-1.)
  self.assertEqual(ranks([4,2,2,9]),[2.,.5,.5,3.])
  self.assertIsNone(pearson([1,1],[2,3]))
  self.assertIsNone(pearson([],[]))
 def test_observation_leaves_goal_evolution_unchanged_and_resume(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);kw=dict(seed=11,population=8,generations=2,episodes=12,learning='off',backend='cpu-batch',direction='left',speciation=True)
   run(directory=root/'plain',**kw);run(directory=root/'measured',measure_expectations=True,**kw)
   a=read_z_artifact(root/'plain/checkpoint.json.gz');b=read_z_artifact(root/'measured/checkpoint.json.gz')
   for key in ['population','rng','niches']:self.assertEqual(a[key],b[key],key)
   for x,y in zip(a['history'],b['history']):
    for key,value in x.items():self.assertEqual(value,y[key],key)
   report=read_z_artifact(root/'measured/correlations/00002.json.gz');self.assertEqual(len(report['agents']),8)
   self.assertEqual(report['selection'],'goal-only')
   for r in report['agents']:self.assertEqual(r['selection_fitness'],r['goal_success'])
   run(directory=root/'measured',resume=True,measure_expectations=True,**(kw|dict(generations=3)))
   self.assertTrue((root/'measured/correlations/00003.json.gz').exists())
