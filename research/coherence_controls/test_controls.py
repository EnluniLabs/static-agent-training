import unittest,tempfile,random
from pathlib import Path
from collections import Counter
from .graphs import substrate,statistics as graphstats,ARMS
from .models import initialize,mutate,trainable_count,evaluate_frozen
from .run import relabel_check,train_stage,run,task_set
class ControlsTests(unittest.TestCase):
 def setUp(self):self.graph=dict(nodes=5,edges=[1,2,2,0,-1])
 def test_graph_budgets_and_exact_topology(self):
  for seed in range(10):
   degree=substrate(self.graph,'degree_matched',seed);self.assertEqual(Counter(t for t in degree['edges'] if t>=0),Counter(t for t in self.graph['edges'] if t>=0));self.assertEqual([t>=0 for t in degree['edges']],[t>=0 for t in self.graph['edges']])
   self.assertEqual(graphstats(substrate(self.graph,'topology_matched',seed)),graphstats(self.graph))
 def test_identical_initial_weights_capacity_and_fixed_transitions(self):
  models=[initialize(substrate(self.graph,arm,7),44) for arm in ARMS]
  self.assertEqual(len(set(trainable_count(m) for m in models)),1)
  for m in models[1:]:self.assertEqual(m.embedding,models[0].embedding);self.assertEqual(m.continuation,models[0].continuation)
  for m in models:
   child=mutate(m,random.Random(4));self.assertEqual(child.transitions,m.transitions);self.assertNotEqual(child.embedding,m.embedding);relabel_check(m)
 def test_bridge_capacity_and_exact_relabel(self):
  models=[]
  for arm in ARMS:
   g=substrate(self.graph,arm,7);parents=[initialize(g,2),initialize(g,3)];models.append(initialize(g,4,parents))
  self.assertEqual(len(set(trainable_count(m) for m in models)),1)
  for m in models:relabel_check(m)
 def test_checkpoint_resume_and_signature_protection(self):
  with tempfile.TemporaryDirectory() as temp:
   settings=dict(population=4,generations=2,episodes=5,mutation_std=.1);p=Path(temp)
   first,h=train_stage(p,self.graph,7,'left',settings);second,h2=train_stage(p,self.graph,7,'left',settings)
   self.assertEqual([m.to_data() for m in first],[m.to_data() for m in second]);self.assertEqual(h,h2)
   with self.assertRaises(ValueError):train_stage(p,self.graph,8,'left',settings)

 def test_all_specialist_and_bridge_test_goals_are_untrained(self):
  held={3,7,12,17}
  for role in ['left','right','bridge']:
   training=task_set('train',200,role,'training');testing=task_set('test',200,role,'assessment')
   self.assertTrue(all(abs(g) not in held for s,g in training));self.assertTrue(all(abs(g) in held for s,g in testing))
  left=task_set('paired',200,'left');right=task_set('paired',200,'right')
  self.assertEqual(left,[(-s,-g) for s,g in right])

 def test_full_fresh_mapping_pipeline_and_repeat_resume(self):
  import contextlib,io,json
  with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
   p=Path(temp);opts=dict(seeds=[11],population=4,generations=2,episodes=8,calibration_episodes=20,evaluation_episodes=100)
   a=run(p,**opts);b=run(p,**opts)
   self.assertEqual(a,b);self.assertEqual(len(a),4)
   for row in a:self.assertEqual(row['bridge_trainable_parameters'],a[0]['bridge_trainable_parameters']);self.assertEqual(row['specialist_trainable_parameters'],a[0]['specialist_trainable_parameters'])
   self.assertEqual(json.loads((p/'status.json').read_text())['status'],'completed')
