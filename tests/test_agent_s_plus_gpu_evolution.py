import tempfile,unittest,json
from pathlib import Path
from static_agent_training.experimental.agent_s_plus_training import run
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
class GPUEvolutionTests(unittest.TestCase):
 def test_two_generations_selection_mutation_and_checkpoint_match(self):
  try:
   import cupy as cp
   cp.cuda.runtime.getDeviceCount()
  except Exception as e:self.skipTest(str(e))
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);kw=dict(seed=23,population=8,generations=2,episodes=16,learning='off',speciation=True,direction='left')
   a=run(directory=root/'cpu',backend='cpu-batch',**kw);b=run(directory=root/'gpu',backend='gpu',**kw)
   self.assertEqual(a['history'],b['history']);self.assertEqual(a['champion'],b['champion'])
   x=read_z_artifact(root/'cpu/checkpoint.json.gz');y=read_z_artifact(root/'gpu/checkpoint.json.gz')
   for k in ['population','rng','niches','history']:self.assertEqual(x[k],y[k],k)
   self.assertEqual(y['settings']['evaluation_protocol'],'independent-episodes-v1')
   z=run(directory=root/'gpu',backend='gpu',resume=True,**(kw|dict(generations=3)))
   self.assertEqual(len(z['history']),3)
 def test_unsupported_learning_fails_explicitly(self):
  with tempfile.TemporaryDirectory() as d:
   with self.assertRaises(ValueError):run(directory=Path(d),backend='gpu',learning='global')
