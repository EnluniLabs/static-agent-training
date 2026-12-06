import unittest,tempfile
from pathlib import Path
from tests.test_agent_s_bridge_resident import BridgeResidentTests
from static_agent_training.experimental.agent_s_bridge_experiment import run
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
class BridgeEvolutionTests(unittest.TestCase):
 def test_evolution_and_resume_cpu_gpu_match(self):
  try:
   import cupy as cp
   cp.cuda.runtime.getDeviceCount()
  except Exception as e:self.skipTest(str(e))
  parents=BridgeResidentTests().models()[0].parents
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);kw=dict(parents=parents,seed=23,population=8,generations=2,episodes=8,learning='off',speciation=True)
   a=run(directory=root/'cpu',backend='cpu-batch',**kw);b=run(directory=root/'gpu',backend='gpu',**kw)
   self.assertEqual(a['history'],b['history']);self.assertEqual(a['champion'],b['champion'])
   x=read_z_artifact(root/'cpu/checkpoint.json.gz');y=read_z_artifact(root/'gpu/checkpoint.json.gz')
   for k in ['population','rng','niches','history']:self.assertEqual(x[k],y[k],k)
   self.assertEqual(y['settings']['evaluation_protocol'],'native-serial-v1')
   self.assertEqual(len(run(directory=root/'gpu',backend='gpu',resume=True,**(kw|dict(generations=3)))['history']),3)

class BridgeMigrationTests(unittest.TestCase):
 def test_migration_preserves_native_next_generation(self):
  parents=BridgeResidentTests().models()[0].parents
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);kw=dict(parents=parents,seed=31,population=4,generations=1,episodes=8,learning='off',speciation=True)
   run(directory=root/'native',backend='native',**kw)
   import shutil
   shutil.copytree(root/'native',root/'migrated')
   a=run(directory=root/'native',backend='native',resume=True,**(kw|dict(generations=2)))
   b=run(directory=root/'migrated',backend='gpu',resume=True,migrate_backend=True,**(kw|dict(generations=2)))
   self.assertEqual(a['history'],b['history']);self.assertEqual(a['champion'],b['champion'])
   x=read_z_artifact(root/'native/checkpoint.json.gz');y=read_z_artifact(root/'migrated/checkpoint.json.gz')
   for k in ['population','rng','niches','history']:self.assertEqual(x[k],y[k])
   self.assertTrue((root/'migrated/backend-migration.json').exists())
