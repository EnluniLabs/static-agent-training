import unittest,tempfile,shutil
from pathlib import Path
from tests.test_agent_s_bridge_resident import BridgeResidentTests
from static_agent_training.experimental.agent_s_bridge import evaluate
from static_agent_training.experimental.agent_s_bridge_resident import ResidentBridge
from static_agent_training.experimental.agent_s_bridge_experiment import run
from static_agent_training.experimental.agent_z_experiment import read_z_artifact

class GridBridgeGPUTests(unittest.TestCase):
 def test_native_trace_and_serial_rng_parity(self):
  models=BridgeResidentTests().models();gpu=ResidentBridge(models,environment='grid-2d');tasks=[(0,48),(48,0),(24,45),(24,3),(24,24),(3,45),(45,3),(0,1),(48,47)]*3
  actual=gpu.evaluate_serial_population(tasks,seed='grid-serial',trace=True)
  for i,m in enumerate(models):
   ref=evaluate(m,tasks,seed='grid-serial',environment='grid-2d',trace=True)
   self.assertEqual(actual['traces'][i],ref['trace'])
   for key,val in actual['rows'][i].items():self.assertEqual(val,ref[key],key)
  jobs=[(i,t,f'grid:{j}') for i in range(2) for j,t in enumerate(tasks[:9])];actual=gpu.evaluate(jobs,trace=True)
  for j,(i,t,seed) in enumerate(jobs):
   ref=evaluate(models[i],[t],seed=seed,environment='grid-2d',trace=True)
   self.assertEqual(actual['traces'][j],ref['trace'])
   for key,val in actual['rows'][j].items():self.assertEqual(val,ref[key])
 def test_evolution_and_checkpoint_migration_exact(self):
  parents=BridgeResidentTests().models()[0].parents
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);kw=dict(parents=parents,seed=11,population=8,episodes=16,learning='off',speciation=True,environment='grid-2d')
   run(directory=root/'cpu',backend='native',generations=1,**kw);shutil.copytree(root/'cpu',root/'gpu')
   a=run(directory=root/'cpu',backend='native',generations=2,resume=True,**kw)
   b=run(directory=root/'gpu',backend='gpu',generations=2,resume=True,migrate_backend=True,**kw)
   self.assertEqual(a['history'],b['history']);self.assertEqual(a['champion'],b['champion'])
   x=read_z_artifact(root/'cpu/checkpoint.json.gz');y=read_z_artifact(root/'gpu/checkpoint.json.gz')
   for key in ['population','rng','niches','history']:self.assertEqual(x[key],y[key],key)
   self.assertEqual(len(run(directory=root/'gpu',backend='gpu',generations=3,resume=True,**kw)['history']),3)
