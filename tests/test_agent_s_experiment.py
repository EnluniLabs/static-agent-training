import tempfile,unittest,json,random
from pathlib import Path
from static_agent_training.experimental.agent_s_experiment import run,build
from static_agent_training.experimental.agent_s import AgentS,evaluate
from static_agent_training.experimental.agent_s_kernels import NativeS
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.evolution import TrainingConfig
from static_agent_training.structure_profiles import apply_structure_arguments
from static_agent_training.initialize import I,K,term_id

class AgentSExperimentTests(unittest.TestCase):
 def test_native_evolution_and_resume_export_reuse(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);options=dict(seed=23,population=3,generations=2,episodes=5,speciation=True,round_limit=8)
   b=run(directory=root/'native',backend='native',**options)
   run(directory=root/'resume',backend='native',**(options|dict(generations=1)))
   c=run(directory=root/'resume',backend='native',resume=True,**options)
   self.assertEqual(c['champion'],b['champion']);self.assertEqual(c['history'],b['history'])
   d=run(directory=root/'reuse',backend='native',initial_population=root/'native/best-population.json.gz',**(options|dict(generations=1)))
   self.assertEqual(d['status'],'completed')
   m=AgentS.from_data(read_z_artifact(root/'native/best-population.json.gz')['members'][0]['individual'])
   self.assertEqual(evaluate(m,[(0,1)],seed=5)['episodes'],1)
   with self.assertRaises(ValueError):run(directory=root/'resume',resume=True,**(options|dict(generations=3,episodes=6)))
 def test_term_and_pair_inheritance_by_their_separate_keys(self):
  config=apply_structure_arguments(TrainingConfig(),{'structure_preset':'baseline'})
  a,_=build([(I,I)],[8],random.Random(4),config,kernels=NativeS())
  b,_=build([(I,I),(('abs',I),K)],[8,8],random.Random(7),config,kernels=NativeS(),parent=a,mutate_weights=False)
  c=term_id(I);self.assertEqual(a.expectations[a.output_index[c]],b.expectations[b.output_index[c]])
  self.assertEqual(a.mode_logits[a.output_index[c]],b.mode_logits[b.output_index[c]])
  q=a.ids[0];self.assertEqual(a.embedding[a.index[q]],b.embedding[b.index[q]])
  b.expectations[b.output_index[c]][0]+=1;self.assertNotEqual(a.expectations[a.output_index[c]],b.expectations[b.output_index[c]])
 def test_cooperative_stop_checkpoint(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);(root/'STOP').touch()
   r=run(directory=root,population=2,generations=2,episodes=2)
   self.assertEqual(r['status'],'stopped');self.assertTrue((root/'checkpoint.json.gz').exists())
if __name__=='__main__':unittest.main()
