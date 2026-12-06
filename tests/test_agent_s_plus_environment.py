import json,unittest
from static_agent_training.experimental.agent_s_plus_environment import RewiredNumberLine
from static_agent_training.experimental.agent_z_environment import BalancedNeighborNumberLine
from static_agent_training.experimental.agent_s import AgentS
from static_agent_training.experimental.agent_s_plus import AgentSPlus,evaluate
from static_agent_training.initialize import I,pair_id

class RewiredEnvironmentTests(unittest.TestCase):
 def test_observations_are_bijectively_recoded_not_translated_back(self):
  spec=RewiredNumberLine.create();a=BalancedNeighborNumberLine();b=spec.world();old_to_new={};changed=0
  for start in range(-20,21):
   for goal in range(-20,21):
    old=a.reset((start,goal));new=b.reset((start,goal));self.assertEqual(new,spec.encode(old));old_to_new[old]=new;changed+=old!=new
  self.assertEqual(len(set(old_to_new.values())),len(old_to_new));self.assertGreater(changed,1600)
  self.assertEqual(spec.to_data(),RewiredNumberLine.from_data(json.loads(json.dumps(spec.to_data()))).to_data())
  self.assertEqual(spec,RewiredNumberLine.create());self.assertNotEqual(spec,RewiredNumberLine.create(8))
 def test_exhaustive_single_action_transition_conjugacy(self):
  spec=RewiredNumberLine.create();original=BalancedNeighborNumberLine();rewired=spec.world();self.assertEqual(original.actions,rewired.actions)
  for start in range(-20,21):
   for goal in range(-20,21):
    if start==goal:continue
    for action in original.actions:
     original.reset((start,goal));rewired.reset((start,goal));signals=[b'\x00\x00'+action,b'\x00\x00\x00'];a=original.interpret(signals,action_mask=[True,False]);b=rewired.interpret(signals,action_mask=[True,False])
     self.assertEqual((original.position,original.remaining,a.done,a.success,a.recipients),(rewired.position,rewired.remaining,b.done,b.success,b.recipients));self.assertEqual(b.observation,spec.encode(a.observation))
 def test_native_agent_receives_new_signals_and_cannot_double_decode(self):
  spec=RewiredNumberLine.create();base=AgentS({pair_id(I,I):(I,I)},[[0.]*25],[[0.]*24],[[0.]*9],[[-1000.]])
  model=AgentSPlus(base);before=model.to_data();task=(-9,6);expected=spec.world().reset(task)
  r=evaluate(model,[task],seed=9,round_limit=1,trace=True,environment=spec)
  self.assertEqual(r['trace'][0]['observation'],expected.hex());self.assertNotEqual(expected,base.world().reset(task));self.assertEqual(model.to_data(),before)
  self.assertEqual(r,evaluate(model,[task],seed=9,round_limit=1,trace=True,environment='rewired-number-line'))
  with self.assertRaises(ValueError):evaluate(model,[task],environment=spec,environment_permutation=list(range(24)))
 def test_ready_assessment_is_frozen_and_waits_for_completed_training(self):
  import tempfile
  from pathlib import Path
  from static_agent_training.experimental.agent_s_plus_training import run as train
  from static_agent_training.experimental.agent_s_plus_assess import run as assess
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);training=root/'training';train(directory=training,population=2,generations=1,episodes=3,learning='off',direction='left')
   source=training/'result.json.gz';before=source.read_bytes();cfg=root/'environment.json';cfg.write_text(json.dumps(RewiredNumberLine.create().to_data()))
   r=assess(training,root/'assessment',cfg,replays=1)
   self.assertIn('original_before',r);self.assertIn('rewired_before',r);self.assertEqual(source.read_bytes(),before)
   self.assertTrue((root/'assessment/REPORT.md').exists())
   report=json.loads((training/'report.json').read_text());report['status']='running';(training/'report.json').write_text(json.dumps(report))
   with self.assertRaises(ValueError):assess(training,root/'too-early',cfg,replays=1)
if __name__=='__main__':unittest.main()
