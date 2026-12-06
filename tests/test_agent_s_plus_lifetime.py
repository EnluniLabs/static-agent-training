import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from static_agent_training.initialize import I,pair_id
from static_agent_training.experiment import write_json
from static_agent_training.experimental.agent_s import AgentS
from static_agent_training.experimental.agent_s_plus import AgentSPlus
from static_agent_training.experimental.agent_s_plus_environment import RewiredNumberLine
from static_agent_training.experimental.agent_s_plus_lifetime import run,evaluate

class LifetimeEnvironmentTests(unittest.TestCase):
 def test_original_right_adaptation_reaches_original_native_environment(self):
  model=AgentSPlus(AgentS({pair_id(I,I):(I,I)},[[0.]*25],[[0.]*24],[[0.]*9],[[-1000.]]))
  with tempfile.TemporaryDirectory() as tmp:
   directory=Path(tmp);write_json(directory/'source-population.json.gz',dict(schema_version='crt-agent-s-plus-population-v1',config=dict(model='agent-s-plus'),members=[dict(individual=model.to_data(),generation=1)]));payload=(directory/'source-population.json.gz').read_bytes()
   (directory/'manifest.json').write_text(json.dumps(dict(generations=[1],source_run='test')));(directory/'environment.json').write_text(json.dumps(RewiredNumberLine.create().to_data()))
   with patch('static_agent_training.experimental.agent_s_plus_lifetime.evaluate',wraps=evaluate) as calls:run(directory,episodes=2,chunk=1,assessment_episodes=2)
   adaptations=[c for c in calls.call_args_list if c.kwargs.get('learning')=='global']
   self.assertEqual(len(adaptations),2)
   for call in adaptations:
    self.assertEqual(call.kwargs['environment'],'original');self.assertTrue(all(start<goal for start,goal in call.args[1]))
   self.assertEqual((directory/'source-population.json.gz').read_bytes(),payload)
   config=json.loads((directory/'config.json').read_text());self.assertEqual(config['adaptation_environment'],'original');self.assertFalse(config['evolution'])
if __name__=='__main__':unittest.main()
