import tempfile,unittest
from pathlib import Path
from static_agent_training.initialize import I,pair_id
from static_agent_training.experimental.agent_s import AgentS
from static_agent_training.experimental.agent_s_plus import AgentSPlus,evaluate
from static_agent_training.experimental.agent_z_environment import LightsOut
from static_agent_training.experimental.agent_s_plus_training import run
class PuzzleTests(unittest.TestCase):
 def model(self,slot):
  return AgentSPlus(AgentS({pair_id(I,I):(I,I)},[[0.]*25],[[0.]*24],[[1000. if j==slot else -1000. for j in range(9)]],[[1000.]],regions=2,width=24,balanced_input=True))
 def test_all_nine_buttons_native(self):
  world=LightsOut(environment='lights-out')
  for slot,wire in enumerate(sorted(world.actions)):
   mask=world.actions[wire];m=self.model(slot);before=m.to_data();r=evaluate(m,[(mask,0)],environment='lights-out',learning='off',trace=True)
   self.assertEqual(r['successes'],1);self.assertEqual(r['actions'],1);self.assertEqual(m.to_data(),before);self.assertEqual(r['trace'][-1]['position'],0)
 def test_invalid_board_and_alias(self):
  m=self.model(0)
  for tasks in [[(0,0)],[(512,0)],[(1,1)]]:
   with self.assertRaises(ValueError):evaluate(m,tasks,environment='lights-out')
  self.assertEqual(evaluate(m,[(1,0)],environment='lights-out'),evaluate(m,[(1,0)],environment='lights-out-3x3'))
 def test_fresh_puzzle_training_resume(self):
  import json
  with tempfile.TemporaryDirectory() as d:
   kw=dict(directory=Path(d),population=4,episodes=8,learning='off',environment='lights-out',speciation=True)
   a=run(generations=1,**kw);self.assertEqual(len(a['history']),1)
   split=json.loads((Path(d)/'task-split.json').read_text());self.assertFalse(set(split['training'])&set(split['assessment']))
   b=run(generations=2,resume=True,**kw);self.assertEqual(len(b['history']),2)
