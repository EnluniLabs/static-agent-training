import unittest
from pathlib import Path
from static_agent_training.initialize import I,pair_id,term_id
from static_agent_training.experimental.agent_s import AgentS
from static_agent_training.experimental.agent_s_bridge import AgentSBridge,evaluate
from static_agent_training.experimental.grid_2d_environment import Grid2D,VECTORS,encode

class BridgeGridTests(unittest.TestCase):
 def model(self,slot,expect=False):
  p=AgentS({pair_id(I,I):(I,I)},[[0.]*25],[[0.]*24],[[1000. if i==slot else -1000. for i in range(9)]],[[-1000. if expect else 1000.]],regions=2,width=24,balanced_input=True)
  return AgentSBridge([p,p],{pair_id(I,I):(I,I)},{term_id(I):I},[[0.]*25],[[1000.,-1000.,-1000.]])
 def test_all_motors_include_vertical_actions_and_frozen_state(self):
  world=Grid2D()
  for slot,wire in enumerate(sorted(world.actions)):
   dx,dy=VECTORS[world.actions[wire]];m=self.model(slot);before=m.to_data()
   if (dx,dy)==(0,0):continue
   task=(encode((0,0)),encode((dx,dy)))
   r=evaluate(m,[task],environment='grid-2d',learning='off',trace=True)
   self.assertEqual(r['successes'],1);self.assertEqual(r['actions'],1);self.assertEqual(r['trace'][-1]['position'],task[1]);self.assertEqual(m.to_data(),before)
 def test_actual_grid_feedback_and_validation(self):
  m=self.model(0,True);world=Grid2D();task=(encode((0,-2)),encode((0,3)));obs=world.reset(task).hex()
  r=evaluate(m,[task],environment='grid-2d',learning='input-evidence',round_limit=4,trace=True,return_weights=True)
  seen=[e['observation'] for e in r['trace'] if e['observation'] is not None];self.assertTrue(seen);self.assertEqual(set(seen),{obs});self.assertEqual(r['bank_expectations'],[p.expectations for p in m.parents])
  with self.assertRaises(ValueError):evaluate(m,[(49,0)],environment='grid-2d')

 def test_grid_evolution_resume_preserves_frozen_banks(self):
  import tempfile
  from static_agent_training.experimental.agent_s_bridge_experiment import run
  from static_agent_training.experimental.agent_z_experiment import read_z_artifact
  m=self.model(0);parents=m.parents;before=__import__('json').loads(__import__('json').dumps([p.to_data() for p in parents]))
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);kw=dict(parents=parents,environment='grid-2d',population=3,episodes=6,round_limit=8,seed=11,learning='off',backend='native')
   a=run(directory=root/'full',generations=2,**kw)
   run(directory=root/'resume',generations=1,**kw);b=run(directory=root/'resume',generations=2,resume=True,**kw)
   self.assertEqual(a['history'],b['history']);self.assertEqual(a['champion'],b['champion'])
   self.assertIn('held_out_up',b['history'][-1]);self.assertIn('held_out_down',b['history'][-1])
   cp=read_z_artifact(root/'resume/checkpoint.json.gz')
   for row in cp['population']:self.assertEqual(row['individual']['parents'],before)
