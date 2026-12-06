import unittest
from static_agent_training.experimental.agent_z_environment import BalancedNeighborNumberLine
from static_agent_training.experimental.vertical_line_environment import VerticalLine

class VerticalLineTests(unittest.TestCase):
 def test_all_states_and_motor_transitions_are_rotation_equivalent(self):
  h=BalancedNeighborNumberLine();v=VerticalLine()
  for y in range(-20,21):
   for goal in range(-20,21):
    self.assertEqual(h.reset((y,goal)),v.reset((y,goal)))
    self.assertEqual(v.physical_position,(0,y));self.assertEqual(v.physical_goal,(0,goal))
    if y==goal:continue
    for wire,step in h.actions.items():
     h.reset((y,goal));v.reset((y,goal));a=h.interpret([wire,b'\x00'],action_mask=[True,False]);b=v.interpret([wire,b'\x00'],action_mask=[True,False]);self.assertEqual(a,b);self.assertEqual(v.physical_position,(0,h.position));self.assertEqual(v.action_vectors[wire],(0,step))
