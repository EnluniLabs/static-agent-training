import unittest,json
from tests.test_agent_s_bridge_resident import BridgeResidentTests
from static_agent_training.experimental.agent_s_bridge_live import LiveBridge
from static_agent_training.experimental.agent_s_bridge import evaluate,retain_lifetime

class LiveBridgeTests(unittest.TestCase):
 def test_exact_step_trace_and_learning_match_native_episode(self):
  for rate,mode in [(0.,'off'),(.05,'input-evidence')]:
   m=BridgeResidentTests().models()[0];before=m.to_data();live=LiveBridge(m,start=3,goal=45,seed=41,rate=rate);events=[]
   for _ in range(64):events+=live.step()
   ref=evaluate(m,[(3,45)],seed=41,learning=mode,environment='grid-2d',trace=True,return_weights=True)
   self.assertEqual(events,ref['trace']);self.assertEqual(live.adapted_model().to_data(),retain_lifetime(m,ref).to_data());self.assertEqual(m.to_data(),before);live.close()
 def test_moving_goal_preserves_learning_round_and_structures(self):
  m=BridgeResidentTests().models()[0];live=LiveBridge(m,seed=12)
  for _ in range(4):live.step()
  old=live.state();weights=live.adapted_model().to_data();live.set_goal(0);new=live.state();self.assertEqual(new['rounds'],old['rounds']);self.assertEqual(new['input_corrections'],old['input_corrections']);self.assertEqual(new['goal_rounds'],0);self.assertEqual(live.adapted_model().to_data(),weights)
  live.step();self.assertGreater(live.state()['rounds'],new['rounds']);a=live.adapted_model()
  for x,y in zip(m.parents,a.parents):self.assertEqual(x.pairs,y.pairs);self.assertEqual(x.action_logits,y.action_logits);self.assertEqual(x.expectations,y.expectations)
  self.assertEqual(m.target_logits,a.target_logits)
  with self.assertRaises(ValueError):live.set_goal(49)
  live.close()

 def test_continuous_without_goal_and_goal_removal(self):
  m=BridgeResidentTests().models()[0];live=LiveBridge(m,goal=None,seed=3,rate=.05,continuous=True)
  for _ in range(200):live.step()
  s=live.state();self.assertEqual(s['rounds'],200);self.assertGreater(s['actions'],12);self.assertFalse(s['done']);self.assertIsNone(s['goal']);self.assertFalse(s['limit_reached'])
  weights=live.adapted_model().to_data();count=s['input_corrections'];goal=0 if s['position']!=0 else 48
  live.set_goal(goal);self.assertEqual(live.state()['rounds'],200);self.assertEqual(live.adapted_model().to_data(),weights);live.step();before=live.state();live.set_goal(None);self.assertEqual(live.state()['rounds'],before['rounds']);self.assertEqual(live.state()['input_corrections'],before['input_corrections'])
  for _ in range(100):live.step()
  self.assertEqual(live.state()['rounds'],301);self.assertGreaterEqual(live.state()['input_corrections'],count);live.close()
