import unittest
from static_agent_training.initialize import I,pair_id,term_id
from static_agent_training.experimental.agent_s_bridge import AgentSBridge
from static_agent_training.experimental.agent_s_plus import AgentSPlus
from static_agent_training.experimental.agent_s_plus_lambda_bridge import AgentSPlusLambdaBridge,materialize
from tests.test_agent_s_bridge import AgentSBridgeTests
class CoverLambdaTests(unittest.TestCase):
 def model(self):
  cover=AgentSPlus(AgentSBridgeTests().specialist());covers=[cover,cover.reset_covering()];parents=[materialize(m) for m in covers]
  core=AgentSBridge(parents,{pair_id(I,I):(I,I)},{term_id(I):I},[[0.]*9],[[1000.,-1000.,-1000.]])
  return AgentSPlusLambdaBridge(covers,core)
 def test_native_lambda_routing_frozen_roundtrip(self):
  m=self.model();before=m.to_data();row=m.evaluate([(0,-3),(0,3)],seed=5,trace=True)
  self.assertEqual(row['successes'],1);self.assertEqual(m.to_data(),before)
  self.assertEqual(row,AgentSPlusLambdaBridge.from_data(before).evaluate([(0,-3),(0,3)],seed=5,trace=True))
  self.assertTrue(any(x['kind']=='internal' for x in row['trace']))
  self.assertNotIn('action_logits',before['bridge']['controller'])
 def test_rejects_wrong_bank_cover(self):
  m=self.model();data=m.to_data();data['bridge']['parents'][0]['embedding'][0][0]+=1
  with self.assertRaises(ValueError):AgentSPlusLambdaBridge.from_data(data)
