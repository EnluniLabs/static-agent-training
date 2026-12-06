import copy,unittest
from tests.test_agent_s_bridge import AgentSBridgeTests
from static_agent_training.experimental.agent_s_bridge import evaluate as baseline
from static_agent_training.experimental.agent_s_plus_bank_bridge import create,evaluate
class BankClockTests(unittest.TestCase):
 def test_frozen_parity(self):
  m=AgentSBridgeTests().model(expect=True);s=create(m);tasks=[(0,-3)]*5;a=baseline(m,tasks,seed=11);b=evaluate(s,tasks,seed=11)
  self.assertTrue(all(a[k]==b[k] for k in a));self.assertEqual(s,b['state']);self.assertEqual(sum(b['bank_tested']),b['tested'])
 def test_inactive_bank_reserve(self):
  s=create(AgentSBridgeTests().model(expect=True))
  for b in s['covers']:b['evidence']=[[1.]*8 for _ in range(8)];b['evidence_count']=20
  local=evaluate(s,[(0,-3)]*5,seed=11,clock='local');glob=evaluate(s,[(0,-3)]*5,seed=11,clock='global')
  self.assertEqual(local['bank_tested'][1],0);self.assertEqual(local['state']['covers'][1],s['covers'][1]);self.assertLess(glob['state']['covers'][1]['evidence'][0][0],1);self.assertEqual(s['source'],local['state']['source'])
 def test_infinite_local_matches_permanent(self):
  s=create(AgentSBridgeTests().model(expect=True));tasks=[(0,-3)]*5
  a=evaluate(s,tasks,seed=11,clock='permanent');b=evaluate(s,tasks,seed=11,clock='local',local_half_lives=[1e300]*2);self.assertEqual(a['state'],b['state'])
