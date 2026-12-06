import unittest,math
from tests.test_agent_s_plus import AgentSPlusTests
from static_agent_training.experimental.agent_s_plus_recent_cover import discount,learn_batch
class RecentCoverTests(unittest.TestCase):
 def test_discount_only_evidence(self):
  m=AgentSPlusTests().model();m.evidence[0][0]=8;m.evidence_count=100;before=m.to_data();n=discount(m,100,100)
  self.assertEqual(n.evidence[0][0],4);self.assertEqual(n.evidence_count,50)
  for k in before:
   if k not in ('evidence','evidence_count'):self.assertEqual(n.to_data()[k],before[k])
  self.assertEqual(m.to_data(),before)
 def test_native_learn_keeps_structure_and_source(self):
  m=AgentSPlusTests().model();before=m.to_data();n,row=learn_batch(m,[(0,-3)]*10,seed=7)
  self.assertEqual(m.to_data(),before);self.assertEqual(n.base.to_data(),m.base.to_data());self.assertGreater(row['tested'],0)
 def test_invalid_half_life(self):
  for h in [0,-1,float('nan'),float('inf')]:
   with self.assertRaises(ValueError):discount(AgentSPlusTests().model(),100,h)

class EpisodeTimingTests(unittest.TestCase):
 def test_episode_api_matches_explicit_steps(self):
  from static_agent_training.experimental.agent_s_plus_recent_cover import learn_episodes
  m=AgentSPlusTests().model();tasks=[(0,-3),(3,-1)];seeds=[71,72]
  a,rows=learn_episodes(m,tasks,episode_seeds=seeds,half_life=100)
  b=m
  for t,s in zip(tasks,seeds):b,_=learn_batch(b,[t],seed=s,half_life=100)
  self.assertEqual(a.to_data(),b.to_data());self.assertGreater(sum(r['cover_updates'] for r in rows),len(tasks))
