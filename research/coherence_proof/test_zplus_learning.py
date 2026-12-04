import unittest,random,math
from static_agent_training.experimental.agent_z import Structure,Chain,bits
from static_agent_training.experimental.agent_z_plus import AgentZPlus
from static_agent_training.experimental.agent_z_environment import BalancedNeighborNumberLine
from static_agent_training.experimental.agent_z_kernels import sigmoid
from static_agent_training.initialize import pair_id

I=('abs',('var',0))
def model(regions=1):
 q=pair_id(I,I)
 return AgentZPlus(Structure({q:(I,I)},{q:q}),[[0.]*25],[[0.]*24],regions=regions,
    action_logits=[[0.]*9],mode_logits=[[-1000.]],balanced_input=True),q

class ZPlusLearningTests(unittest.TestCase):
 def test_actual_empirical_rule_and_bound_with_shared_round_updates(self):
  for regions in [1,2]:
   agent,q=model(regions);world=BalancedNeighborNumberLine();observation=world.reset((0,1))
   target=bits(observation,24);chains=tuple(Chain(r,q) for r in range(regions));rng=random.Random(19)
   expected=[0.]*24
   for t in range(200):
    for j,y in enumerate(target):expected[j]+=.05*regions*(y-sigmoid(expected[j]))
    chains,feedback,emissions=agent.step(chains,world,rng,empirical_rate=.05,structural_rate=.05)
    self.assertEqual(feedback.observation,observation)
    self.assertEqual(len(emissions),regions)
    n=(t+1)*regions
    for j,y in enumerate(target):
     self.assertAlmostEqual(agent.continuation[0][j],expected[j],places=12)
     a=sigmoid((2*y-1)*agent.continuation[0][j])
     self.assertLessEqual(1-a,1/(2+.05*.5*n)+1e-12)
   self.assertEqual(agent.embedding,[[0.]*25])
   self.assertEqual(agent.mode_logits,[[-1000.]])
   self.assertEqual(agent.action_logits,[[0.]*9])
 def test_sharing_vs_untied_context_visits(self):
  # Exact same one-bit update; only the sharing relation differs.
  eta=.05;epsilon=.1;m=5
  def update(z):return z+eta*(1-sigmoid(z))
  z=0.;k=0
  while 1-sigmoid(z)>epsilon:z=update(z);k+=1
  pooled=0.;local=[0.]*m
  for t in range(k):
   pooled=update(pooled)
   i=t%m;local[i]=update(local[i])
  self.assertLessEqual(1-sigmoid(pooled),epsilon)
  self.assertTrue(all(1-sigmoid(v)>epsilon for v in local))
  # Every untied head needs k visits to cross the same threshold.
  counts=[0]*m;local=[0.]*m
  for t in range(m*k):
   i=t%m;local[i]=update(local[i]);counts[i]+=1
  self.assertEqual(counts,[k]*m)
  self.assertTrue(all(1-sigmoid(v)<=epsilon for v in local))
