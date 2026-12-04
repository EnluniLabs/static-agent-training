import unittest,random
from tests.test_agent_internal_bridge import InternalBridgeTests
from static_agent_training.experimental.agent_internal_bridge import AgentInternalBridge,evaluate
from static_agent_training.experimental.agent_internal_bridge_accelerated import NativeInternalBridge
from static_agent_training.workspace_agent_bridge import build,graph,evaluate_frozen

class MultiBridgeTests(unittest.TestCase):
 def model(self,count=4):
  old=InternalBridgeTests().model(24,True);parents=list(old.parents)
  if count>2:parents.extend(old.parents[:count-2])
  rng=random.Random(53);n=len(old.ids);targets=sum(len(p.ids) for p in parents)+n
  return AgentInternalBridge(parents,old.structure,old.embedding,[[[rng.gauss(0,.5) for _ in range(targets)]] for _ in range(n)])
 def test_native_reference_all_parent_counts_roundtrip_immutable(self):
  for count in [2,3,4]:
   m=self.model(count);before=m.to_data();tasks=[(-20,20),(20,-20),(0,0),(1,-3)]*3
   a=evaluate(m,tasks,seed=21,trace=True,round_limit=16)
   m.kernels=NativeInternalBridge();b=evaluate(m,tasks,seed=21,trace=True,round_limit=16)
   self.assertEqual(a,b);self.assertEqual(before,m.to_data());self.assertEqual(AgentInternalBridge.from_data(before).to_data(),before)
 def test_each_specialist_and_self_address_are_distinct(self):
  for target_parent in range(5):
   m=self.model();q=m.parents[target_parent].ids[0] if target_parent<4 else m.ids[0]
   index=m.targets.index((target_parent,q))
   for row in m.predictions:row[0][:]=[-1000.]*len(m.targets);row[0][index]=1000.
   a=evaluate(m,[(0,20)],seed=7,trace=True,round_limit=3);m.kernels=NativeInternalBridge()
   self.assertEqual(a,evaluate(m,[(0,20)],seed=7,trace=True,round_limit=3))
   if target_parent<4:
    self.assertEqual({e['parent'] for e in a['trace'][0] if e['kind']=='inherited'},{target_parent})
   else:self.assertFalse(any(e['kind']=='inherited' for row in a['trace'] for e in row))
 def test_workspace_load_graph_and_frozen_replay(self):
  m=self.model();loaded=build(m.to_data());g=graph(loaded)
  self.assertEqual(len({n['id'] for n in g['nodes']}),sum(len(p.ids) for p in m.parents)+len(m.ids))
  self.assertTrue(any(n['label'].startswith('Frozen D') for n in g['nodes']))
  self.assertEqual(evaluate_frozen(loaded,[(0,2)],seed=1),evaluate(m,[(0,2)],seed=1))
if __name__=='__main__':unittest.main()
