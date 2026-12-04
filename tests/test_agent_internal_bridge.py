import unittest,random,tempfile
from pathlib import Path
from unittest.mock import patch
from static_agent_training.experimental.agent_z import Structure
from static_agent_training.experimental.agent_z_plus import AgentZPlus
from static_agent_training.experimental.agent_internal_bridge import AgentInternalBridge,evaluate
from static_agent_training.experimental.agent_internal_bridge_accelerated import NativeInternalBridge
from static_agent_training.initialize import I,K
from static_agent_training.experimental.agent_bridge_experiment import run
class InternalBridgeTests(unittest.TestCase):
 def model(self,width=8,balanced=False):
  structure,_=Structure.develop([(I,K)],max_transitions=3)
  rng=random.Random(4);n=len(structure.pairs)
  parents=[AgentZPlus(structure,[[rng.gauss(0,.5) for _ in range(width+1)] for _ in range(n)],[[rng.gauss(0,.5) for _ in range(width)] for _ in range(n)],regions=2,action_logits=[[rng.gauss(0,.5) for _ in range(9)] for _ in range(n)],mode_logits=[[0.] for _ in range(n)],balanced_input=balanced) for _ in range(2)]
  return AgentInternalBridge(parents,structure,[[rng.gauss(0,.5) for _ in range(width+1)] for _ in range(n)],[[[rng.gauss(0,.5) for _ in range(3*n)]] for _ in range(n)])
 def test_full_native_parity_and_frozen_weights(self):
  for width,balanced in [(8,False),(24,False),(24,True)]:
   model=self.model(width,balanced);before=model.to_data();opts=dict(seed=3,trace=True,return_weights=True,round_limit=16)
   ref=evaluate(model,[(-20,20),(20,-20),(0,0)]*3,**opts)
   model.kernels=NativeInternalBridge()
   with patch('static_agent_training.experimental.agent_internal_bridge.PythonKernels.embedding',side_effect=AssertionError('Python callback')):native=evaluate(model,[(-20,20),(20,-20),(0,0)]*3,**opts)
   self.assertEqual(ref,native);self.assertEqual(before,model.to_data())
   for events in native['trace']:
    for event in events:
     if event['kind']=='internal':self.assertIsNone(event['action']);self.assertIn(tuple(event['target']),model.targets)
 def test_evolution_resume_and_lifetime_rejection(self):
  parents=self.model().parents
  with tempfile.TemporaryDirectory() as d:
   options=dict(parents=parents,population=2,episodes=3,round_limit=8,learning='off',backend='native',speciation=True)
   full=run(generations=2,**options);run(generations=1,directory=Path(d),**options);resumed=run(generations=2,directory=Path(d),resume=True,**options)
   self.assertEqual(full['champion'],resumed['champion'])
  with self.assertRaises(ValueError):evaluate(self.model(),[(0,1)],seed=1,learning='both')
 def test_bridge_has_no_motor_head_and_only_addresses(self):
  m=self.model();self.assertFalse(hasattr(m,'action_logits'));self.assertFalse(hasattr(m,'mode_logits'))
  self.assertEqual(len(m.predictions[0]),1);self.assertEqual(len(m.predictions[0][0]),len(m.targets))
  self.assertEqual(AgentInternalBridge.from_data(m.to_data()).to_data(),m.to_data())

 def test_action_only_does_not_activate_frozen_embeddings(self):
  model=self.model();n=len(model.parents[0].ids)
  for rows in model.predictions:
   rows[0][:]=[-1000.]*len(model.targets);rows[0][n]=1000.
  for parent in model.parents:
   parent.mode_logits=[[1000.] for _ in parent.ids]
  options=dict(seed=19,trace=True,round_limit=8)
  with patch.object(AgentZPlus,'activate',side_effect=AssertionError('Parent receives input')),patch.object(AgentZPlus,'_embedding',side_effect=AssertionError('Parent embeds feedback')):
   a=evaluate(model,[(0,20)],**options)
  for parent in model.parents:
   for row in parent.embedding:row[:]=[10000.]*len(row)
  b=evaluate(model,[(0,20)],**options)
  self.assertEqual(a,b)
  inherited=[e for events in a['trace'] for e in events if e['kind']=='inherited']
  self.assertTrue(inherited)
  self.assertTrue(all(e['parent']==1 and e['region']==0 for e in inherited))
  model.kernels=NativeInternalBridge()
  self.assertEqual(b,evaluate(model,[(0,20)],**options))

 def test_own_expectation_restores_local_regions_only(self):
  m=self.model();n=len(m.parents[0].ids)
  terminal=next(q for q in m.parents[1].ids if q not in m.parents[1].structure.successors)
  target=m.targets.index((1,terminal))
  for rows in m.predictions:
   rows[0][:]=[-1000.]*len(m.targets);rows[0][target]=1000.
  for parent in m.parents:parent.mode_logits=[[-1000.] for _ in parent.ids]
  r=evaluate(m,[(0,20)],seed=7,trace=True,round_limit=3)
  first=[e for e in r['trace'][0] if e['kind']=='inherited'];second=[e for e in r['trace'][1] if e['kind']=='inherited']
  self.assertEqual([(e['parent'],e['region']) for e in first],[(1,0)])
  self.assertEqual({(e['parent'],e['region']) for e in second},{(1,0),(1,1)})
  m.kernels=NativeInternalBridge();self.assertEqual(r,evaluate(m,[(0,20)],seed=7,trace=True,round_limit=3))

 def test_vacant_only_preserves_surviving_chain_and_native_parity(self):
  m=self.model();source=next(iter(m.parents[0].structure.successors));successor=m.parents[0].structure.successors[source]
  target=m.targets.index((0,source))
  for rows in m.predictions:
   rows[0][:]=[-1000.]*len(m.targets);rows[0][target]=1000.
  for parent in m.parents:parent.mode_logits=[[1000.] for _ in parent.ids]
  opts=dict(seed=17,round_limit=2,trace=True)
  replacing=evaluate(m,[(0,20)],**opts)
  m.vacant_only=True;protected=evaluate(m,[(0,20)],**opts)
  def origin(result,round):return next(e['source'] for e in result['trace'][round] if e['kind']=='inherited')
  self.assertEqual(origin(replacing,1),source);self.assertEqual(origin(protected,1),successor)
  self.assertEqual(origin(protected,0),source)
  from static_agent_training.experimental.agent_bridge import identity
  m.parent_ids=tuple(identity(p.to_data()) for p in m.parents)
  self.assertTrue(AgentInternalBridge.from_data(m.to_data()).vacant_only)
  m.kernels=NativeInternalBridge();self.assertEqual(protected,evaluate(m,[(0,20)],**opts))
