import unittest,random,tempfile,json
from pathlib import Path
from unittest.mock import patch
from static_agent_training.experimental.agent_d_control import AnonymousStates,AgentDControl,AgentDControlBridge,next_state,evaluate
from static_agent_training.experimental.agent_d_control_accelerated import NativeDControl
from static_agent_training.experimental.agent_internal_bridge_accelerated import NativeInternalBridge
from static_agent_training.experimental.agent_d_control_experiment import build,run
from static_agent_training.evolution import TrainingConfig
from static_agent_training.experimental.agent_z import Structure
class DControlTests(unittest.TestCase):
 def specialist(self,seed=7,kernels=None,regions=2):
  rng=random.Random(seed);states=AnonymousStates.generate(4,rng);n=len(states.nodes)
  rows=lambda a,b:[[rng.gauss(0,.5) for _ in range(b)] for _ in range(a)]
  return AgentDControl(states,rows(n,25),rows(n,24),rows(n,n+1),action_logits=rows(n,9),mode_logits=rows(n,1),regions=regions,kernels=kernels)
 def bridge(self,kernels=None):
  ps=[self.specialist(3),self.specialist(4)];rng=random.Random(8);states=AnonymousStates.generate(3,rng);n=len(states.nodes);targets=sum(len(p.ids) for p in ps)+n
  rows=lambda a,b:[[rng.gauss(0,.5) for _ in range(b)] for _ in range(a)]
  return AgentDControlBridge(ps,states,rows(n,25),[[r] for r in rows(n,targets)],rows(n,n+1),kernels=kernels)
 def test_anonymous_state_schema_and_stochastic_successors(self):
  m=self.specialist();data=m.to_data();self.assertNotIn('pairs',data);self.assertNotIn('successors',data);self.assertFalse(m.structure.successors)
  m.transitions=[[0.]*(len(m.ids)+1) for _ in m.ids];rng=random.Random(5)
  self.assertEqual(set(next_state(m,m.ids[0],rng) for _ in range(200)),set(m.ids)|{None})
  self.assertEqual(m.to_data(),AgentDControl.from_data(m.to_data()).to_data())
 def test_specialist_python_native_parity_no_callbacks(self):
  m=self.specialist();options=dict(seed=8,trace=True,return_weights=True,round_limit=16);tasks=[(-20,20),(20,-20),(0,1),(0,0)]*3
  original=m.to_data();a=evaluate(m,tasks,**options);m.kernels=NativeDControl()
  with patch.object(AgentDControl,'activate',side_effect=AssertionError('Python callback')):b=evaluate(m,tasks,**options)
  self.assertEqual(a,b);self.assertEqual(original,m.to_data())
 def test_bridge_python_native_and_parent_immutability(self):
  m=self.bridge();opts=dict(seed=12,trace=True,round_limit=24,return_weights=True);tasks=[(-20,20),(20,-20),(0,4)]*3;original=m.to_data();a=evaluate(m,tasks,**opts);m.kernels=NativeInternalBridge()
  with patch.object(AgentDControl,'_sample_signal',side_effect=AssertionError('Python callback')):b=evaluate(m,tasks,**opts)
  self.assertEqual(a,b);self.assertEqual(original,m.to_data());self.assertEqual(m.to_data(),AgentDControlBridge.from_data(m.to_data()).to_data())
  for events in b['trace']:
   for e in events:
    if e['kind']=='internal':self.assertIsNone(e['action'])
 def test_no_lambda_development_and_evolution_resume(self):
  with patch.object(Structure,'develop',side_effect=AssertionError('Lambda development')):
   for role in ['specialist','bridge']:
    with tempfile.TemporaryDirectory() as temp:
     opts=dict(role=role,parents=() if role=='specialist' else self.bridge().parents,regions=2 if role=='specialist' else 1,initial_nodes=3,population=3,episodes=3,round_limit=8,backend='native',speciation=True)
     full=run(generations=2,**opts);run(generations=1,directory=Path(temp),**opts);resumed=run(generations=2,directory=Path(temp),resume=True,**opts)
     self.assertEqual(full['champion'],resumed['champion'])
 def test_frozen_learning_and_invalid_parameters(self):
  with self.assertRaises(ValueError):evaluate(self.specialist(),[(0,1)],seed=1,learning='both')
  m=self.specialist();data=m.to_data();data['transitions']=[[0.]]
  with self.assertRaises(ValueError):AgentDControl.from_data(data)

 def test_destination_identity_inheritance_for_specialists_and_bridges(self):
  for model in [self.specialist(),self.bridge()]:
   rng=random.Random(13);nodes=sorted((*model.ids,'d:ffffffffffffffffffffffffffffffff'))
   child,_=build(getattr(model,'parents',()),nodes,[],rng,TrainingConfig(),parent=model,mutate_weights=False)
   for q in model.ids:
    old=model.transitions[model.index[q]];new=child.transitions[child.index[q]]
    for target in model.ids:self.assertEqual(old[model.index[target]],new[child.index[target]])
    self.assertEqual(old[-1],new[-1])
   mutated,_=build(getattr(model,'parents',()),list(model.ids),[],rng,TrainingConfig(),parent=model,mutate_weights=True)
   self.assertNotEqual(model.transitions,mutated.transitions)
