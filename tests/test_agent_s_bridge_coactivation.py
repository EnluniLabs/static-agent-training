import unittest,json
from tests.test_agent_s_bridge_resident import BridgeResidentTests
from static_agent_training.experimental.agent_s_bridge import AgentSBridge,evaluate
from static_agent_training.experimental.agent_s_bridge_resident import ResidentBridge
from static_agent_training.experimental.agent_s_plus_learning_bridge import create,evaluate as learning_evaluate
from static_agent_training.experimental.agent_s_plus_learning_bridge_gpu import scores

class BridgeCoactivationTests(unittest.TestCase):
 def models(self):
  models=[]
  for m in BridgeResidentTests().models():
   d=m.to_data();d['regions']=2;d['controller']['regions']=2;models.append(AgentSBridge.from_data(d))
  return models
 def test_native_gpu_traces_and_frozen_roundtrip(self):
  models=self.models();tasks=[(0,-3),(0,3),(-20,20),(20,-20),(4,4)]*3
  result=ResidentBridge(models,round_limit=12).evaluate_serial_population(tasks,seed='coactivation',trace=True)
  for i,m in enumerate(models):
   before=m.to_data();cpu=evaluate(m,tasks,seed='coactivation',round_limit=12,trace=True)
   self.assertEqual(cpu['trace'],result['traces'][i]);self.assertEqual(before,m.to_data());self.assertEqual(AgentSBridge.from_data(json.loads(json.dumps(before))).regions,2)
   self.assertTrue(any(e['bank']==-1 and e['region']==1 for e in cpu['trace']))
   for k,v in result['rows'][i].items():self.assertEqual(v,cpu[k],k)
 def test_learning_cpu_gpu_isolation(self):
  import numpy as np
  for m in self.models():
   initial=create(m);tasks=[(8,-7),(-8,7)]*6
   for bridge,banks in [(False,False),(False,True),(True,False),(True,True)]:
    a=learning_evaluate(initial,tasks,seed=11,round_limit=12,bridge_learning=bridge,specialist_learning=banks);b=scores([initial],tasks,seed=11,round_limit=12,bridge_learning=bridge,specialist_learning=banks)[0]
    for k in ['successes','rounds','emitted','actions','pooled_arrivals','logical_beta_steps','bank_cover_updates','cover_updates']:self.assertEqual(a[k],b[k],(bridge,banks,k))
    self.assertEqual(a['state']['permutation'],b['state']['permutation']);np.testing.assert_allclose(a['state']['evidence'],b['state']['evidence'],atol=1e-12,rtol=1e-12)
    for x,y in zip(a['state']['bank_covers'],b['state']['bank_covers']):self.assertEqual(x['permutation'],y['permutation']);np.testing.assert_allclose(x['evidence'],y['evidence'],atol=1e-12,rtol=1e-12)

 def test_feedback_refills_vacant_bridge_region_and_junction_pools(self):
  from tests.test_agent_s_bridge import AgentSBridgeTests
  base=AgentSBridgeTests().model(expect=True);d=base.to_data();d['regions']=2;d['controller']['regions']=2;m=AgentSBridge.from_data(d)
  cpu=evaluate(m,[(0,-3)],seed=6,round_limit=3,trace=True)
  events=[e for e in cpu['trace'] if e['bank']==-1]
  self.assertEqual(len(events),3)
  self.assertEqual(events[0]['pooled_chains'],2);self.assertEqual(events[0]['budget_before'],128)
  # Region 0 still runs its loop; specialist feedback refills region 1, which pools next round.
  self.assertEqual(events[1]['pooled_chains'],2);self.assertEqual(events[1]['budget_before'],191)
  self.assertEqual(events[2]['pooled_chains'],2);self.assertEqual(events[2]['budget_before'],254)

 def test_input_only_multiregion_native_gpu_parity(self):
  from static_agent_training.experimental.agent_s_plus_input_bridge import create as icreate,evaluate as ievaluate
  from static_agent_training.experimental.agent_s_plus_input_bridge_gpu import scores as iscores
  import numpy as np
  m=self.models()[0];state=icreate(m);tasks=[(8,-7),(-8,7)]*6
  a=ievaluate(state,tasks,seed=19,round_limit=12);b=iscores([state],tasks,seed=19,round_limit=12)[0]
  for k in ['successes','emitted','actions','cover_updates']:self.assertEqual(a[k],b[k])
  self.assertEqual(a['state']['permutation'],b['state']['permutation']);np.testing.assert_allclose(a['state']['evidence'],b['state']['evidence'],atol=1e-12,rtol=1e-12)
 def test_multiregion_gpu_evolution_resume(self):
  import tempfile
  from pathlib import Path
  from static_agent_training.experimental.agent_s_bridge_experiment import run
  parents=self.models()[0].parents
  with tempfile.TemporaryDirectory() as tmp:
   base=Path(tmp);opts=dict(parents=parents,population=3,episodes=4,round_limit=8,seed=55,backend='gpu',learning='global-banks',regions=2)
   a=run(directory=base/'whole',generations=2,**opts)
   run(directory=base/'resume',generations=1,**opts)
   b=run(directory=base/'resume',generations=2,resume=True,**opts)
   self.assertEqual(a['champion'],b['champion']);self.assertEqual(a['history'],b['history']);self.assertEqual(a['champion']['regions'],2)

 def test_rewired_package_feedback_is_external_and_frozen_parity(self):
  from static_agent_training.experimental.agent_s_plus_environment import RewiredNumberLine
  m=self.models()[0];state=create(m);tasks=[(0,-3),(0,3),(-10,8)]
  spec=RewiredNumberLine.create()
  reference=evaluate(m,tasks,seed=6,round_limit=8,trace=True,environment=spec)
  result=learning_evaluate(state,tasks,seed=6,round_limit=8,trace=True,bridge_learning=False,specialist_learning=False,environment=spec)
  self.assertEqual(reference['trace'],result['trace']);self.assertEqual(result['state'],state)
  learning=learning_evaluate(state,tasks,seed=6,round_limit=8,bridge_learning=False,specialist_learning=True,environment=spec)
  self.assertEqual(learning['state']['source'],state['source']);self.assertEqual(learning['cover_updates'],0)
