import unittest,copy,random,math,tempfile,json
from pathlib import Path
from tests.test_agent_s_expectation_bridge import ExpectationBridgeTests
from static_agent_training.experimental.agent_s_expectation_bridge import AgentSExpectationBridge,create,evaluate

class TwoRegionExpectationBridgeTests(ExpectationBridgeTests):
 @classmethod
 def setUpClass(cls):
  super().setUpClass();d=cls.model.to_data();d['regions']=2;d['controller']['regions']=2;cls.model=AgentSExpectationBridge.from_data(d);cls.state=create(cls.model)
 def test_own_feedback_matches_the_covering_objective(self):
  import numpy as np
  result=evaluate(self.state,self.tasks,seed=31,trace=True);evidence=np.zeros((24,24));factor=2**(-1/10000)
  for event in result['trace']:
   if event['kind']!='bridge' or event['observation'] is None:continue
   logits=self.model.core.expectations[self.model.output_index[event['result']]];obs=int(event['observation'],16);evidence*=factor
   for i,z in enumerate(logits):
    for j in range(i%2,24,2):
     bit=(obs>>(23-j))&1;evidence[i,j]+=max(0.,math.log(2.)-(max(z,0)-z*bit+math.log1p(math.exp(-abs(z)))))
  np.testing.assert_allclose(result['state']['evidence'],evidence,rtol=1e-12,atol=1e-12)
  self.assertTrue(any(e['bank']==-1 and e['region']==1 for e in result['trace']))
 def test_expectation_feedback_refills_and_pools_bridge_regions(self):
  from static_agent_training.initialize import I,pair_id,term_id
  parents=self.model.parents;pairs={pair_id(I,I):(I,I)};terms={term_id(I):I};targets=sum(len(x.ids) for x in parents)+1
  m=AgentSExpectationBridge(parents,pairs,terms,[[0.]*25],[[0.]*targets],expectation_logits=[[0.]*24],emission_logits=[[-1000.]],regions=2)
  result=evaluate(create(m),[(0,-3)],seed=6,round_limit=3,trace=True);events=[e for e in result['trace'] if e['bank']==-1]
  self.assertEqual(result['actions'],0);self.assertEqual(result['bridge_tested'],3);self.assertEqual([e['pooled_chains'] for e in events],[2,2,2]);self.assertEqual([e['budget_before'] for e in events],[128,191,254])
 def test_two_region_evolution_gpu_resume_and_frozen_banks(self):
  from static_agent_training.experimental.agent_s_expectation_bridge_experiment import run
  from static_agent_training.experimental.agent_z_experiment import read_z_artifact
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);opts=dict(parents=self.model.parents,population=3,episodes=4,round_limit=8,seed=55,backend='gpu',learning='global',regions=2,specialist_learning=False)
   a=run(directory=p/'whole',generations=2,**opts);run(directory=p/'resume',generations=1,**opts);b=run(directory=p/'resume',generations=2,resume=True,**opts)
   self.assertEqual(a['champion'],b['champion']);self.assertEqual(a['history'],b['history']);self.assertEqual(a['champion']['regions'],2)
   for statefile in (p/'whole/adapted-champions').glob('*.json.gz'):
    state=read_z_artifact(statefile)
    for cover,parent in zip(state['bank_covers'],self.model.parents):self.assertEqual(json.loads(json.dumps(cover['source'])),json.loads(json.dumps(parent.to_data())));self.assertEqual(cover['evidence_count'],0)
