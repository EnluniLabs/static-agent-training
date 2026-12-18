import unittest,json
from pathlib import Path
from tests.test_agent_s_bridge_resident import BridgeResidentTests
from static_agent_training.experimental.agent_s_plus_merge import merge_agents,population
from static_agent_training.experimental.agent_s_plus import AgentSPlus
class DirectMergeTests(unittest.TestCase):
 def test_union_averages_and_source_immutability(self):
  a,b=BridgeResidentTests().models()[0].parents;before=[a.to_data(),b.to_data()];m=merge_agents(a,b)
  self.assertEqual(set(m.ids),set(a.ids)|set(b.ids));self.assertEqual(set(m.term_ids),set(a.term_ids)|set(b.term_ids));self.assertEqual([a.to_data(),b.to_data()],before)
  for name,keys,indices in [('embedding',m.ids,(a.index,b.index)),('expectations',m.term_ids,(a.output_index,b.output_index)),('mode_logits',m.term_ids,(a.output_index,b.output_index)),('action_logits',m.term_ids,(a.output_index,b.output_index))]:
   for i,key in enumerate(keys):self.assertEqual(getattr(m.base,name)[i],[(x+y)/2 for x,y in zip(getattr(a,name)[indices[0][key]],getattr(b,name)[indices[1][key]])])
  d=population(m,3);self.assertEqual(len(d['members']),3);self.assertEqual(d['members'][0]['budgets'],[0]*len(m.ids));self.assertNotIn('parents',m.to_data());self.assertEqual(AgentSPlus.from_data(json.loads(json.dumps(m.to_data()))).to_data(),m.to_data())

 def test_developed_terms_survive_gpu_evolution_and_resume(self):
  from static_agent_training.initialize import I,pair_id,term_id,depth
  from static_agent_training.experimental.agent_s import AgentS
  from static_agent_training.experimental.agent_s_plus_training import run
  from static_agent_training.experiment import write_json
  import tempfile
  # Closed inherited term deeper than the baseline six-level seed generator.
  t=('var',0)
  for _ in range(9):t=('abs',t)
  self.assertGreater(depth(t),6)
  pairs={pair_id(I,I):(I,I),pair_id(I,t):(I,t),pair_id(t,I):(t,I)};terms={term_id(I):I,term_id(t):t}
  parent=AgentS(pairs,[[0.]*25 for _ in pairs],[[0.]*24 for _ in terms],[[0.]*9 for _ in terms],[[0.] for _ in terms],terms=terms,regions=2)
  merged=merge_agents(parent,parent)
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);source=p/'initial.json.gz';write_json(source,population(merged,3));opts=dict(initial_population=source,population=3,episodes=3,seed=11,backend='gpu',learning='global',evidence_clock='local',measure_directions=True)
   a=run(directory=p/'full',generations=3,**opts);run(directory=p/'resume',generations=1,**opts);b=run(directory=p/'resume',generations=3,resume=True,**opts)
   self.assertEqual(a['champion'],b['champion']);self.assertEqual(a['history'],b['history'])
