import tempfile,unittest,json
from pathlib import Path
from static_agent_training.experimental.grid_2d_environment import Grid2D,encode,decode,task_split,VECTORS
from static_agent_training.experimental.agent_s import AgentS
from static_agent_training.experimental.agent_s_plus import AgentSPlus,evaluate,retained
from static_agent_training.experimental.agent_s_plus_training import run
from static_agent_training.initialize import I,pair_id
class GridTests(unittest.TestCase):
 def model(self,slot):return AgentSPlus(AgentS({pair_id(I,I):(I,I)},[[0.]*25],[[0.]*24],[[1000. if i==slot else -1000. for i in range(9)]],[[1000.]],width=24,regions=2,balanced_input=True))
 def test_native_each_motor_and_boundary(self):
  w=Grid2D()
  for slot,wire in enumerate(sorted(w.actions)):
   dx,dy=VECTORS[w.actions[wire]];m=self.model(slot)
   # Unique loop pair pools regional arrivals -> one physical emission per round.
   for point in [(0,0),(-3,-3),(3,3)]:
    goal=(max(-3,min(3,point[0]+dx)),max(-3,min(3,point[1]+dy)))
    if goal==point:continue
    r=evaluate(m,[(encode(point),encode(goal))],environment='grid-2d',trace=True,learning='off');self.assertEqual(r['successes'],1);self.assertEqual(r['actions'],1);self.assertEqual(r['trace'][-1]['position'],encode(goal))
 def test_native_python_environment_feedback(self):
  w=Grid2D();wire=next(k for k,v in w.actions.items() if VECTORS[v]==(1,0));m=self.model(sorted(w.actions).index(wire));task=(encode((0,0)),encode((3,0)));w.reset(task)
  # Force expectation mode; physical state is unchanged, each native observation agrees.
  d=m.base.to_data();d['mode_logits']=[[-1000.]];m=AgentSPlus(AgentS.from_data(d));r=evaluate(m,[task],environment='grid-2d',trace=True,learning='global',return_state=True)
  for t in r['trace']:
   if t['observation']is not None:self.assertEqual(int(t['observation'],16),int.from_bytes(w.measurement(),'big'))
  self.assertEqual(retained(r).base.to_data(),m.base.to_data())
 def test_split_reflections_and_rotations(self):
  split=task_split(7);self.assertFalse(set(split['training'])&set(split['assessment']));self.assertEqual(len(split['training'])+len(split['assessment']),49)
  for subset in split.values():
   for i in subset:
    x,y=decode(i)
    for q in [(-x,y),(x,-y),(-y,x)]:self.assertIn(encode(q),subset)
 def test_native_trajectory_matches_environment(self):
  from static_agent_training.initialize import K,term_id
  from itertools import groupby
  from static_agent_training.experimental.grid_2d_environment import sample_tasks
  pairs={pair_id(I,I):(I,I),pair_id(I,K):(I,K)};terms={term_id(I):I,term_id(K):K}
  base=AgentS(pairs,[[0.]*25 for _ in pairs],[[0.]*24 for _ in terms],[[0.]*9 for _ in terms],[[0.] for _ in terms],terms=terms,width=24,regions=2,balanced_input=True);m=AgentSPlus(base);tasks=sample_tasks(89,100)
  r=evaluate(m,tasks,seed=77,environment='grid-2d',learning='off',trace=True);w=Grid2D()
  for ep,events in groupby(r['trace'],key=lambda t:t['episode']):
   w.reset(tasks[ep])
   for _,events_in_round in groupby(events,key=lambda t:t['round']):
    group=list(events_in_round);signals=[bytes(3),bytes(3)];modes=[False,False]
    for t in group:
     if t['signal']is not None:signals[t['region']]=int(t['signal'],16).to_bytes(3,'big');modes[t['region']]=t['mode']=='action'
    w.interpret(signals,action_mask=modes)
    for t in group:
     self.assertEqual(t['position'],w.position);self.assertEqual(t['actions'],12-w.remaining)
     if t['observation']is not None:self.assertEqual(int(t['observation'],16),int.from_bytes(w.measurement(),'big'))
 def test_training_resume(self):
  with tempfile.TemporaryDirectory() as d:
   kw=dict(directory=Path(d),population=4,episodes=8,learning='off',environment='grid-2d')
   self.assertEqual(run(generations=1,**kw)['status'],'completed');self.assertEqual(run(generations=2,resume=True,**kw)['status'],'completed')
