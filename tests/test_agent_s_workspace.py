import unittest,tempfile,time,json
from pathlib import Path
from static_agent_training.workspace import Workspace
from static_agent_training.populations import list_populations

class AgentSWorkspaceTests(unittest.TestCase):
 def wait(self,w,job):
  deadline=time.monotonic()+30
  while time.monotonic()<deadline:
   r=w.sessions.get(job['id'])
   if r['state'] not in ('running','stopping'):
    self.assertEqual(r['state'],'completed',Path(job['log']).read_text());return
   time.sleep(.05)
  self.fail(Path(job['log']).read_text())
 def test_workspace_training_resume_graph_playground_candidates_assessment(self):
  with tempfile.TemporaryDirectory() as tmp:
   w=Workspace(Path(tmp));job=w.post('/api/sessions',dict(kind='agent-s-training',name='S test',config=dict(population=2,generations=1,episodes=3,learning='empirical',speciation=True)))
   self.wait(w,job);run=job['run'];self.assertEqual(w.runs()[0]['model_family'],'agent-s');self.assertEqual(w.detail(run)['series'][0]['x'],1)
   snap=w.models.snapshots(run,'agent-s')[0]['id'];original=w.models.load(snap)[1]
   base=dict(snapshot=snap,lifetime_id='agent-s-workspace-test');g=w.post('/api/brain-scan',base)
   self.assertTrue(any(n.get('term_id') for n in g['nodes']));self.assertTrue(any(e.get('measure')=='NF(B A)' for e in g['edges']))
   a=w.post('/api/attempt',dict(base,start=-2,goal=3,seed=7,learning=True,learning_mode='empirical'))
   self.assertTrue(a['frames'][-1]['done']);self.assertEqual(a['learning']['structural_corrections'],0)
   self.assertEqual(w.models.load(snap)[1],original)
   w.post('/api/reset-lifetime',base)
   with self.assertRaises(ValueError):w.post('/api/attempt',dict(base,start=0,goal=2,seed=1,learning=True,learning_mode='structural'))
   p=w.post('/api/save-population',dict(run=run,count=2));self.assertEqual(list_populations(w.root)[0]['model'],'agent-s')
   assessment=w.post('/api/sessions',dict(kind='assessment',name='S frozen',config=dict(populations=[p['id']],episodes=4)))
   self.wait(w,assessment);report=w.detail(assessment['run'])['report'];self.assertEqual(report['populations'][0]['model'],'agent-s');self.assertEqual(report['progress']['completed_animals'],2)
   seeded=w.post('/api/sessions',dict(kind='agent-s-training',name='Seeded S',config=dict(population=2,generations=1,episodes=3,initial_population=p['id'])))
   self.wait(w,seeded)
   resumed=w.post('/api/resume-run',dict(run=run,generations=2));self.wait(w,resumed);self.assertEqual(len(w.detail(run)['series']),2)
 def test_reject_unsupported_modes_regions_and_candidates(self):
  with tempfile.TemporaryDirectory() as tmp:
   w=Workspace(Path(tmp))
   for config in [dict(learning='structural'),dict(regions=3),dict(learning='both')]:
    with self.assertRaises(ValueError):w.post('/api/sessions',dict(kind='agent-s-training',config=config))
if __name__=='__main__':unittest.main()
