import tempfile
from pathlib import Path
from tests.test_agent_z_workspace import AgentZWorkspaceTests
from static_agent_training.workspace import Workspace
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
class DControlWorkspaceTests(AgentZWorkspaceTests):
 def test_session_resume_snapshot_learning_stream_and_assessment(self):
  with tempfile.TemporaryDirectory() as temp:
   w=Workspace(Path(temp))
   config=dict(role='specialist',population=2,generations=1,episodes=3,regions=2,initial_nodes=3,learning='off',speciation=True)
   job=w.post('/api/sessions',dict(kind='agent-d-control-training',name='D control test',config=config));self.wait(w,job)
   run=job['run'];self.assertEqual(w.detail(run)['series'][0]['x'],1)
   snapshot=w.models.snapshots(run,'agent-d-control')[0]['id'];base=dict(snapshot=snapshot,lifetime_id='d-control-workspace-test')
   self.assertTrue(w.post('/api/brain-scan',base)['nodes'])
   r=w.post('/api/attempt',dict(base,start=0,goal=3,seed=7,learning=False));self.assertTrue(r['frames'][-1]['done'])
   saved=w.post('/api/save-population',dict(run=run,count=2))
   assessment=w.post('/api/sessions',dict(kind='assessment',name='D frozen',config=dict(populations=[saved['id']],episodes=3)));self.wait(w,assessment)
   resumed=w.post('/api/resume-run',dict(run=run,generations=2));self.wait(w,resumed)
   bridge=w.post('/api/sessions',dict(kind='agent-d-control-training',name='D bridge test',config=dict(role='bridge',parent_a=saved['id'],parent_b=saved['id'],population=2,generations=1,episodes=3,regions=1,initial_nodes=3,learning='off',speciation=True)));self.wait(w,bridge)
   payload=read_z_artifact(Path(bridge['directory'])/'snapshots/00001.json.gz');self.assertEqual(payload['schema_version'],'crt-agent-d-control-bridge-v1');self.assertNotIn('pairs',payload)
   snap=w.models.snapshots(bridge['run'],'agent-d-control')[0]['id'];self.assertTrue(w.post('/api/brain-scan',dict(snapshot=snap,lifetime_id='d-bridge-workspace-test'))['nodes'])
   r=w.post('/api/attempt',dict(snapshot=snap,lifetime_id='d-bridge-workspace-test',start=0,goal=3,seed=7,learning=False));self.assertTrue(r['frames'][-1]['done'])
