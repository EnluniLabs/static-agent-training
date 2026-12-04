import tempfile
from pathlib import Path
from tests.test_agent_z_workspace import AgentZWorkspaceTests
from static_agent_training.workspace import Workspace
from static_agent_training.experimental.agent_z import Structure
from static_agent_training.experimental.agent_z_plus import AgentZPlus
from static_agent_training.initialize import I
from static_agent_training.experiment import write_json

class BridgeWorkspaceTests(AgentZWorkspaceTests):
    def test_session_resume_frozen_snapshot_and_assessment(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); workspace=Workspace(root)
            structure,_=Structure.develop([(I,I)])
            parent=AgentZPlus(structure,[[0.]*9],[[0.]*8])
            path=root/'runs/populations/parents.json.gz'
            write_json(path,dict(schema_version='crt-agent-z-plus-population-v1',name='Parents',source_type='test',
                config=dict(model='agent-z-plus',environment='original',sensory_partitions=2),
                members=[dict(individual=parent.to_data())]))
            config=dict(parent_a='populations/parents.json.gz',parent_b='populations/parents.json.gz',
                population=2,generations=1,episodes=2,learning='off',speciation=True)
            job=workspace.post('/api/sessions',dict(kind='agent-bridge-training',name='Bridge test',config=config))
            self.wait(workspace,job)
            run=job['run']
            self.assertEqual(workspace.detail(run)['series'][0]['x'],1)
            snapshot=workspace.models.snapshots(run,'agent-bridge')[0]['id']
            base=dict(snapshot=snapshot,lifetime_id='agent-bridge-workspace-test')
            original=workspace.models.load(snapshot)[1]
            scan=workspace.post('/api/brain-scan',base)
            self.assertEqual(len(scan['parent_ids']),2)
            with self.assertRaisesRegex(ValueError,'evolution only'):
                workspace.post('/api/attempt',dict(base,start=-2,goal=3,seed=7,learning=True))
            result=workspace.post('/api/attempt',dict(base,start=-2,goal=3,seed=7,learning=False))
            self.assertTrue(result['frames'][-1]['done'])
            self.assertEqual(result['learning']['empirical_updates'],0)
            self.assertEqual(workspace.models.load(snapshot)[1],original)
            workspace.post('/api/reset-lifetime',base)
            saved=workspace.post('/api/save-population',dict(run=run,count=2))
            assessment=workspace.post('/api/sessions',dict(kind='assessment',name='Bridge frozen',
                config=dict(populations=[saved['id']],episodes=2)))
            self.wait(workspace,assessment)
            report=workspace.detail(assessment['run'])['report']
            metric=report['populations'][0]['individuals'][0]['assessment']
            self.assertIsNone(metric['prediction_accuracy'])
            self.assertIn('modal_representation_agreement',metric)
            resumed=workspace.post('/api/resume-run',dict(run=run,generations=2))
            self.wait(workspace,resumed)
            self.assertEqual(len(workspace.detail(run)['series']),2)
