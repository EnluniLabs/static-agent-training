import gzip
import json
from pathlib import Path
import signal
import os
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from static_agent_training.experimental.model_comparison import run_study
from static_agent_training.play import handler_for
from static_agent_training.workspace_sessions import SessionManager, process_identity
from static_agent_training.experimental.bit_model import BitModel, run_episode as sensory_episode
from static_agent_training.experimental.number_line import StimulusNumberLine
from static_agent_training.experimental.senses import SensoryAdapter
from static_agent_training.seeds import derive


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), handler_for({}, status_root=self.root))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f'http://127.0.0.1:{self.server.server_port}'
        self.token = self.get('/api/bootstrap')['token']

    def tearDown(self):
        for path in (self.root / 'runs/ui-sessions').glob('*.json'):
            record = json.loads(path.read_text())
            if record.get('process_identity') and process_identity(record['pid']) == record['process_identity']:
                try:
                    os.killpg(record['pid'], signal.SIGINT)
                except ProcessLookupError:
                    pass
        for process in self.server.RequestHandlerClass.workspace.sessions.children.values():
            try:
                process.wait(timeout=10)
            except Exception:
                process.kill()
                process.wait()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.temporary.cleanup()

    def get(self, path):
        with urlopen(self.base + path, timeout=20) as response:
            return json.load(response)

    def post(self, path, data, *, token=True, origin=None):
        headers = {'Content-Type': 'application/json'}
        if token:
            headers['X-Workspace-Token'] = self.token
        if origin:
            headers['Origin'] = origin
        request = Request(self.base + path, data=json.dumps(data).encode(), headers=headers)
        with urlopen(request, timeout=20) as response:
            return json.load(response)

    def wait_for(self, predicate, timeout=20):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            result = predicate()
            if result:
                return result
            time.sleep(.1)
        self.fail('Timed out waiting for temporary workspace session')

    def test_workspace_can_open_empty_and_controls_require_same_origin_token(self):
        with urlopen(self.base) as response:
            self.assertIn('Animal playground', response.read().decode())
        self.assertEqual(self.get('/api/runs'), [])
        config = dict(kind='training', config=dict(population=2, generations=1, episodes=1, assessment_episodes=1, backend='python'))
        for options in (dict(token=False), dict(origin='https://unrelated.example')):
            with self.assertRaises(HTTPError) as error:
                self.post('/api/sessions', config, **options)
            self.assertEqual(error.exception.code, 403)
            error.exception.close()
        self.assertFalse((self.root / 'runs').exists())
        for path in ('/api/run?run=../', '/api/models?run=../../&model=senses', '/api/log?run=/tmp'):
            with self.assertRaises(HTTPError) as error:
                self.get(path)
            self.assertEqual(error.exception.code, 400)
            error.exception.close()


    def test_comparison_charts_and_both_frozen_snapshot_formats(self):
        directory = self.root / 'runs/interfaces/fixture'
        run_study(directory, dict(population=1, seeds=[48], episodes=2, assessment_episodes=3, receptors=256))
        detail = self.get('/api/run?' + urlencode(dict(run='interfaces/fixture')))
        self.assertEqual(detail['kind'], 'interfaces')
        self.assertEqual(len(detail['series']), 1)
        self.assertIsNotNone(detail['series'][0]['random'])
        for model in ('baseline', 'senses'):
            snapshots = self.get('/api/models?' + urlencode(dict(run='interfaces/fixture', model=model)))
            self.assertEqual(len(snapshots), 2)
            task = dict(snapshot=snapshots[0]['id'], start=12, goal=-3, seed=42)
            before = {path: path.read_bytes() for path in directory.rglob('*.json.gz')}
            result = self.post('/api/attempt', task)
            self.assertEqual(result, self.post('/api/attempt', task))
            self.assertTrue(result['frames'][-1]['done'])
            self.assertEqual({path: path.read_bytes() for path in before}, before)
            if model == 'senses':
                self.assertEqual(len(result['frames'][0]['sensory']) * 4, 256)
                result = self.post('/api/attempt', dict(task, world='expanded', start=25, goal=-25))
                self.assertEqual((result['lower'], result['upper']), (-30, 30))
                with urlopen(self.base + '/api/export?' + urlencode(dict(snapshot=snapshots[0]['id']))) as response:
                    saved = json.loads(gzip.decompress(response.read()))
                    self.assertEqual(saved['schema_version'], 'crt-bit-model-v1')
                reference = BitModel.from_data(saved)
                reference.embedding_rng.seed(derive(42, 'interactive', 'embedding'))
                reference.output_rng.seed(derive(42, 'interactive', 'output'))
                raw = StimulusNumberLine(lower=-30, upper=30)
                final = sensory_episode(reference, SensoryAdapter(raw, reference.senses), (25, -25), learn=False)[-1]
                self.assertEqual((final.done, final.success, final.reason, raw.position, raw.actions),
                                 (result['frames'][-1]['done'], result['frames'][-1]['success'],
                                  result['frames'][-1]['reason'], result['frames'][-1]['position'],
                                  result['frames'][-1]['actions']))




    def test_current_model_family_metadata_keeps_legacy_runs_readable(self):
        from dataclasses import asdict
        from static_agent_training.evolution import TrainingConfig
        from static_agent_training.experiment import write_json
        for name, settings in [('categorical', {}),
                ('old-fixed', dict(model='senses')),
                ('agent-x', dict(model='senses',sensory_interface='signals',sensory_partitions=4)),
                ('agent-y', dict(model='senses',agent_y=True))]:
            config=TrainingConfig(**settings)
            write_json(self.root/'runs'/name/'config.json',dict(config=asdict(config)))
        self.server.RequestHandlerClass.workspace.invalidate()
        rows={r['run']:r for r in self.get('/api/runs')}
        self.assertNotIn('model_family',rows['categorical'])
        self.assertNotIn('model_family',rows['old-fixed'])
        self.assertEqual(rows['agent-x']['model_family'],'agent-x')
        self.assertEqual(rows['agent-y']['model_family'],'agent-y')
