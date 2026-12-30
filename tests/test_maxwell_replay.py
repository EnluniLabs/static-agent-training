"""Paired frozen population replay and fixed-cover checks on a real specialist."""
import gzip
import json
from pathlib import Path
import unittest

import numpy as np


class MaxwellReplayTest(unittest.TestCase):
    def test_cached_dot_and_nonidentity_permutation(self):
        try:
            import cupy as cp
            if not cp.cuda.runtime.getDeviceCount():
                self.skipTest('CUDA unavailable')
        except (ImportError,RuntimeError) as exc:
            self.skipTest(str(exc))
        from static_agent_training.experimental.maxwell_replay import replay
        from static_agent_training.experimental.agent_s import AgentS
        root=Path(__file__).resolve().parents[1]/'research/maxwell/optimization'
        assets=root/'audit/revised'
        with gzip.open(assets/'champion.json.gz') as f:
            model=AgentS.from_data(json.load(f))
        from static_agent_training.experimental.agent_s_plus_maxwell import output_count
        self.assertEqual(output_count(model),2)
        with gzip.open(root/'audit/baseline/champion.json.gz') as f:
            self.assertEqual(output_count(AgentS.from_data(json.load(f))),1)
        wire=json.loads((assets/'champion-wiring.json').read_text())
        tasks=cp.asarray(json.loads((assets/'held-tasks.json').read_text()),dtype=cp.int32)
        scene=cp.asarray(np.load(root/'maxwell-9600.npy'))
        perm=cp.asarray(np.stack([np.arange(9600),np.load(assets/'final-perm.npy')]),dtype=cp.int32)
        args=([model]*2,[wire]*2,(tasks,scene),'maxwell:episode-test',15,perm)
        stats=replay(*args,per_episode=True)
        self.assertEqual(stats.shape,(2,250,13))
        np.testing.assert_array_equal(stats,replay(*args,per_episode=True,direct=True))
        np.testing.assert_array_equal(stats.sum(axis=1),replay(*args))
        self.assertFalse(np.array_equal(stats[0],stats[1]))
        # A single candidate and a batch must have identical random streams.
        np.testing.assert_array_equal(stats[0],replay([model],[wire],args[2],args[3],15,per_episode=True)[0])

    def test_random_policy(self):
        from static_agent_training.experimental.agent_s_plus_maxwell import baseline
        # From (x=3,y=4) toward (5,4), the heading is initially North.
        # Only an east step hits. Four of six actions translate, the other
        # two turn, flipping heading parity. Sum over even numbers of turns.
        _,hit=baseline(None,np.array([[39,41]],np.int32),1)
        self.assertAlmostEqual(hit,(2/3)/(1-(1/3)**2)/4)
