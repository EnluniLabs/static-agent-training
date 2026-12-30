"""CPU-only trainer lifecycle parity. Test scores are fixed inputs; CUDA is never called."""
import contextlib
import io
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from static_agent_training.experimental import agent_s_plus_maxwell as trainer
from static_agent_training.experimental.maxwell_host import draw_weights, load, export
from static_agent_training.experimental.agent_z_experiment import read_z_artifact


class HostArray(np.ndarray):
    def get(self):
        return np.asarray(self)


def evaluate(models, wires, field, seed, move_cap, progress, learning):
    assert not learning
    # Host-side reproduction receives the same non-tied scores in every process.
    scores = np.arange(13*len(models), dtype=np.int32).reshape(-1,13)
    random.Random(seed).shuffle(order := list(range(len(models))))
    return scores[order],(np.arange(2).view(HostArray),)*3


def checkpoint(directory):
    state = load(directory)
    for key in ('seconds','breeding_seconds','wall_seconds','checkpoint_seconds'):
        for record in state['history']:
            record.pop(key,None)
    for row in state['population']:
        for key,v in row['individual'].items():
            if isinstance(v,np.ndarray):
                row['individual'][key] = v.tolist()
    return state


class FastHostTests(unittest.TestCase):
    def test_stochastic_parity(self):
        for seed in [0, 1, 77, 117283319]:
            a = random.Random(seed)
            b = random.Random(seed)
            for width in (1,6,1,9601,9600,9601,9600,1,1,20253):
                original = np.array([a.gauss(0, .1) for _ in range(width)])
                optimized = draw_weights(b,width,.1)
                self.assertEqual(original.tobytes(),optimized.tobytes())
                self.assertEqual(a.getstate(),b.getstate())

    def test_training_lifecycle(self):
        tasks = [(0,2),(1,3),(0,5),(2,6),(3,5),(1,5)]
        scene = np.zeros((648,150),dtype='<u4')
        world = (scene,scene,tasks,np.array(tasks))
        kwargs = dict(population=4,episodes=2,seed=11,random_grid=True,
                      evolve_regions=True,axis="horizontal",wiring_mode="paired",
                      held_episodes=4, maxwell_views=True)
        with contextlib.ExitStack() as ctx:
            root=Path(ctx.enter_context(tempfile.TemporaryDirectory(dir='.')))
            ctx.enter_context(contextlib.redirect_stdout(io.StringIO()))
            ctx.enter_context(patch.multiple(trainer, cp=np, world=lambda *_:world, baseline=lambda *_:(.1,.1),
                    score_layouts=evaluate, wire_scene=lambda *_:scene,
                    scores=lambda *_args,**_kwargs:np.zeros((1,13),dtype=np.int32)))
            # Explicitly skip adapted CUDA assessment in this CPU-only test.
            # Initial directories would be created by the fresh-run trainer.
            # Provide adapt-every during the first baseline call.
            def initial(path,**params):
                def init_baseline(*_):
                    (path/'adapt-every').write_text('1000')
                    return .1,.1
                with patch.object(trainer,'baseline',init_baseline):
                    trainer.run(path,**kwargs,**params)
            initial(root/'slow_run', generations=3)
            initial(root/'fast_run', generations=1, fast_host=True)
            trainer.run(root/'fast_run', **kwargs,generations=3, resume=True, fast_host=True)
            a,b = checkpoint(root/'slow_run'),checkpoint(root/'fast_run')
            self.assertTrue(a==b)
            self.assertTrue(read_z_artifact(root/'slow_run/champion.json.gz')==
                            read_z_artifact(root/'fast_run/champion.json.gz'))
            with self.assertRaises(ValueError):
                trainer.run(root/'fast_run', **kwargs,generations=4,resume=True)
            export(root/'fast_run',root/'export')
            self.assertTrue(checkpoint(root/'export')==b)


if __name__ == '__main__':
    unittest.main()
