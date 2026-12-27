from static_agent_training.experimental.agent_s_plus_learning_gpu import scores
from static_agent_training.experimental.agent_s_plus import AgentSPlus
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experimental.oriented_light_grid import sample_tasks,task_split,transition,measurements
from pathlib import Path
from static_agent_training.experimental.view_race import view_race
import numpy as np
models=[AgentSPlus.from_data(read_z_artifact(Path(f'runs/splus-oriented-light-{p}-20261220/snapshots/01000.json.gz'))) for p in ['horizontal','vertical','merged']]
goals=task_split()['training']
tasks=sample_tasks('verify',500,goals)
kw=dict(environment='light-grid-oriented',learning=True,seed=11,chains_per_region=4)
a=scores(models,tasks,**kw)
b=scores(models,tasks,**kw,view_trace=True)
paths=np.stack([r.pop('view_trace') for r in b])
assert a==b
for path,r in zip(paths,a):
    wins=0
    for row,(s,g) in zip(path,tasks):
        for item in row:
            if item<0:break
            assert measurements()[s]!=measurements()[g]
            s=transition(s,item%100)
            assert item//10000==s
        wins+=measurements()[s]==measurements()[g]
    assert wins==r['successes']
print('GPU trace exact parity including end coverings',view_race(tasks,paths,goals).mean(axis=1))
