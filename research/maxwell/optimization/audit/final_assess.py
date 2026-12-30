import random,time,json,gzip,sys;sys.path.insert(0,"../../../..")
from pathlib import Path
import numpy as np
import cupy as cp
from static_agent_training.experimental.agent_s_plus_maxwell import world,wire_scene,scores,AgentS
scene,views,alltasks,held=world(11,True,'../maxwell-9600.npy')
tasks=[(s,g) for s,g in alltasks if s//9==g//9]
ground=random.Random('paired-ground:215').sample(tasks,16)
Path('grounding.json').write_text(json.dumps(ground))
models=[];wires=[]
for arm in ('baseline','revised'):
    path=Path(arm)
    with gzip.open(path/'champion.json.gz') as f:models.append(AgentS.from_data(json.load(f)))
    wires.append(json.loads((path/'champion-wiring.json').read_text()))
st=time.monotonic()
stats,cover=scores(models,(cp.asarray(ground,dtype=cp.int32),wire_scene(scene,wires)),'paired-ground-policy:215',
     learning=True,retain=True,eyes=True,move_cap=15,episode_chunk=1,
     on_chunk=lambda n:print(n,round(time.monotonic()-st,2),flush=True))
for j,arm in enumerate(('baseline','revised')):
    p=cover[0][j].get()
    assert np.array_equal(np.sort(p),np.arange(9600))
    print(arm,stats[j].tolist(),'changed',np.mean(p!=np.arange(9600)),'effective count',int(cover[2][j].get()))
    np.save(Path(arm)/'final-perm.npy',p)
