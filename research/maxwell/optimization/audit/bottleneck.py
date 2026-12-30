"""How much of the goal-induced distribution change survives one reduction?"""
from audit import Model, test
from pathlib import Path
import numpy as np
import json,gzip

def embedding(model, tasks, permutation):
    weights=np.array(model['embedding'])
    model['embedding']=np.column_stack([weights[:,0],weights[:,1:][:,permutation]]).tolist()
    m=Model(model)
    emission=np.zeros((m.n,8))
    for q,(term,_,status,cost) in enumerate(m.plan):
        if status or cost>m.m.reduction_budget:
            emission[q,7]=1.
            continue
        gate=m.gate[term,0]
        emission[q,6]=1-gate
        emission[q,:6]=gate*m.ac[term]/m.ac[term].sum()
    true=m.embed(tasks)
    false=[]
    for j in range(24):
        shuffled=tasks.copy()
        for h in range(8):
            mask=tasks[:,1]//81==h
            shuffled[mask,1]=np.random.default_rng(700+j*8+h).permutation(tasks[mask,1])
        false.append(m.embed(shuffled))
    delta=true-np.asarray(false)
    return dict(pairs=m.n,outputs=len(set(m.plan[m.plan[:,2]==0,0].tolist())),
                swapped_fraction=float(np.mean(permutation!=np.arange(9600))),
                crossed_fraction=float(np.mean((permutation<4800)!=(np.arange(9600)<4800))),
                activation_tv=float(np.abs(delta).sum(-1).mean()/2),
                emission_mode_and_motor_tv=float(np.abs(delta@emission).sum(-1).mean()/2))

if __name__=='__main__':
    for path in ('baseline','revised'):
        for mode in ('frozen','adapted'):
            with gzip.open(Path(path)/'champion.json.gz') as f:data=json.load(f)
            perm=np.arange(9600) if mode=='frozen' else np.load(Path(path)/'final-perm.npy')
            print(path,mode,embedding(data,np.array(test),perm))
