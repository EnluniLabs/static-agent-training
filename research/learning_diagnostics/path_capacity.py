"""Constructive capacity bound for two coherent S+ paths.

Use a deterministic limit for discrete offline search, then verify on the
unmodified GPU evaluator. The proxy only scores open-loop movement lists.
"""
from splus_chain_probe import template,build,scores,Path,json,random,defaultdict,task_split,eligible_tasks
from one_bit_probe import bits
from oriented_goal_audit import NEXT,VIEWS,NAMES
from static_agent_training.experimental.light_sensor_grid import physical_action_codes
import numpy as np


def order(region):
    # A is the default for three slots, B for the region that sees a positive bit.
    a=1 if region==0 else 0
    out=[]
    for i in range(6):
        steps=[i,12+i]
        if (region-i)%16 < (a-i)%16:
            steps.reverse()
        out+=steps
    return out


def search(training):
    starts,targets=np.array(training).T
    label=bits(training)
    rng=np.random.default_rng(11)
    # Pool training goals by start, binary branch and measurable target.
    _,idx=np.unique(VIEWS,return_inverse=True)
    masks=np.arange(24)[:,None]
    mass=np.zeros((24,2,324,len(VIEWS)),np.int32)
    np.add.at(mass,(masks,label.T,starts,idx[targets]),1)
    # For each bit and each motor list, count distinct hits per start.
    def fitness(j,actions):
        count=np.zeros(len(actions),np.int32)
        for k,seq in enumerate((range(12),order(j%4))):
            pose=np.broadcast_to(np.arange(324),(len(actions),324))
            visited=[]
            for h in seq:
                pose=NEXT[actions[:,h,None],pose]
                view=idx[pose]
                first=np.ones_like(view,dtype=bool)
                for old in visited:
                    first&=view!=old
                count+=(first*mass[j,k,np.arange(324),view]).sum(axis=1,dtype=np.int32)
                visited.append(view)
        return count
    best=(-1,None,None)
    for j in range(24):
        if np.any(label[:,j] == 1):
            pop=rng.integers(0,12,(64,18))
            for gen in range(32):
                hits=fitness(j,pop)
                if hits.max()>best[0]:
                    best=(int(hits.max()),j,pop[hits.argmax()].copy())
                keep=pop[np.argsort(-hits)[:8]]
                pop[8:]=keep[rng.integers(8,size=56)]
                pop[:8]=keep
                pop[8:, :]=np.where(rng.random((56,18))<0.09,rng.integers(12,size=(56,18)),pop[8:,:])
    return best


def fit(axis):
    split=task_split(11)
    train=eligible_tasks(tuple(split['training']),axis)
    hits,j,act=search(train)
    m,starts=template()
    actions=[0]*len(m.term_ids)
    for k,q in enumerate(starts):
        for a in act[12*k:12*k+12]:
            c=m.base.plan['result'][q]
            actions[c]=physical_action_codes().index(int(a))
            q=m.base.plan['next'][q]
    x=build(m,starts,([j],actions,[40.]*len(actions)))
    for row in x.embedding:
        row[:]=[4*v for v in row]
    for row in x.action_logits:
        row[:]=[4*v for v in row]
    opts=dict(environment='light-grid-oriented',chains_per_region=4,seed=4321)
    replay=scores([x],train,learning=True,**opts)[0]
    assert replay['successes']==hits and replay['tested']==0, (hits,replay['successes'])
    pool=eligible_tasks(tuple(split['assessment']),axis)
    tasks=list(pool)*6
    rng=random.Random(20261220)
    rng.shuffle(tasks)
    by_start=defaultdict(list)
    for s,g in pool:
        by_start[s].append(g)
    decoys=[rng.choice(by_start[s]) for s,g in tasks]
    real,sham=[scores([x],tasks,learning=False,view_trace=True,presented_goals=stim,**opts)[0]['successes']/len(tasks) for stim in [None,decoys]]
    info=dict(axis=axis,train=hits/len(train),held=real,decoy=sham,bit=j,actions=[NAMES[i] for i in act])
    print(info,flush=True)
    path=Path('runs/splus-coherent-path-probe-20261220')
    path.mkdir(parents=True,exist_ok=True)
    (path/f'{axis}-capacity.json').write_text(json.dumps(dict(model=x.to_data(),result=info),indent=2))


if __name__=='__main__':
    for axis in ('mixed','horizontal','vertical'):
        fit(axis)
