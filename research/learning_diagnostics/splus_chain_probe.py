"""Isolated capacity experiment. Two coherent paths, no hand-specified moves or goal bits."""
from pathlib import Path
import json, copy, random
from collections import defaultdict
from statistics import mean
from static_agent_training.initialize import I,K,pair_id,term_id
from static_agent_training.experimental.agent_s import AgentS
from static_agent_training.experimental.agent_s_plus import AgentSPlus
from static_agent_training.experimental.agent_s_plus_learning_gpu import scores,adapted
from static_agent_training.experimental.oriented_light_grid import task_split,sample_tasks,eligible_tasks

def template():
    pairs,terms,starts={}, {}, []
    for end in (I,K):
        b=end
        for _ in range(12):
            b=('abs',b)
        a=I
        starts.append(pair_id(b,a))
        for _ in range(12):
            pairs[pair_id(b,a)]=(b,a)
            for x in (a,b,b[1]):
                terms[term_id(x)]=x
            b,a=b[1],b
    t=len(terms)
    rng=random.Random(101)
    m=AgentSPlus(AgentS(pairs,[[0.]*25 for _ in pairs],[[rng.gauss(0,1) for _ in range(24)] for _ in terms],
        [[0.]*12 for _ in terms],[[0.] for _ in terms],terms=terms,action_count=12,regions=4))
    assert len(m.ids)==24 and sum(x>=0 for x in m.base.plan['next'])==22
    return m,[m.index[x] for x in starts]

def build(m,starts,genome):
    bits,moves,gates=genome
    x=copy.copy(m)
    x.base=copy.copy(m.base)
    x.embedding=x.base.embedding=[[-20.]+[0.]*24 for _ in m.ids]
    x.embedding[starts[0]][0]=0.
    x.embedding[starts[1]][0]=-10.
    for j in bits:
        x.embedding[starts[1]][j+1]=20.
    x.base.action_logits=[[12. if a==v else 0. for a in range(12)] for v in moves]
    x.base.mode_logits=[[v] for v in gates]
    return x

def evolve(axis,folder,seed=11,gens=80,sparse=False):
    m,starts=template()
    split=task_split(11)
    rng=random.Random(seed)
    opts=dict(environment='light-grid-oriented',chains_per_region=4)
    pop=[([rng.randrange(24)],[rng.randrange(12) for _ in m.term_ids],[6. for _ in m.term_ids]) for _ in range(128)]
    history=[]
    for gen in range(1,gens+1):
        tasks=sample_tasks(f'probe:{seed}:{gen}',500,split['training'],axis)
        models=[build(m,starts,g) for g in pop]
        rows=scores(models,tasks,seed=seed*10000+gen,learning=True,**opts)
        ranks=sorted(range(len(pop)),key=lambda i:-rows[i]['successes'])
        champ=ranks[0]
        history.append(dict(gen=gen,mean=mean(r['successes'] for r in rows)/500,best=rows[champ]['successes']/500,
                            bits=pop[champ][0],tested=rows[champ]['tested'],updates=rows[champ]['cover_updates']))
        if gen==1 or gen%20==0:
            print(axis,history[-1],flush=True)
        if gen==gens:
            break
        pop=[pop[i] for i in ranks[:16]]
        while len(pop)<128:
            bits,moves,gates=copy.deepcopy(pop[rng.randrange(16)])
            if rng.random()<.25:
                j=rng.randrange(24)
                bits=[j] if sparse else list(set(bits)^{j})
            if rng.random()<.2:
                gates[rng.randrange(len(gates))]=rng.choice([-5.,0.,3.,6.,10.])
            for _ in range(rng.choice([1,1,1,2,3])):
                moves[rng.randrange(len(moves))]=rng.randrange(12)
            pop.append((bits,moves,gates))
    winner=AgentSPlus.from_data(models[champ].to_data())
    after=adapted(winner,rows[champ])
    pool=eligible_tasks(tuple(split['assessment']),axis)
    tasks=list(pool)*6
    rng=random.Random(20261220)
    rng.shuffle(tasks)
    by_start=defaultdict(list)
    for s,g in pool:
        by_start[s].append(g)
    decoys=[rng.choice(by_start[s]) for s,g in tasks]
    result={'seed':seed,'axis':axis,'sparse':sparse,'episodes':len(tasks),'unique_tasks':len(pool),'history':history}
    for key,stim in [('real',None),('decoy',decoys)]:
        test=scores([winner,after],tasks,seed=4321,view_trace=True,learning=False,
                    presented_goals=stim,_continue_state=True,**opts)
        result[key]=[r['successes']/len(tasks) for r in test]
    print(axis,result['real'],result['decoy'],flush=True)
    folder.mkdir(exist_ok=True,parents=True)
    for key,data in [('results',result),('inherited',winner.to_data()),('adapted',after.to_data())]:
        (folder/f'{axis}-{seed}-{key}.json').write_text(json.dumps(data,indent=2))

if __name__=='__main__':
    import sys
    for a in sys.argv[1:] or ['mixed','horizontal','vertical']:
        evolve(a,Path('runs/splus-coherent-path-probe-20261220'))
