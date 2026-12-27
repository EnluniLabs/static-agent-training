"""Perturb only the gate logits in the constructive mixed candidate."""
import json
from pathlib import Path
from collections import defaultdict
import random
from static_agent_training.experimental.agent_s_plus import AgentSPlus
from static_agent_training.experimental.agent_s_plus_learning_gpu import scores,adapted
from static_agent_training.experimental.oriented_light_grid import eligible_tasks,task_split,sample_tasks

def main():
    path=Path('runs/splus-coherent-path-probe-20261220')
    data=json.loads((path/'mixed-capacity.json').read_text())
    bit=data['result']['bit']
    gates=[40,8,6,4,2]
    split=task_split(11)
    pool=eligible_tasks(tuple(split['assessment']))
    by_start=defaultdict(list)
    for s,g in pool:
        by_start[s].append(g)
    tasks=list(pool)*2
    rng=random.Random(20261220)
    rng.shuffle(tasks)
    decoys=[rng.choice(by_start[s]) for s,g in tasks]
    opts=dict(environment='light-grid-oriented',chains_per_region=4)
    models=[]
    for gate in gates:
        m=AgentSPlus.from_data(data['model'])
        m.base.mode_logits=[[float(gate)] for _ in m.term_ids]
        models.append(m)
    all_rows=[]
    for seed in [11,23,37]:
        train=sample_tasks(f'stability:{seed}',500,split['training'])
        rows=scores(models,train,seed=seed,learning=True,**opts)
        batch=models+[adapted(m,r) for m,r in zip(models,rows)]
        real,fake=[[r['successes']/len(tasks) for r in scores(batch,tasks,seed=4321,learning=False,view_trace=True,
                    _continue_state=True,presented_goals=stim,**opts)] for stim in (None,decoys)]
        for i,row in enumerate(rows):
            item=dict(seed=seed,gate=gates[i],expectations=row['tested'],corrections=row['cover_updates'],
                final_input=row['_cover_state']['permutation'].index(bit),before=real[i],after=real[i+len(models)],
                decoy=fake[i+len(models)])
            print(seed,gates[i],item['expectations'],item['final_input'],*[round(item[k]*100,2) for k in ('before','after','decoy')],flush=True)
            all_rows.append(item)
    (path/'activation-stability.json').write_text(json.dumps(all_rows,indent=2))

if __name__=='__main__':
    main()
