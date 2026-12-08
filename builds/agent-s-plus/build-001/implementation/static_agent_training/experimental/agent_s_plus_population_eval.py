"""Population evaluation for frozen evolutionary fitness, explicit versioned seeds."""
import time
PROTOCOL='independent-episodes-v1'
def scores(models,tasks,*,seed,backend,round_limit=64,chunk_agents=128,self_score=False):
 tasks=tuple(tasks);episode_seeds=tuple(f'{seed}:episode:{i}' for i in range(len(tasks)));result=[]
 for start in range(0,len(models),chunk_agents):
  chunk=models[start:start+chunk_agents]
  if backend=='gpu':
   from .agent_s_frozen_resident import ResidentFrozen
   rows=ResidentFrozen(chunk,round_limit=round_limit).evaluate_population(tasks,episode_seeds=episode_seeds,self_score=self_score)['rows']
  elif backend=='cpu-batch':
   if any(getattr(m,'schema','')=='crt-agent-j-free-links-v1' for m in chunk):
    from .agent_j import evaluate as evaluate_j
    for m in chunk:
     total={}
     for task,episode_seed in zip(tasks,episode_seeds):
      value=evaluate_j(m,[task],seed=episode_seed,learning='off',round_limit=round_limit)
      for k,v in value.items():
       if isinstance(v,(int,float)):total[k]=total.get(k,0)+v
     result.append(total)
    continue
   from .agent_s_frozen_gpu import FrozenBatch
   jobs=[(i,task,episode_seeds[e]) for i in range(len(chunk)) for e,task in enumerate(tasks)];value=FrozenBatch(chunk,backend='cpu').evaluate(jobs,round_limit=round_limit,self_score=self_score)['rows'];rows=[]
   for i in range(len(chunk)):
    group=value[i*len(tasks):(i+1)*len(tasks)];row={k:sum(x[k] for x in group) for k in group[0]};row['episodes']=len(tasks);rows.append(row)
  else:raise ValueError('Unsupported population backend')
  result.extend(rows)
 return result
