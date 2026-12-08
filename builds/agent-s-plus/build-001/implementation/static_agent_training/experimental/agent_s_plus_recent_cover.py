"""Optional exponentially weighted covering evidence; baseline S+ unchanged.
Discounting is automatic, independent of task success or environmental labels.
Episode-clock approximation: discount once per fixed-size interaction batch.
"""
import math
from .agent_s_plus import AgentSPlus,evaluate,retained

def discount(model,episodes,half_life):
 if not math.isfinite(half_life) or half_life<=0 or type(episodes)is not int or episodes<0:raise ValueError('Positive finite half-life and nonnegative episode count required')
 d=model.to_data();factor=2**(-episodes/half_life);d['evidence']=[[v*factor for v in row] for row in model.evidence]
 # Native count normalizes the assignment objective and breaks ties; does not
 # multiply evidence. Rounded effective count keeps normalization well scaled.
 d['evidence_count']=max(1,round(model.evidence_count*factor)) if model.evidence_count else 0
 return AgentSPlus.from_data(d)

def learn_batch(model,tasks,*,seed,environment='original',half_life=1000):
 tasks=tuple(tasks);prior=discount(model,len(tasks),half_life)
 result=evaluate(prior,tasks,seed=seed,environment=environment,learning='global',return_state=True)
 return retained(result),result


def learn_episodes(model,tasks,*,episode_seeds,environment='original',half_life=1000):
 """Discount at each episode boundary; native covering still solves per feedback round.
 Explicit episode seeds make discount schedules comparable without RNG-chunk confounds.
 """
 tasks=tuple(tasks);episode_seeds=tuple(episode_seeds)
 if len(tasks)!=len(episode_seeds):raise ValueError('One replay seed per episode required')
 rows=[]
 for task,seed in zip(tasks,episode_seeds):
  model,result=learn_batch(model,[task],seed=seed,environment=environment,half_life=half_life);rows.append(result)
 return model,rows
