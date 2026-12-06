"""Repeated-switch native S+ diagnostic; no oracle reset or environment-label gate."""
import argparse,json,random
from pathlib import Path
from static_agent_training.experimental.agent_s_plus import AgentSPlus,evaluate,retained
from static_agent_training.experimental.agent_s_plus_recent_cover import learn_batch
from static_agent_training.experimental.agent_s_plus_environment import RewiredNumberLine
from static_agent_training.experimental.agent_s_experiment import grid
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experiment import write_json

def run(source,output):
 out=Path(output);out.mkdir(parents=True,exist_ok=True);source=Path(source);payload=source.read_bytes();initial=AgentSPlus.from_data(read_z_artifact(source));base=initial.base.to_data();tasks=grid(tuple(range(-20,21)),'left');env=RewiredNumberLine.create();eval_seeds=list(range(81001,81006));cache={};results=[]
 cfg=dict(source=str(source),seeds=[11,23,37],half_lives=[None,100,1000],batch=100,phase_episodes=10000,switch_sequence=['original','rewired','original','rewired','original'],stationary_sequence=['original']*5,learner_knows_switches=False,reset_at_switch=False,goal_scores_used_for_learning=False,backend='native CPU',reference='empirically grounded original-world decoder; base frozen')
 write_json(out/'config.json',cfg)
 def assess(m,world):
  key=(tuple(m.permutation),world)
  if key not in cache:
   rows=[evaluate(m,tasks,seed=s,learning='off',environment='original' if world=='original' else env) for s in eval_seeds];cache[key]=sum(x['successes'] for x in rows)/4100
  return cache[key]
 for schedule in ['switch','stationary']:
  names=cfg['switch_sequence'] if schedule=='switch' else cfg['stationary_sequence']
  for seed in cfg['seeds']:
   seq=random.Random(f'autonomous:{seed}:tasks').choices(tasks,k=50000)
   for half_life in cfg['half_lives']:
    directory=out/f'{schedule}-seed{seed}-h{half_life}';directory.mkdir(exist_ok=True);m=AgentSPlus.from_data(initial.to_data());history=[]
    for phase,name in enumerate(names):
     world='original' if name=='original' else env
     # Measurements do not enter learner; only world interface supplies signals.
     for step in range(0,10001,100):
      if step:
       start=phase*10000+step-100;batch=seq[start:start+100];replay=f'autonomous:{seed}:replay:{start}'
       if half_life is None:m=retained(evaluate(m,batch,seed=replay,learning='global',environment=world,return_state=True))
       else:m,_=learn_batch(m,batch,seed=replay,environment=world,half_life=half_life)
      if step in [0,100,500,1000,3000,5000,10000]:
       expected=list(range(24)) if name=='original' else list(env.permutation);row=dict(schedule=schedule,seed=seed,half_life=half_life,phase=phase,environment=name,phase_episodes=step,total_episodes=phase*10000+step,original=assess(m,'original'),rewired=assess(m,'rewired'),exact_mapping=m.permutation==expected,mapping_matches=sum(a==b for a,b in zip(m.permutation,expected)));history.append(row);results.append(row)
     write_json(directory/'history.json',history);write_json(directory/'checkpoint.json.gz',dict(candidate=m.to_data(),phase=phase));write_json(out/'results.json',results);print(schedule,seed,half_life,phase,history[-1],flush=True)
    assert m.base.to_data()==base
 assert source.read_bytes()==payload
 write_json(out/'summary.json',dict(status='completed',source_unchanged=True,rows=results,baseline=assess(initial,'original')))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True);a=p.parse_args();run(a.source,a.output)
