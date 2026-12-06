"""Isolate evidence-discount batching, not already-online native cover fitting."""
import argparse,random,json
from pathlib import Path
from static_agent_training.experimental.agent_s_plus import AgentSPlus,evaluate,retained
from static_agent_training.experimental.agent_s_plus_recent_cover import discount
from static_agent_training.experimental.agent_s_plus_environment import RewiredNumberLine
from static_agent_training.experimental.agent_s_experiment import grid
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experiment import write_json

def run(source,output):
 out=Path(output);out.mkdir(parents=True,exist_ok=True);source=Path(source);payload=source.read_bytes();initial=AgentSPlus.from_data(read_z_artifact(source));base=initial.base.to_data();tasks=grid(tuple(range(-20,21)),'left');env=RewiredNumberLine.create();rng=random.Random(11);sequence=rng.choices(tasks,k=9000);cache={};results=[]
 cfg=dict(source=str(source),seed=11,half_life_episodes=100,discount_intervals=[100,1],sequence=['original','rewired','original'],episodes_per_phase=3000,episode_replay_seeds='timing:11:<global episode index>',native_update='already every feedback round, simultaneous chains aggregate before solve',new_mechanisms=False,checkpoints=[0,1,5,10,25,50,100,250,500,1000,3000])
 write_json(out/'config.json',cfg)
 def assess(m,world):
  key=(tuple(m.permutation),world)
  if key not in cache:
   rs=[evaluate(m,tasks,seed=s,environment='original' if world=='original' else env,learning='off') for s in range(81001,81006)];cache[key]=sum(x['successes'] for x in rs)/4100
  return cache[key]
 for interval in [100,1]:
  m=AgentSPlus.from_data(initial.to_data());history=[]
  for phase,name in enumerate(cfg['sequence']):
   tests=feedback=updates=0;world='original' if name=='original' else env
   for step in range(3001):
    if step:
     i=phase*3000+step-1
     if i%interval==0:m=discount(m,interval,100)
     result=evaluate(m,[sequence[i]],seed=f'timing:11:{i}',environment=world,learning='global',trace=True,return_state=True);m=retained(result);tests+=result['tested'];updates+=result['cover_updates'];feedback+=len(set((t['episode'],t['round']) for t in result['trace'] if t['observation'] is not None))
    if step in cfg['checkpoints']:
     row=dict(discount_interval=interval,phase=phase,environment=name,episodes_since_switch=step,tested_expectations=tests,distinct_test_feedback_rounds=feedback,cover_solves=updates,success=assess(m,name),identity_matches=sum(j==v for j,v in enumerate(m.permutation)));history.append(row);results.append(row);write_json(out/'results.json',results);print(row,flush=True)
   write_json(out/f'checkpoint-interval{interval}.json.gz',dict(candidate=m.to_data(),phase=phase,history=history))
  assert m.base.to_data()==base
 assert source.read_bytes()==payload
 write_json(out/'summary.json',dict(status='completed',results=results,source_unchanged=True))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True);a=p.parse_args();run(a.source,a.output)
