"""Frozen live-champion audit of bridge routing, budget use and executed bank actions."""
from pathlib import Path
import json,collections,argparse
from itertools import groupby
from static_agent_training.experimental.agent_s_bridge import AgentSBridge,evaluate
from static_agent_training.experimental.agent_s_bridge_experiment import grid
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experiment import write_json

def audit(model,tasks,side):
 sums=collections.Counter();banks=[collections.Counter(),collections.Counter()];episodes=0;episode_summary=[]
 for replay in [1,2,3]:
  for start in range(0,len(tasks),82):
   batch=tasks[start:start+82];result=evaluate(model,batch,seed=f'bank-audit:{replay}:{start}',learning='off',trace=True);episodes+=len(batch);sums['successes']+=result['successes'];sums['physical_actions']+=result['actions'];sums['rounds']+=result['rounds']
   for ep,events in groupby(result['trace'],key=lambda t:t['episode']):
    position,goal=batch[ep];remaining=12;epactions=[0.,0.];eproutes=[0,0];first_bank=None
    for _,events_round in groupby(events,key=lambda t:t['round']):
     events_round=list(events_round);live=set();codes=collections.defaultdict(list)
     for t in events_round:
      if t['kind']=='internal':
       if t['target'] is not None:
        b,q=t['target'];sums['controller_emissions']+=1
        if b<2:banks[b]['direct_routes']+=1;eproutes[b]+=1
        else:sums['internal_controller_routes']+=1
       sums['controller_beta_steps']+=t['beta_steps'];continue
      b=t['bank'];live.add(b);banks[b]['attempts']+=1;banks[b]['beta_steps']+=t['beta_steps'];banks[b]['pooled_extra_arrivals']+=max(0,t['pooled_chains']-1);banks[b]['fail_'+t['status']]+=t['status']!='NORMAL'
      if t['status']=='NORMAL':
       banks[b]['normal_emissions']+=1;banks[b]['same_pair_successor']+=t['next_pair']==t['pair']
       if t['mode']=='action':
        code=int(t['signal'],16)&255;codes[code].append(b);banks[b]['action_emissions']+=1
       else:banks[b]['expectation_emissions']+=1;banks[b]['feedback_recipients']+=t['observation'] is not None
     sums['both_banks_rounds']+=len(live)==2;sums['left_only_rounds']+=live=={0};sums['right_only_rounds']+=live=={1};sums['no_bank_rounds']+=not live
     for b in live:banks[b]['live_rounds']+=1
     # Native world aggregates by wire code and stops at goal/12 actions.
     # Identical-code cross-bank origins are unidentifiable; split executed credit.
     for code,origins in sorted(codes.items()):
      done=0
      for _ in origins:
       if remaining==0 or position==goal:break
       move=model.world().actions[bytes([code])];position=max(-20,min(20,position+move));remaining-=1;done+=1
      for b in origins:banks[b]['executed_actions_fractional']+=done/len(origins);epactions[b]+=done/len(origins)
      if done and first_bank is None:first_bank='shared' if len(set(origins))>1 else origins[0]
     if events_round:assert all(t['position']==position and t['actions']==12-remaining for t in events_round),'Physical replay mismatch'
    episode_summary.append(dict(side=side,success=position==goal,actions=epactions,routes=eproutes,first_bank=first_bank));sums['episodes_with_both_banks_acting']+=all(x>0 for x in epactions);sums['episodes_no_actions']+=sum(epactions)==0
 return dict(side=side,episodes=episodes,success=sums['successes']/episodes,sums=dict(sums),banks=[dict(x) for x in banks],episode_summary=episode_summary)

def run(root,out):
 root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True);results={}
 for seed in [11,23,37]:
  pop=read_z_artifact(root/f'seed-{seed}/bridge/best-population.json.gz');record=pop['members'][0];model=AgentSBridge.from_data(record['individual']);write_json(out/f'seed{seed}-source.json.gz',model.to_data());value=dict(seed=seed,generation=record['generation'],parents=model.parent_ids,parent_pairs=[len(p.ids) for p in model.parents],bridge_pairs=len(model.ids),directions={})
  for side in ['left','right']:
   value['directions'][side]=audit(model,grid(tuple(range(-20,21)),side),side);write_json(out/f'seed{seed}-{side}.json',value['directions'][side]);print(seed,side,value['directions'][side]['success'],value['directions'][side]['banks'],flush=True)
  results[str(seed)]=value;write_json(out/'results.json',results)
 write_json(out/'summary.json',dict(status='completed',results=results,notes='snapshots differ in generation; one bridge lineage per seed; no live weights changed; identical action-code origins receive fractional credit'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('output');a=p.parse_args();run(a.root,a.output)
