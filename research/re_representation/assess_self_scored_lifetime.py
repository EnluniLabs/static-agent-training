"""Lifetime test of self-scored S+ champion; original-left only, no evolution."""
import json,random,argparse
from pathlib import Path
from static_agent_training.experimental.agent_s_plus import AgentSPlus,evaluate,retained
from static_agent_training.experimental.agent_s_frozen_gpu import FrozenBatch
from static_agent_training.experimental.agent_s_experiment import grid,sample
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experimental.agent_s_plus_self_score import fitness_components
from static_agent_training.evolution import partitions
from static_agent_training.experiment import write_json

def run(source,out):
 source=Path(source);out=Path(out);out.mkdir(parents=True,exist_ok=True);payload=source.read_bytes();pop=read_z_artifact(source);row=pop['members'][0];model=AgentSPlus.from_data(row['individual']);initial=model.to_data();split=partitions(11,include_zero=True,environment='original');full=grid(tuple(range(-20,21)),'left');held=grid(tuple(split['assessment']),'left')
 config=dict(source=str(source),generation=row['generation'],candidate='current combined-fitness champion',environment='original',direction='left',episodes=100000,learning='global',cover_objective='positive-support',evolution=False,adaptation_tasks='training goals only',evaluation='frozen matched per-task seeds; five replay seeds; independent of adaptation',evidence_decay=False,base_parameters_frozen=True,backend='native CPU',adaptation_seed=11)
 write_json(out/'config.json',config);write_json(out/'original-candidate.json.gz',initial)
 def assess(m,tasks):
  total={};evaluator=FrozenBatch([m],backend='cpu')
  for seed in range(81001,81006):
   jobs=[(0,t,f'self-LL-assess:{seed}:{i}') for i,t in enumerate(tasks)];result=evaluator.evaluate(jobs,self_score=True)
   for r in result['rows']:
    for k,v in r.items():total[k]=total.get(k,0)+v
  total['episodes']=5*len(tasks);metrics=fitness_components(total,.5);metrics.update(episodes=total['episodes'],tested_expectations=total['tested'],exact_correct_predictions=total['correct'],exact_prediction_accuracy=total['correct']/max(1,total['tested']),nll_per_bit=total['prediction_nll_sum']/max(1,24*total['tested']),actions_per_episode=total['actions']/total['episodes']);return metrics
 history=[]
 def measure(done):
  result=dict(adaptation_episodes=done,held_out=assess(model,held),full_grid=assess(model,full),permutation=model.permutation,evidence_count=model.evidence_count);history.append(result);write_json(out/'measurements.json',history);print('MEASURE',result,flush=True)
 measure(0);tasks=sample('self-scored-LL:11:train',100000,split['training'],'left',1,40);done=0
 for stop in [100,500,1000,3000,10000,30000,100000]:
  while done<stop:
   end=min(done+1000,stop);result=evaluate(model,tasks[done:end],seed=f'self-scored-LL:11:{done}',learning='global',environment='original',return_state=True);model=retained(result);done=end;write_json(out/'status.json',dict(status='running',episodes=done,target=100000));write_json(out/'checkpoint.json.gz',dict(candidate=model.to_data(),episodes=done))
  measure(stop)
 write_json(out/'adapted-candidate.json.gz',model.to_data());assert model.base.to_data()==AgentSPlus.from_data(initial).base.to_data() and source.read_bytes()==payload
 write_json(out/'summary.json',dict(status='completed',measurements=history,source_unchanged=True,base_unchanged=True));print('COMPLETED',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('out');a=p.parse_args();run(a.source,a.out)
