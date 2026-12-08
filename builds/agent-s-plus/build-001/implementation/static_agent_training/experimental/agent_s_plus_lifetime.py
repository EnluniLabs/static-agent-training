"""Adapt every captured S+ candidate independently; no evolution or selection."""
import argparse,hashlib,json,os,time
from pathlib import Path
from .agent_s_plus import AgentSPlus,evaluate,retained
from .agent_s_plus_environment import RewiredNumberLine
from .agent_s_experiment import sample
from .agent_z_experiment import read_z_artifact
from ..evolution import partitions
from ..experiment import write_json

def run(directory,episodes=30000,chunk=1000,assessment_episodes=2000,environment='original'):
 if environment not in ('original','rewired'):raise ValueError('Choose original or rewired adaptation environment')
 directory=Path(directory).resolve();source=directory/'source-population.json.gz';payload=source.read_bytes();population=read_z_artifact(source);manifest=json.loads((directory/'manifest.json').read_text());spec=RewiredNumberLine.from_data(json.loads((directory/'environment.json').read_text()));rows=population['members'];split=partitions(7,include_zero=True,environment='original')
 if population.get('schema_version')!='crt-agent-s-plus-population-v1' or not rows:raise ValueError('Expected nonempty S+ candidates')
 config=dict(protocol='splus-right-lifetime-v3',cover_objective='positive-support',adaptation_environment=environment,source_sha256=hashlib.sha256(payload).hexdigest(),source_generation=manifest['generations'],candidates=len(rows),direction='right',learning='global',evolution=False,selection=False,episodes_per_candidate=episodes,chunk=chunk,assessment_episodes_per_direction_environment=assessment_episodes,environment_sha256=spec.fingerprint,backend='native CPU',source_run=manifest['source_run'],frozen_evaluation=True)
 if (directory/'config.json').exists() and json.loads((directory/'config.json').read_text())!=config:raise ValueError('Configuration changed')
 write_json(directory/'config.json',config)
 tasks=sample('splus-right-lifetime:adapt:7',episodes,split['training'],'right',1,40)
 probes={direction:sample(f'splus-right-lifetime:held:{direction}:7',assessment_episodes,split['assessment'],direction,1,40) for direction in ['left','right']}
 started=time.monotonic();completed=[];adapted_rows=[]
 def status(state,index,done):write_json(directory/'status.json',dict(status=state,pid=os.getpid(),candidate=index+1,candidates=len(rows),completed_candidates=len(completed),current_adaptation_episodes=done,target_episodes_per_candidate=episodes,elapsed_seconds=time.monotonic()-started))
 def assess(model):
  result={}
  for name,environment in [('original','original'),('rewired',spec)]:
   scores={}
   for direction,probe in probes.items():
    r=evaluate(model,probe,seed=f'splus-right-lifetime:frozen:{direction}:7',learning='off',environment=environment)
    scores[direction]=dict(success=r['successes']/len(probe),episodes=len(probe),actions_per_episode=r['actions']/len(probe))
   result[name]=scores
  return result
 for index,row in enumerate(rows):
  folder=directory/f'candidate-{index+1:02d}';folder.mkdir(exist_ok=True);status('running',index,0);model=AgentSPlus.from_data(row['individual']);original=model.base.to_data();done=0;history=[]
  if (folder/'after.json').exists():
   before=json.loads((folder/'before.json').read_text());after=json.loads((folder/'after.json').read_text());model=AgentSPlus.from_data(read_z_artifact(folder/'adapted-candidate.json.gz'))
  else:
   if (folder/'before.json').exists():before=json.loads((folder/'before.json').read_text())
   else:before=assess(model);write_json(folder/'before.json',before)
   if (folder/'checkpoint.json.gz').exists():
    checkpoint=read_z_artifact(folder/'checkpoint.json.gz');model=AgentSPlus.from_data(checkpoint['candidate']);done=checkpoint['episodes'];history=checkpoint['history']
   while done<episodes:
    stop=min(done+chunk,episodes);result=evaluate(model,tasks[done:stop],seed=f'splus-right-lifetime:adapt:{done}:7',learning='global',environment=spec if environment=='rewired' else 'original',return_state=True);model=retained(result);done=stop
    history.append(dict(episodes=done,episode_success=result['successes']/(stop-history[-1]['episodes'] if history else stop),tested=result['tested'],cover_updates=result['cover_updates'],evidence_count=result['evidence_count']))
    write_json(folder/'checkpoint.json.gz',dict(episodes=done,candidate=model.to_data(),history=history));write_json(folder/'history.json',history);status('running',index,done)
   assert model.base.to_data()==original,'Global learning changed source structure or parameters'
   write_json(folder/'adapted-candidate.json.gz',model.to_data());after=assess(model);write_json(folder/'after.json',after)
  record=dict(index=index+1,generation=row.get('generation'),before=before,after=after);completed.append(record);newrow=dict(row,individual=model.to_data(),source_candidate_index=index+1,adaptation_episodes=episodes);adapted_rows.append(newrow)
  write_json(directory/'results.json',completed);write_json(directory/'adapted-population.json.gz',dict(schema_version='crt-agent-s-plus-population-v1',name=directory.name,config=population['config'],source_type='lifetime-adapted',members=adapted_rows))
  print('CANDIDATE',index+1,environment+' right',before[environment]['right']['success'],'->',after[environment]['right']['success'],'original left',before['original']['left']['success'],'->',after['original']['left']['success'],flush=True)
 assert source.read_bytes()==payload,'Captured source candidates changed'
 summary={}
 for env in ['original','rewired']:
  summary[env]={direction:{phase:sum(r[phase][env][direction]['success'] for r in completed)/len(completed) for phase in ['before','after']} for direction in ['left','right']}
 write_json(directory/'summary.json',summary);lines=['# S+ right-only lifetime learning','',f'All {len(rows)} captured candidates adapted independently on {episodes:,} right-only episodes in the {environment} number line. Native CPU; no evolution, mutation, or candidate selection. Source candidates and original coverings preserved. Frozen tests use 2,000 held-out episodes per direction and environment.','','| Environment | Direction | Mean before | Mean after |','|---|---|---:|---:|']
 for env in summary:
  for direction,value in summary[env].items():lines.append(f"| {env} | {direction} | {value['before']:.2%} | {value['after']:.2%} |")
 lines+=['','These candidates share evolutionary ancestry. The transfer direction is right even though their original training was left-only. Global learning changes the two sensory embedding mappings through a common permutation; physical action heads, gates, and lambda structure are fixed. Original-environment results above use the adapted cover actively; the original cover remains recoverable by explicit reset.']
 (directory/'REPORT.md').write_text('\n'.join(lines)+'\n');status('completed',len(rows)-1,episodes)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',required=True,type=Path);p.add_argument('--environment',choices=('original','rewired'),default='original');a=p.parse_args();run(a.directory,environment=a.environment)
if __name__=='__main__':main()
