"""Original Agent S, original number line, right-only empirical lifetime learning."""
import argparse,hashlib,json,os,time
from pathlib import Path
from .agent_s import AgentS,evaluate
from .agent_s_experiment import sample
from .agent_z_experiment import read_z_artifact
from ..evolution import partitions
from ..experiment import write_json

def retained(model,result):
 data=model.to_data();data.update(embedding=result['embedding'],expectations=result['expectations']);return AgentS.from_data(data)
def immutable_parameters(model):return {k:v for k,v in model.to_data().items() if k not in ('embedding','expectations')}

def run(directory,episodes=30000,chunk=1000,assessment_episodes=2000,rate=.05,environment='original',direction='right'):
 if environment not in ('original','rewired') or direction not in ('left','right'):raise ValueError('Choose explicit original/rewired environment and left/right adaptation tasks')
 directory=Path(directory).resolve();source=directory/'source-population.json.gz';payload=source.read_bytes();population=read_z_artifact(source);rows=population['members'];manifest=json.loads((directory/'manifest.json').read_text())
 if population.get('schema_version')!='crt-agent-s-population-v1' or not rows:raise ValueError('Expected original Agent S candidates')
 spec=None
 if environment=='rewired':
  from .agent_s_plus_environment import RewiredNumberLine
  spec=RewiredNumberLine.from_data(json.loads((directory/'environment.json').read_text()))
 def interact(model,tasks,*,seed,learning='off',return_weights=False,rate=rate):
  if environment=='original':return evaluate(model,tasks,seed=seed,learning=learning,rate=rate,return_weights=return_weights)
  # Native local S semantics plus an external sensor adapter. No global fitting.
  from .agent_s_plus import AgentSPlus,evaluate as adapter_evaluate
  result=adapter_evaluate(AgentSPlus(model),tasks,seed=seed,learning='local' if learning=='empirical' else 'off',rate=rate,environment=spec,return_state=return_weights)
  if return_weights:
   state=result.pop('state');result['embedding']=state['embedding'];result['expectations']=state['expectations']
  assert result['cover_updates']==0 and result['evidence_count']==0,'Global re-representation must remain disabled for original S'
  return result
 config=dict(protocol='agent-s-directional-lifetime-v2',model='agent-s',adaptation_environment=environment,source_sha256=hashlib.sha256(payload).hexdigest(),source_generation=manifest['generations'],source_run=manifest['source_run'],candidates=len(rows),direction=direction,environment_sha256=spec.fingerprint if spec else None,learning='empirical',rate=rate,evolution=False,selection=False,episodes_per_candidate=episodes,chunk=chunk,assessment_episodes_per_direction=assessment_episodes,backend='native CPU',frozen_evaluation=True,seed_protocol='matched to original-environment S+ right-lifetime experiment')
 if (directory/'config.json').exists() and json.loads((directory/'config.json').read_text())!=config:raise ValueError('Configuration changed')
 write_json(directory/'config.json',config);split=partitions(7,include_zero=True,environment='original')
 tasks=sample('splus-right-lifetime:adapt:7',episodes,split['training'],direction,1,40)
 probes={side:sample(f'splus-right-lifetime:held:{side}:7',assessment_episodes,split['assessment'],side,1,40) for side in ['left','right']}
 started=time.monotonic();completed=[];adapted_rows=[]
 def status(state,index,done):write_json(directory/'status.json',dict(status=state,pid=os.getpid(),candidate=index+1,candidates=len(rows),completed_candidates=len(completed),current_adaptation_episodes=done,target_episodes_per_candidate=episodes,elapsed_seconds=time.monotonic()-started))
 def assess(model):
  result={}
  for side,probe in probes.items():
   r=interact(model,probe,seed=f'splus-right-lifetime:frozen:{side}:7',learning='off')
   result[side]=dict(success=r['successes']/len(probe),episodes=len(probe),actions_per_episode=r['actions']/len(probe),prediction_accuracy=r['correct']/r['tested'] if r['tested'] else None)
  return result
 for index,row in enumerate(rows):
  folder=directory/f'candidate-{index+1:02d}';folder.mkdir(exist_ok=True);status('running',index,0);model=AgentS.from_data(row['individual']);fixed=immutable_parameters(model);done=0;history=[]
  if (folder/'after.json').exists():
   before=json.loads((folder/'before.json').read_text());after=json.loads((folder/'after.json').read_text());model=AgentS.from_data(read_z_artifact(folder/'adapted-candidate.json.gz'))
  else:
   if (folder/'before.json').exists():before=json.loads((folder/'before.json').read_text())
   else:before=assess(model);write_json(folder/'before.json',before)
   if (folder/'checkpoint.json.gz').exists():
    checkpoint=read_z_artifact(folder/'checkpoint.json.gz');model=AgentS.from_data(checkpoint['candidate']);done=checkpoint['episodes'];history=checkpoint['history']
   while done<episodes:
    start=done;stop=min(done+chunk,episodes);r=interact(model,tasks[start:stop],seed=f'splus-right-lifetime:adapt:{start}:7',learning='empirical',rate=rate,return_weights=True);model=retained(model,r);done=stop
    history.append(dict(episodes=done,episode_success=r['successes']/(stop-start),tested=r['tested'],correct=r['correct'],input_corrections=r['input_corrections']))
    write_json(folder/'checkpoint.json.gz',dict(episodes=done,candidate=model.to_data(),history=history));write_json(folder/'history.json',history);status('running',index,done)
   write_json(folder/'adapted-candidate.json.gz',model.to_data());after=assess(model);write_json(folder/'after.json',after)
  assert immutable_parameters(model)==fixed,'Structural or motor parameters changed'
  record=dict(index=index+1,generation=row.get('generation'),before=before,after=after);completed.append(record);adapted_rows.append(dict(row,individual=model.to_data(),source_candidate_index=index+1,adaptation_episodes=episodes))
  write_json(directory/'results.json',completed);write_json(directory/'adapted-population.json.gz',dict(schema_version='crt-agent-s-population-v1',name=directory.name,config=population['config'],source_type='lifetime-adapted',members=adapted_rows))
  print('CANDIDATE',index+1,environment+' right',before['right']['success'],'->',after['right']['success'],environment+' left',before['left']['success'],'->',after['left']['success'],flush=True)
 assert source.read_bytes()==payload,'Original candidates changed'
 summary={side:{phase:sum(r[phase][side]['success'] for r in completed)/len(completed) for phase in ['before','after']} for side in ['left','right']};write_json(directory/'summary.json',summary)
 lines=[f'# Original Agent S: {direction}-only lifetime learning','',f'{len(rows)} saved original Agent S candidates, {episodes:,} adaptation episodes each, original number line only. Native CPU, empirical input/output corrections at rate {rate}, no evolution or selection. Frozen left/right tests use {assessment_episodes:,} held-out episodes per direction.','', '| Direction | Mean before | Mean after |','|---|---:|---:|']
 for side,r in summary.items():lines.append(f"| {side} | {r['before']:.2%} | {r['after']:.2%} |")
 lines+=['',f'Adaptation uses {direction}-only tasks in the {environment} environment; both reported test directions use that same environment with lifetime learning off. Original S candidates come from the saved generation-1000 top-19 export. These candidates share evolutionary ancestry.','', 'Only input and expectation-output embeddings are lifetime-adjustable. Lambda ASTs, reduction settings, gates and physical action distributions remain unchanged. The original candidate files are retained without modification.']
 (directory/'REPORT.md').write_text('\n'.join(lines)+'\n');status('completed',len(rows)-1,episodes)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',required=True,type=Path);p.add_argument('--environment',choices=('original','rewired'),default='original');p.add_argument('--direction',choices=('left','right'),default='right');a=p.parse_args();run(a.directory,environment=a.environment,direction=a.direction)
if __name__=='__main__':main()
