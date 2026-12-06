"""Frozen S+ original/rewired assessment, with optional explicit adaptation."""
import argparse,hashlib,json,random
from pathlib import Path
from .agent_s_plus import AgentSPlus,evaluate,retained
from .agent_s_plus_environment import RewiredNumberLine
from .agent_s_experiment import grid,sample
from .agent_z_experiment import read_z_artifact
from ..evolution import partitions
from ..experiment import write_json

def run(source_run,output,environment_config,*,learning='off',adaptation_episodes=0,replays=5,seed=7,direction=None):
 source_run=Path(source_run).resolve();output=Path(output).resolve();report=json.loads((source_run/'report.json').read_text())
 if report.get('status')!='completed':raise ValueError('Training must finish before assessing its final candidate')
 if learning not in ('off','local','global') or type(adaptation_episodes)is not int or adaptation_episodes<0 or type(replays)is not int or replays<1:raise ValueError('Invalid assessment settings')
 if (learning=='off')!=(adaptation_episodes==0):raise ValueError('Off uses zero adaptation episodes; local/global require an explicit positive budget')
 if output==source_run or output.is_relative_to(source_run):raise ValueError('Save assessments separately from training')
 if (output/'config.json').exists():raise ValueError('Choose a fresh assessment output directory')
 source=source_run/'result.json.gz';payload=source.read_bytes();raw=read_z_artifact(source);model=AgentSPlus.from_data(raw['champion']);initial=model.to_data();spec=RewiredNumberLine.from_data(json.loads(Path(environment_config).read_text()));direction=direction or report['config'].get('direction','mixed')
 if direction not in ('mixed','left','right'):raise ValueError('Invalid task direction')
 output.mkdir(parents=True,exist_ok=True)
 config=dict(source_run=str(source_run),source_generation=raw['history'][-1]['generation'],source_sha256=hashlib.sha256(payload).hexdigest(),environment=spec.to_data(),environment_sha256=spec.fingerprint,learning=learning,cover_objective='positive-support' if learning=='global' else None,adaptation_episodes=adaptation_episodes,replays=replays,seed=seed,direction=direction,backend='native CPU',evaluation_learning='off')
 write_json(output/'config.json',config);split=partitions(seed,include_zero=True,environment='original')
 task_sets={'held_out_goals':grid(tuple(split['assessment']),direction),'full_grid':grid(tuple(range(-20,21)),direction)}
 def assess(candidate,environment):
  result={}
  for name,tasks in task_sets.items():
   rows=[evaluate(candidate,tasks,seed=f'rewired-assessment:{seed}:{i}',learning='off',environment=environment) for i in range(replays)];episodes=len(tasks)*replays
   result[name]=dict(episodes=episodes,successes=sum(r['successes'] for r in rows),success=sum(r['successes'] for r in rows)/episodes,actions_per_episode=sum(r['actions'] for r in rows)/episodes,tested=sum(r['tested'] for r in rows),correct=sum(r['correct'] for r in rows))
  return result
 result={'original_before':assess(model,'original'),'rewired_before':assess(model,spec)};write_json(output/'results.json',result)
 if adaptation_episodes:
  tasks=sample(f'rewired-adaptation:{seed}',adaptation_episodes,split['training'],direction,1,40);history=[]
  for start in range(0,len(tasks),1000):
   batch=tasks[start:start+1000];row=evaluate(model,batch,seed=f'rewired-adaptation:{seed}:{start}',learning=learning,environment=spec,return_state=True);model=retained(row);history.append(dict(episodes=start+len(batch),success=row['successes']/len(batch),tested=row['tested'],cover_updates=row['cover_updates']))
   write_json(output/'adaptation-history.json',history);write_json(output/'adaptation-checkpoint.json.gz',model.to_data())
  result.update(rewired_after=assess(model,spec),original_active_cover_after=assess(model,'original'),original_restored_cover_after=assess(model.reset_covering(),'original'))
  write_json(output/'adapted-candidate.json.gz',model.to_data())
 assert source.read_bytes()==payload,'Source candidate file changed'
 if learning=='off':assert model.to_data()==initial,'Frozen assessment changed the candidate'
 write_json(output/'results.json',result)
 lines=['# Agent S+ rewired number-line assessment','','Both assessments use native CPU, identical physical tasks and replay seeds, and lifetime learning off during testing.','', '| Assessment | Held-out goals | Full grid |','|---|---:|---:|']
 for label,values in result.items():lines.append(f"| {label} | {values['held_out_goals']['success']:.2%} | {values['full_grid']['success']:.2%} |")
 lines+=['','The training candidate remains unchanged. The external environment genuinely recodes position, displacement and local-neighbor bits. The map is not supplied as a learned agent covering. A lower frozen score measures sensitivity to this representation; any recovery requires a separately requested adaptation budget.']
 (output/'REPORT.md').write_text('\n'.join(lines)+'\n');return result

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-run',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--environment-config',type=Path,default=Path('research/re_representation/environments/number-line-rewired-v1.json'));p.add_argument('--learning',choices=('off','local','global'),default='off');p.add_argument('--adaptation-episodes',type=int,default=0);p.add_argument('--replays',type=int,default=5);p.add_argument('--seed',type=int,default=7);p.add_argument('--direction',choices=('mixed','left','right'));a=p.parse_args();print(json.dumps(run(a.source_run,a.output,a.environment_config,learning=a.learning,adaptation_episodes=a.adaptation_episodes,replays=a.replays,seed=a.seed,direction=a.direction),indent=2))
if __name__=='__main__':main()
