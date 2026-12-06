"""Seeded right-only online assessment; global lifetime state persists across episodes."""
import argparse,hashlib,json,os,random,time
from pathlib import Path
from .agent_s_plus import AgentSPlus,evaluate,retained
from .agent_s_experiment import grid
from .agent_z_experiment import read_z_artifact
from ..experiment import write_json

def run(source_run,output,episodes=100000,chunk=1000,seed=7):
 source_run=Path(source_run).resolve();output=Path(output).resolve()
 if json.loads((source_run/'report.json').read_text()).get('status')!='completed':raise ValueError('Use a completed training run')
 if output==source_run or output.is_relative_to(source_run):raise ValueError('Assessment must be separate from training')
 source=source_run/'result.json.gz';payload=source.read_bytes();raw=read_z_artifact(source);model=AgentSPlus.from_data(raw['champion']);base=model.base.to_data();output.mkdir(parents=True,exist_ok=True)
 config=dict(protocol='splus-right-online-assessment-v2',cover_objective='positive-support',source_run=str(source_run),source_sha256=hashlib.sha256(payload).hexdigest(),source_generation=raw['history'][-1]['generation'],candidate='final training champion',episodes=episodes,chunk=chunk,seed=seed,direction='right',environment='original',learning='global',evolution=False,backend='native CPU',tasks='uniform sampling with replacement from all 820 rightward start/goal pairs in -20..20',score='online successes while global lifetime learning is enabled; not a frozen endpoint score')
 if (output/'config.json').exists() and json.loads((output/'config.json').read_text())!=config:raise ValueError('Assessment configuration changed')
 write_json(output/'config.json',config);tasks=random.Random(f'splus-right-100k:tasks:{seed}').choices(grid(tuple(range(-20,21)),'right'),k=episodes);done=successes=actions=tested=correct=updates=0;history=[];checkpoint=output/'checkpoint.json.gz'
 if checkpoint.exists():
  saved=read_z_artifact(checkpoint);model=AgentSPlus.from_data(saved['candidate']);history=saved['history'];done=saved['episodes'];successes=saved['successes'];actions=saved['actions'];tested=saved['tested'];correct=saved['correct'];updates=saved['updates']
 started=time.monotonic()
 while done<episodes:
  start=done;stop=min(start+chunk,episodes);result=evaluate(model,tasks[start:stop],seed=f'splus-right-100k:replay:{seed}:{start}',learning='global',environment='original',return_state=True);model=retained(result);done=stop;successes+=result['successes'];actions+=result['actions'];tested+=result['tested'];correct+=result['correct'];updates+=result['cover_updates'];history.append(dict(episodes=done,batch_episodes=stop-start,batch_success=result['successes']/(stop-start),successes=successes,success=successes/done,cover_updates=updates))
  write_json(checkpoint,dict(candidate=model.to_data(),history=history,episodes=done,successes=successes,actions=actions,tested=tested,correct=correct,updates=updates));write_json(output/'history.json',history);write_json(output/'status.json',dict(status='running',pid=os.getpid(),episodes=done,target=episodes,success=successes/done,elapsed_seconds=time.monotonic()-started))
  if done%10000==0:print(done,'/',episodes,'online success',successes/done,flush=True)
 assert model.base.to_data()==base and source.read_bytes()==payload,'Original candidate changed'
 write_json(output/'adapted-candidate.json.gz',model.to_data());summary=dict(episodes=done,successes=successes,success=successes/done,actions_per_episode=actions/done,tested=tested,correct_predictions=correct,prediction_accuracy=correct/tested if tested else None,cover_updates=updates,environment='original',direction='right',learning='global',score_type='online',last_10000_success=sum(row['batch_success']*row['batch_episodes'] for row in history[-10:])/sum(row['batch_episodes'] for row in history[-10:]),original_candidate_unchanged=True)
 write_json(output/'summary.json',summary);write_json(output/'status.json',dict(status='completed',pid=os.getpid(),episodes=done,target=episodes,success=successes/done,elapsed_seconds=time.monotonic()-started));print('FINAL',json.dumps(summary),flush=True)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-run',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();run(a.source_run,a.output)
if __name__=='__main__':main()
