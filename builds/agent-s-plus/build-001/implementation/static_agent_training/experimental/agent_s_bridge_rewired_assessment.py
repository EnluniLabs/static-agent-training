"""Native mixed-direction bridged-S assessment with empirical lifetime learning."""
import argparse,hashlib,json,os,random,time
from pathlib import Path
from .agent_s_bridge import AgentSBridge,evaluate,retain_lifetime
from .agent_s_plus_environment import RewiredNumberLine
from .agent_s_experiment import grid
from .agent_z_experiment import read_z_artifact
from ..experiment import write_json

def fixed_parameters(model):
 data=model.to_data();data.pop('parent_ids');data['controller'].pop('embedding')
 for p in data['parents']:p.pop('embedding');p.pop('expectations')
 return data

def run(source,output,episodes=100000,chunk=1000,replays=5,learning='input-evidence'):
 if learning not in ('empirical','input','input-evidence'):raise ValueError('Choose empirical or input-only lifetime learning')
 source=Path(source).resolve();output=Path(output).resolve();payload=source.read_bytes();original=AgentSBridge.from_data(read_z_artifact(source));model=AgentSBridge.from_data(original.to_data());fixed=fixed_parameters(original);spec=RewiredNumberLine.create();output.mkdir(parents=True,exist_ok=True)
 config=dict(protocol='bridge-s-rewired-mixed-online-v1',source=str(source),source_sha256=hashlib.sha256(payload).hexdigest(),episodes=episodes,chunk=chunk,direction='mixed',environment=spec.to_data(),learning=learning,rate=.05,evolution=False,backend='native CPU',replays=replays,adaptation_task_sampling='equal left/right counts, uniformly sampled start/goal pairs, shuffled',online_score='success during learning; frozen before/after scores reported separately')
 if (output/'config.json').exists() and json.loads((output/'config.json').read_text())!=config:raise ValueError('Configuration differs')
 write_json(output/'config.json',config);started=time.monotonic()
 def status(state,done,successes):write_json(output/'status.json',dict(status=state,pid=os.getpid(),episodes=done,target=episodes,online_success=successes/done if done else None,elapsed_seconds=time.monotonic()-started))
 def assess(candidate):
  scores={}
  for label,environment in [('original','original'),('rewired',spec)]:
   sides={}
   for side in ['left','right']:
    tasks=grid(tuple(range(-20,21)),side);rows=[evaluate(candidate,tasks,seed=81001+i,learning='off',environment=environment) for i in range(replays)];sides[side]=dict(episodes=len(tasks)*replays,success=sum(r['successes'] for r in rows)/(len(tasks)*replays))
   sides['mixed']=(sides['left']['success']+sides['right']['success'])/2;scores[label]=sides
  return scores
 status('baseline',0,0)
 if (output/'before.json').exists():before=json.loads((output/'before.json').read_text())
 else:before=assess(model);write_json(output/'before.json',before)
 print('BEFORE',json.dumps(before),flush=True)
 rng=random.Random(7);tasks=rng.choices(grid(tuple(range(-20,21)),'left'),k=episodes//2)+rng.choices(grid(tuple(range(-20,21)),'right'),k=episodes-episodes//2);rng.shuffle(tasks)
 done=successes=tested=correct=0;history=[];checkpoint=output/'checkpoint.json.gz'
 if checkpoint.exists():
  saved=read_z_artifact(checkpoint);model=AgentSBridge.from_data(saved['candidate']);done=saved['episodes'];successes=saved['successes'];tested=saved['tested'];correct=saved['correct'];history=saved['history']
 while done<episodes:
  start=done;stop=min(start+chunk,episodes);result=evaluate(model,tasks[start:stop],seed=f'bridge-s-rewired:mixed:{start}:7',learning=learning,rate=.05,environment=spec,return_weights=True);model=retain_lifetime(model,result);done=stop;successes+=result['successes'];tested+=result['tested'];correct+=result['correct'];history.append(dict(episodes=done,batch_success=result['successes']/(stop-start),online_success=successes/done,input_corrections=result['input_corrections']))
  write_json(checkpoint,dict(candidate=model.to_data(),episodes=done,successes=successes,tested=tested,correct=correct,history=history));write_json(output/'history.json',history);status('adapting',done,successes)
  if done%10000==0:print(done,'online success',successes/done,flush=True)
 assert fixed_parameters(model)==fixed,'Structural/routing/motor parameters changed'
 if learning in ('input','input-evidence'):assert [p.expectations for p in model.parents]==[p.expectations for p in original.parents],'Input-only mode changed output embeddings'
 assert source.read_bytes()==payload,'Original source changed'
 write_json(output/'adapted-candidate.json.gz',model.to_data());status('frozen-after',done,successes);after=assess(model);write_json(output/'after.json',after)
 summary=dict(learning=learning,output_embeddings_frozen=learning in ('input','input-evidence'),episodes=done,online_success=successes/done,online_successes=successes,prediction_accuracy=correct/tested if tested else None,before=before,after=after,original_unchanged=True);write_json(output/'summary.json',summary)
 lines=['# Bridged Agent S: rewired mixed-direction lifetime assessment','',f'{episodes:,} episodes with {learning} lifetime learning on throughout, equal left/right tasks, native CPU, no evolution. Source candidate unchanged; adapted state saved separately.','', '| Frozen assessment | Before | After |','|---|---:|---:|']
 for env in ['original','rewired']:
  for side in ['left','right']:lines.append(f"| {env} {side} | {before[env][side]['success']:.2%} | {after[env][side]['success']:.2%} |")
  lines.append(f"| {env} mixed | {before[env]['mixed']:.2%} | {after[env]['mixed']:.2%} |")
 lines+=['',f'Online success during adaptation: {successes/done:.2%}. Frozen evaluation uses {820*replays:,} episodes per direction per environment, with learning disabled.','', ('Only controller/bank input embeddings adapt; all expectation-output embeddings are frozen. ' if learning in ('input','input-evidence') else 'Controller/bank input embeddings and bank expectation decoders adapt. ')+'Lambda structures, bridge target parameters, physical motor heads and emission gates remain fixed. The external sensor map is applied natively before activation and feedback; no inverse mapping or global S+ optimizer is used.']
 (output/'REPORT.md').write_text('\n'.join(lines)+'\n');status('completed',done,successes);print('FINAL',json.dumps(summary),flush=True)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--learning',choices=('empirical','input','input-evidence'),default='input-evidence');a=p.parse_args();run(a.source,a.output,learning=a.learning)
if __name__=='__main__':main()
