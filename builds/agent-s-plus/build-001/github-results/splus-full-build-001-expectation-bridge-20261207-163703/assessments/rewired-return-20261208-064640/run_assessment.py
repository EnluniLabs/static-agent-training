from pathlib import Path
import json,time,hashlib,os
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experimental.agent_s_expectation_bridge import evaluate
from static_agent_training.experimental.agent_s_plus_environment import RewiredNumberLine
from static_agent_training.experimental.agent_s_bridge_experiment import grid,sample
from static_agent_training.evolution import partitions
from static_agent_training.experiment import write_json
out=Path(__file__).resolve().parent;cfg=json.loads((out/'config.json').read_text());state=read_z_artifact(out/'initial-state.json.gz');initial=state;env=RewiredNumberLine.create();write_json(out/'rewired-environment.json',env.to_data());tasks=sample('rewired-return:tasks:11',100000,partitions(11,include_zero=True,environment='original')['training'],'mixed',1,40);history=[];started=time.monotonic();norm=lambda x:json.loads(json.dumps(x))
def assess(state):
 result={}
 for name,world in [('original','original'),('rewired',env)]:
  result[name]={}
  for side in ['left','right']:
   ts=grid(tuple(range(-20,21)),side);rows=[evaluate(state,ts,seed=f'rewired-return:eval:{i}',learning=False,specialist_learning=False,environment=world) for i in range(5)];result[name][side]=sum(r['successes'] for r in rows)/(len(ts)*5)
  result[name]['mixed']=(result[name]['left']+result[name]['right'])/2
 return result
baseline=assess(state);history.append(dict(phase='baseline',episodes=0,scores=baseline));write_json(out/'history.json',history);print('BASELINE',json.dumps(baseline),flush=True)
for phase,world in [('rewired',env),('return-original','original')]:
 done=0;history.append(dict(phase=phase,episodes=0,scores=assess(state)))
 for end in [100,500,1000,3000,5000,10000,20000,50000,100000]:
  while done<end:
   stop=min(done+500,end);r=evaluate(state,tasks[done:stop],seed=f'rewired-return:replay:{done}',learning=True,specialist_learning=True,environment=world);state=r['state'];done=stop;write_json(out/'checkpoint.json.gz',dict(state=state,phase=phase,episodes=done));write_json(out/'status.json',dict(status='running',phase=phase,episodes=done,pid=os.getpid()))
  row=dict(phase=phase,episodes=done,scores=assess(state));history.append(row);write_json(out/'history.json',history);write_json(out/(phase+f'-{done:06d}.json.gz'),state);print('CHECKPOINT',json.dumps(row),flush=True)
 assert norm(state['source'])==norm(initial['source'])
 for a,b in zip(state['bank_covers'],initial['bank_covers']):assert norm(a['source'])==norm(b['source'])
assert hashlib.sha256(Path(cfg['source']).read_bytes()).hexdigest()==cfg['source_sha256']
write_json(out/'summary.json',dict(baseline=baseline,history=history,source_weights_and_structures_unchanged=True,no_reset=True));write_json(out/'status.json',dict(status='completed',elapsed_seconds=time.monotonic()-started));print('COMPLETED',flush=True)
