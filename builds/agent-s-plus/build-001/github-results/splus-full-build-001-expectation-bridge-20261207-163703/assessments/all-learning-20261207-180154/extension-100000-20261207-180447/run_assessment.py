from pathlib import Path
import json,time,os,hashlib
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experimental.agent_s_expectation_bridge import evaluate
from static_agent_training.experimental.agent_s_bridge_experiment import grid,sample
from static_agent_training.evolution import partitions
from static_agent_training.experiment import write_json
out=Path(__file__).resolve().parent;cfg=json.loads((out/'config.json').read_text());previous=Path(cfg['previous_assessment']);initial=read_z_artifact(previous/'initial-state.json.gz');history=json.loads((out/'history.json').read_text());tasks=sample('expectation-all-learning:tasks:11',100000,partitions(11,include_zero=True,environment='original')['training'],'mixed',1,40);assert tasks[:10000]==sample('expectation-all-learning:tasks:11',10000,partitions(11,include_zero=True,environment='original')['training'],'mixed',1,40);started=time.monotonic();norm=lambda d:json.loads(json.dumps(d))
def assess(state):
 result={}
 for side in ['left','right']:
  ts=grid(tuple(range(-20,21)),side);rows=[evaluate(state,ts,seed=f'expectation-all-learning:eval:{i}',learning=False,specialist_learning=False) for i in range(5)];result[side]=sum(r['successes'] for r in rows)/(len(ts)*5)
 result['mixed']=(result['left']+result['right'])/2;return result
for arm in ['bridge-only','all-learning']:
 checkpoint=out/(arm+'-checkpoint.json.gz')
 if checkpoint.exists():
  saved=read_z_artifact(checkpoint);state=saved['state'];done=saved['episodes'];wins=saved['wins'];own_updates=saved['own_updates'];bank_updates=saved['bank_updates']
 else:
  state=read_z_artifact(out/(arm+'-10000.json.gz'));done=10000;last=history[arm][-1];wins=round(last['online_success']*done);own_updates=last['bridge_cover_updates'];bank_updates=last['bank_cover_updates']
 for end in [20000,50000,100000]:
  if done>=end:continue
  while done<end:
   stop=min(done+500,end);r=evaluate(state,tasks[done:stop],seed=f'expectation-all-learning:replay:{done}',learning=True,specialist_learning=arm=='all-learning');state=r['state'];wins+=r['successes'];own_updates+=r['cover_updates'];bank_updates=[a+b for a,b in zip(bank_updates,r['bank_cover_updates'])];done=stop;write_json(checkpoint,dict(state=state,episodes=done,wins=wins,own_updates=own_updates,bank_updates=bank_updates));write_json(out/'status.json',dict(status='running',arm=arm,episodes=done,target=100000,pid=os.getpid()))
  score=assess(state);row=dict(episodes=done,frozen=score,online_success=wins/done,bridge_cover_updates=own_updates,bank_cover_updates=bank_updates);history[arm].append(row);write_json(out/'history.json',history);write_json(out/(arm+f'-{done:06d}.json.gz'),state);print(arm,json.dumps(row),flush=True)
 assert norm(state['source'])==norm(initial['source'])
 for a,b in zip(state['bank_covers'],initial['bank_covers']):assert norm(a['source'])==norm(b['source'])
 if arm=='bridge-only':assert norm(state['bank_covers'])==norm(initial['bank_covers'])
write_json(out/'summary.json',dict(source_generation=cfg['source_generation'],baseline=history['all-learning'][0]['frozen'],history=history,source_weights_and_structures_unchanged=True,continued_without_reset=True));write_json(out/'status.json',dict(status='completed',elapsed_seconds=time.monotonic()-started));print('COMPLETED',flush=True)
