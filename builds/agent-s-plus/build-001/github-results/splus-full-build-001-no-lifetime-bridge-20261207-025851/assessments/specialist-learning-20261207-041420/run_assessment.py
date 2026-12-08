from pathlib import Path
import json,hashlib,random,time,os
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experimental.agent_s_bridge import AgentSBridge,evaluate as frozen
from static_agent_training.experimental.agent_s_plus_learning_bridge import create,evaluate,materialize
from static_agent_training.experimental.agent_s_bridge_experiment import grid,sample
from static_agent_training.evolution import partitions
from static_agent_training.experiment import write_json
out=Path(__file__).resolve().parent;config=json.loads((out/'config.json').read_text());original=read_z_artifact(out/'original-candidate.json.gz');model=AgentSBridge.from_data(original);original=model.to_data();state=create(model);tasks=sample('specialist-learning-assessment:tasks:11',10000,partitions(11,include_zero=True,environment='original')['training'],'mixed',1,40);history=[];done=0;learn_wins=control_wins=0;started=time.monotonic()
def assessment(m):
 result={}
 for side in ['left','right']:
  ts=grid(tuple(range(-20,21)),side);rows=[frozen(m,ts,seed=f'specialist-learning-assessment:eval:{i}') for i in range(5)];n=len(ts)*5;result[side]=sum(r['successes'] for r in rows)/n
 result['mixed']=(result['left']+result['right'])/2;return result
baseline=assessment(model);history.append(dict(episodes=0,frozen_evaluation=baseline));write_json(out/'history.json',history);print('BASELINE',baseline,flush=True)
for end in [500,1000,5000,10000]:
 updates=[0,0]
 while done<end:
  stop=min(done+500,end);batch=tasks[done:stop];seed=f'specialist-learning-assessment:replay:{done}';a=evaluate(state,batch,seed=seed,bridge_learning=False,specialist_learning=True);b=frozen(model,batch,seed=seed);state=a['state'];learn_wins+=a['successes'];control_wins+=b['successes'];updates=[x+y for x,y in zip(updates,a['bank_cover_updates'])];done=stop
  write_json(out/'checkpoint.json.gz',dict(state=state,episodes=done,learn_wins=learn_wins,control_wins=control_wins));write_json(out/'status.json',dict(status='running',pid=os.getpid(),episodes=done,target=10000,elapsed_seconds=time.monotonic()-started))
 adapted=materialize(state);score=assessment(adapted);row=dict(episodes=done,frozen_evaluation=score,online_learning_success=learn_wins/done,matched_frozen_control_success=control_wins/done,bank_updates_since_previous_checkpoint=updates,bank_moved_coordinates=[sum(i!=j for j,i in enumerate(c['permutation'])) for c in state['bank_covers']]);history.append(row);write_json(out/'history.json',history);write_json(out/f'adapted-{done:05d}.json.gz',state);print('CHECKPOINT',json.dumps(row),flush=True)
assert json.loads(json.dumps(state['source']))==json.loads(json.dumps(original)) and state['permutation']==list(range(24)) and not any(any(row) for row in state['evidence'])
for before,after in zip(original['parents'],state['bank_covers']):assert json.loads(json.dumps(before))==json.loads(json.dumps(after['source']))
write_json(out/'summary.json',dict(source_generation=config['source_generation'],baseline=baseline,final=history[-1],history=history,source_weights_and_bridge_unchanged=True));write_json(out/'status.json',dict(status='completed',episodes=10000,elapsed_seconds=time.monotonic()-started));print('COMPLETED',flush=True)
