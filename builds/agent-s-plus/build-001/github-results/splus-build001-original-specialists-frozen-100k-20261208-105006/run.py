from pathlib import Path
import json,hashlib,time
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experimental.agent_s import AgentS,evaluate
from static_agent_training.experimental.agent_s_bridge_experiment import sample
from static_agent_training.experiment import write_json
out=Path(__file__).resolve().parent
sources=Path('builds/agent-s-plus/build-001/bridging/frozen-specialists')
# Identical balanced directional tasks and replay seeds for both specialists.
tasks={side:sample('original-specialists-100k:'+side,50000,range(-20,21),side,1,40) for side in ['left','right']}
write_json(out/'config.json',dict(episodes_per_candidate=100000,episodes_per_direction=50000,learning='off',backend='native',round_limit=64,environment='original',task_seeds={s:'original-specialists-100k:'+s for s in tasks},replay_seeds={s:'original-specialists-100k:replay:'+s for s in tasks}))
results={};start=time.monotonic()
for name in ['left','right']:
 path=sources/(name+'-frozen.json.gz');digest=hashlib.sha256(path.read_bytes()).hexdigest();model=AgentS.from_data(read_z_artifact(path));before=json.dumps(model.to_data(),sort_keys=True);rows={}
 for side,ts in tasks.items():
  r=evaluate(model,ts,seed='original-specialists-100k:replay:'+side,learning='off',round_limit=64)
  rows[side]=dict(successes=r['successes'],episodes=len(ts),success=r['successes']/len(ts));print(name,side,json.dumps(rows[side]),flush=True)
 assert before==json.dumps(model.to_data(),sort_keys=True)
 assert digest==hashlib.sha256(path.read_bytes()).hexdigest()
 rows['mixed_success']=sum(rows[s]['successes'] for s in tasks)/100000;rows['source']=str(path);rows['source_sha256']=digest;results[name]=rows;write_json(out/'results.json',results)
write_json(out/'status.json',dict(status='completed',seconds=time.monotonic()-start,weights_unchanged=True));print('COMPLETED',str(out),flush=True)
