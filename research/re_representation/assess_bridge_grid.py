"""Frozen native CPU assessment of the preserved mixed bridge in the actual 2D grid."""
import hashlib,json
from pathlib import Path
from datetime import datetime
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experimental.agent_s_bridge import AgentSBridge,evaluate
from static_agent_training.experimental.grid_2d_environment import encode,decode,Grid2D,VECTORS
from static_agent_training.experiment import write_json

def main():
 source=Path(Path('runs/PRESERVED_SEED11_MIXED_CURRENT.txt').read_text().strip())/'mixed-champion.json.gz';digest=hashlib.sha256(source.read_bytes()).hexdigest();m=AgentSBridge.from_data(read_z_artifact(source));initial=m.to_data();out=Path('runs')/('splus-mixed-bridge-2d-assessment-'+datetime.now().strftime('%Y%m%d-%H%M%S'));out.mkdir();world=Grid2D()
 config=dict(source=str(source.resolve()),sha256=digest,source_generation=436,environment='grid-2d',bounds=[-3,3],action_limit=12,round_limit=64,learning='off',evolution=False,backend='full native CPU',motor_mapping={wire.hex():list(VECTORS[code]) for wire,code in world.actions.items()},sensor='balanced dx, balanced dy, four cardinal neighbors',caveat='Motor and sensor meanings differ from training. No action-head retraining or global covering adaptation.',vertical='start and goal at x=0, movement unrestricted',axis_replays=100,full_grid_replays=10)
 write_json(out/'config.json',config)
 def tasks(axis,sign):
  return [(encode((0,s) if axis=='vertical' else (s,0)),encode((0,g) if axis=='vertical' else (g,0))) for s in range(-3,4) for g in range(-3,4) if (g>s if sign>0 else g<s)]
 full=[(s,g) for s in range(49) for g in range(49) if s!=g];groups=[('vertical-up',tasks('vertical',1),100),('vertical-down',tasks('vertical',-1),100),('horizontal-right',tasks('horizontal',1),100),('horizontal-left',tasks('horizontal',-1),100),('full-2d',full,10)];rows=[];summary={}
 for label,ts,replays in groups:
  totals={}
  for replay in range(replays):
   r=evaluate(m,ts,seed=81001+replay,learning='off',environment='grid-2d',round_limit=64);rows.append(dict(group=label,replay=replay,seed=81001+replay,**r))
   for k,v in r.items():totals[k]=totals.get(k,0)+v
  totals.update(success_rate=totals['successes']/totals['episodes'],actions_per_episode=totals['actions']/totals['episodes'],expectations_per_episode=totals['tested']/totals['episodes']);summary[label]=totals;write_json(out/'replays.json',rows);write_json(out/'summary.json',summary);print(label,json.dumps(totals),flush=True)
 # Small trace diagnostic: physical drift and emitted motor frequencies on vertical tasks.
 vertical=tasks('vertical',1)+tasks('vertical',-1);motor={};off_axis=0;episodes=0
 for replay in range(5):
  r=evaluate(m,vertical,seed=91001+replay,learning='off',environment='grid-2d',trace=True);visited={}
  for t in r['trace']:
   visited[t['episode']]=visited.get(t['episode'],False) or decode(t['position'])[0]!=0
   if t['kind']=='inherited' and t['mode']=='action':
    wire=bytes([int(t['signal'],16)&255]);vector=str(VECTORS[world.actions[wire]]);motor[vector]=motor.get(vector,0)+1
  off_axis+=sum(visited.values());episodes+=len(vertical)
 diagnostic=dict(vertical_trace_episodes=episodes,off_vertical_axis_fraction=off_axis/episodes,action_emission_counts=motor)
 assert m.to_data()==initial and hashlib.sha256(source.read_bytes()).hexdigest()==digest
 write_json(out/'trace-diagnostics.json',diagnostic);write_json(out/'status.json',dict(status='completed',source_unchanged=True));Path('runs/AGENT_S_PLUS_BRIDGE_2D_ASSESSMENT_CURRENT.txt').write_text(str(out.resolve())+'\n');print('DIAGNOSTIC',json.dumps(diagnostic),flush=True);print('OUTPUT',out,flush=True)
if __name__=='__main__':main()
