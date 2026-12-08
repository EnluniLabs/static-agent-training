"""Same grounded evolved left S+: rewired-left exposure then original-left return."""
import argparse,json,random,hashlib,time,os
from pathlib import Path
from static_agent_training.experimental.agent_s_plus import AgentSPlus
from static_agent_training.experimental.agent_s_plus_learning_gpu import scores,adapted
from static_agent_training.experimental.agent_s_frozen_resident import ResidentFrozen
from static_agent_training.experimental.agent_s_rewired_gpu import RewiredResidentFrozen
from static_agent_training.experimental.agent_s_plus_environment import RewiredNumberLine
from static_agent_training.experimental.agent_s_experiment import grid
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experiment import write_json
MARKS=[0,100,500,1000,3000,5000,10000,20000,30000,50000,75000,100000]
def run(source,output,control_run):
 source=Path(source);payload=source.read_bytes();original=AgentSPlus.from_data(read_z_artifact(source));model=AgentSPlus.from_data(original.to_data());out=Path(output);out.mkdir(parents=True,exist_ok=True);env=RewiredNumberLine.create();tasks=grid(tuple(range(-20,21)),'left');started=time.time()
 cfg=dict(source=str(source),sha256=hashlib.sha256(payload).hexdigest(),grounding='exact preserved 10,000-episode grounded state from preceding directional test',control_run=str(control_run),direction='left throughout',exposure='rewired-number-line',recovery='original-number-line',episodes_per_phase=100000,learning='global positive-support',clock='feedback-local',half_life_feedback=10000,backend='GPU',environment=env.to_data(),frozen_evaluation_episodes_per_world=4100,learning_has_no_inverse_map=True,original_source_fixed=True,interaction_seed=11)
 write_json(out/'config.json',cfg)
 def assess(m):
  before=m.to_data();jobs=[(0,t,f'grounded-directional:eval:{rep}:{i}') for rep in range(5) for i,t in enumerate(tasks)];result={}
  for world,res in [('original',ResidentFrozen([m])),('rewired',RewiredResidentFrozen([m],env.permutation))]:
   rows=res.evaluate(jobs)['rows'];result[world]=sum(x['successes'] for x in rows)/len(rows)
  assert before==m.to_data();return result
 baseline=assess(original);write_json(out/'baseline.json',baseline);cp=out/'checkpoint.json.gz';history=[];phase=0;done=0
 if cp.exists():
  saved=read_z_artifact(cp);model=AgentSPlus.from_data(saved['candidate']);history=saved['history'];phase=saved['phase'];done=saved['episodes']
 for phase_index,world in enumerate(['rewired','original']):
  if phase_index<phase:continue
  if phase_index!=phase:phase=phase_index;done=0
  seq=random.Random(f'grounded-directional:phase:{phase}:11').choices(tasks,k=100000)
  for stop in MARKS:
   if any(x['phase']==phase and x['episodes']==stop for x in history):continue
   while done<stop:
    end=min(done+1000,stop);row=scores([model],seq[done:end],seed=f'grounded-directional:phase:{phase}:{done}:11',_continue_state=True,environment_permutation=env.permutation if world=='rewired' else None)[0];model=adapted(model,row);done=end;assert model.base.to_data()==original.base.to_data()
   measurement=assess(model);entry=dict(phase=phase,world=world,episodes=done,scores=measurement,evidence_count=model.evidence_count,permutation=model.permutation);history.append(entry);write_json(cp,dict(candidate=model.to_data(),history=history,phase=phase,episodes=done));write_json(out/'history.json',history);write_json(out/f'phase-{phase}-{done:06d}.json.gz',model.to_data());write_json(out/'status.json',dict(status='running',phase=phase,world=world,episodes=done,scores=measurement,pid=os.getpid(),elapsed=time.time()-started));print(world,done,measurement,flush=True)
 recovery=[x for x in history if x['phase']==1];first=lambda tol:next((x['episodes'] for x in recovery if x['scores']['original']>=baseline['original']-tol),None);summary=dict(status='completed',baseline=baseline,after_rewiring=next(x['scores'] for x in history if x['phase']==0 and x['episodes']==100000),after_return=history[-1]['scores'],first_sampled_recovery=first(0),first_sampled_within_one_pp=first(.01),source_unchanged=source.read_bytes()==payload,base_parameters_unchanged=model.base.to_data()==original.base.to_data());assert summary['source_unchanged'];write_json(out/'summary.json',summary);(out/'REPORT.md').write_text('# Grounded left S+: rewired left and original recovery\n\n'+json.dumps(summary,indent=2)+'\n\nOne candidate and interaction seed. Same grounded state and frozen replay task sets as directional test. No structure updates or evidence reset; only externally permuted sensor bytes differ during exposure. Generic frozen-source parameter protection remains a confound; this test does not isolate lambda coherence.\n');write_json(out/'status.json',dict(status='completed',pid=os.getpid()));print('COMPLETE',json.dumps(summary),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True);p.add_argument('--control-run',required=True);a=p.parse_args();run(a.source,a.output,a.control_run)
