"""GPU assessment: evolved-with-learning left S+, shared grounding then right/left."""
import argparse,random,json,hashlib,os,time
from pathlib import Path
from static_agent_training.experimental.agent_s_plus import AgentSPlus
from static_agent_training.experimental.agent_s_plus_learning_gpu import scores,adapted
from static_agent_training.experimental.agent_s_frozen_resident import ResidentFrozen
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experimental.agent_s_experiment import grid
from static_agent_training.experiment import write_json
MARKS=[0,100,500,1000,3000,5000,10000,20000,30000,50000,75000,100000]
def run(source,output):
 source=Path(source);payload=source.read_bytes();out=Path(output);out.mkdir(parents=True,exist_ok=True);m=AgentSPlus.from_data(read_z_artifact(source));original=m.to_data();tasks={s:grid(tuple(range(-20,21)),s) for s in ['left','right']};started=time.time()
 cfg=dict(source=str(source),source_sha256=hashlib.sha256(payload).hexdigest(),backend='GPU cooperative lifetime learner and frozen GPU evaluator',grounding_episodes=10000,exposure_episodes=100000,recovery_episodes=100000,conditions=['right_then_left','left_then_left'],clock='feedback-local',feedback_half_life=10000,learning='global positive-support S+ covering',evolution=False,rewiring=False,checkpoints=MARKS,assessment_episodes_per_direction=4100,interaction_seed=11,evidence_reset_at_switch=False,replay_protocol='fixed independent frozen episode seeds; matched chunk replay seeds between learning conditions',source_parameters_immutable=True)
 write_json(out/'config.json',cfg)
 def assess(model):
  before=model.to_data();resident=ResidentFrozen([model]);result={}
  for side in ['left','right']:
   jobs=[(0,t,f'grounded-directional:eval:{rep}:{i}') for rep in range(5) for i,t in enumerate(tasks[side])];row=resident.evaluate(jobs);result[side]=sum(x['successes'] for x in row['rows'])/len(jobs)
  result['mixed']=(result['left']+result['right'])/2;assert before==model.to_data();return result
 before=assess(m);write_json(out/'before-grounding.json',before)
 def learn(model,seq,done,end,label):
  row=scores([model],seq[done:end],seed=f'grounded-directional:{label}:{done}:11',_continue_state=True)[0];new=adapted(model,row);assert new.base.to_data()==m.base.to_data();return new
 groundcp=out/'grounding-checkpoint.json.gz';done=0;groundhistory=[];ground=m
 if groundcp.exists():
  cp=read_z_artifact(groundcp);ground=AgentSPlus.from_data(cp['candidate']);done=cp['episodes'];groundhistory=cp['history']
 seq=random.Random('grounded-directional:left:11').choices(tasks['left'],k=10000)
 while done<10000:
  end=min(done+1000,10000);ground=learn(ground,seq,done,end,'grounding');done=end;measurement=assess(ground);groundhistory.append(dict(episodes=done,scores=measurement,evidence_count=ground.evidence_count));write_json(groundcp,dict(candidate=ground.to_data(),episodes=done,history=groundhistory));write_json(out/'status.json',dict(status='grounding',episodes=done,scores=measurement,pid=os.getpid()));print('GROUND',done,measurement,flush=True)
 grounded=assess(ground);write_json(out/'grounded-baseline.json',grounded);write_json(out/'grounded-candidate.json.gz',ground.to_data());results=[]
 for condition in cfg['conditions']:
  directory=out/condition;directory.mkdir(exist_ok=True);cpfile=directory/'checkpoint.json.gz';model=AgentSPlus.from_data(ground.to_data());phase=0;done=0;history=[]
  if cpfile.exists():
   cp=read_z_artifact(cpfile);model=AgentSPlus.from_data(cp['candidate']);phase=cp['phase'];done=cp['episodes'];history=cp['history']
  for phase_index,side in enumerate(['right' if condition=='right_then_left' else 'left','left']):
   if phase_index<phase:continue
   if phase_index!=phase:phase=phase_index;done=0
   seq=random.Random(f'grounded-directional:phase:{phase}:11').choices(tasks[side],k=100000)
   for stop in MARKS:
    if any(x['phase']==phase and x['episodes']==stop for x in history):continue
    while done<stop:
     end=min(done+1000,stop);model=learn(model,seq,done,end,f'phase:{phase}');done=end
    measurement=assess(model);entry=dict(phase=phase,training_direction=side,episodes=done,scores=measurement,evidence_count=model.evidence_count,evidence_mass=sum(map(sum,model.evidence)),permutation=model.permutation);history.append(entry);write_json(cpfile,dict(candidate=model.to_data(),phase=phase,episodes=done,history=history));write_json(directory/'history.json',history);write_json(directory/f'phase-{phase}-{done:06d}.json.gz',model.to_data());write_json(out/'status.json',dict(status='running',condition=condition,phase=phase,episodes=done,scores=measurement,pid=os.getpid(),elapsed=time.time()-started));print(condition,phase,done,measurement,flush=True)
  recovery=[x for x in history if x['phase']==1];first=lambda tol:next((x['episodes'] for x in recovery if x['scores']['left']>=grounded['left']-tol),None);results.append(dict(condition=condition,after_exposure=next(x['scores'] for x in history if x['phase']==0 and x['episodes']==100000),final=history[-1]['scores'],recovery_to_grounded=first(0),recovery_within_one_pp=first(.01),history=history));write_json(out/'results.json',results)
 assert source.read_bytes()==payload;summary=dict(status='completed',before_grounding=before,grounded_baseline=grounded,results=results,source_unchanged=True,structures_and_original_weights_fixed=True);write_json(out/'summary.json',summary);lines=['# Evolved-with-learning left S+: grounded directional recovery','',f"Before grounding left: {before['left']:.2%}. After 10,000 left grounding episodes: {grounded['left']:.2%}.",'', '| Condition | Left after exposure | Left after return | Right after return | Recovery to grounded baseline |','|---|---:|---:|---:|---|']
 for x in results:lines.append(f"| {x['condition']} | {x['after_exposure']['left']:.2%} | {x['final']['left']:.2%} | {x['final']['right']:.2%} | {x['recovery_to_grounded']} |")
 lines+=['','One evolved candidate and one interaction replay seed. GPU frozen evaluations use fixed 4,100-episode sets per direction. Covering and evidence persist through every phase, with feedback-local half-life 10,000; no evolution, rewiring, resets or oracle mappings. Recovery is the first sampled checkpoint reaching grounded baseline, not a precisely measured first-passage time. Original pre-grounding performance is reported separately.'];(out/'REPORT.md').write_text('\n'.join(lines)+'\n');write_json(out/'status.json',dict(status='completed',pid=os.getpid()));print('COMPLETE',json.dumps(summary),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True);a=p.parse_args();run(a.source,a.output)
