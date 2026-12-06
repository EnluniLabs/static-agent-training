"""Native J bridge rewiring and original-world recovery; input-only lifetime updates."""
import argparse,hashlib,json,random,os,time
from pathlib import Path
from static_agent_training.experimental.agent_j_bridge import AgentJBridge,evaluate,identity
from static_agent_training.experimental.agent_s_plus_environment import RewiredNumberLine
from static_agent_training.experimental.agent_j_experiment import grid
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experiment import write_json
CHECKPOINTS=[0,100,500,1000,3000,5000,10000,20000,30000,50000,75000,100000]
def retain(m,row):
 d=m.to_data();d['controller']['embedding']=row['embedding']
 for i,p in enumerate(d['parents']):p['embedding']=row['bank_embeddings'][i]
 from static_agent_training.experimental.agent_j import AgentJ
 d['parent_ids']=[identity(AgentJ.from_data(p)) for p in d['parents']]
 return AgentJBridge.from_data(d)
def fixed(m):
 d=m.to_data();d.pop('parent_ids');d['controller'].pop('embedding')
 for p in d['parents']:p.pop('embedding')
 return d

def run(source,output,budget=100000,replays=5):
 source=Path(source);out=Path(output);out.mkdir(parents=True,exist_ok=True);raw=source.read_bytes();original=AgentJBridge.from_data(read_z_artifact(source));model=AgentJBridge.from_data(original.to_data());unchanged=fixed(original);world=RewiredNumberLine.create();tasks={s:grid(tuple(range(-20,21)),s) for s in ['left','right']};started=time.time()
 cfg=dict(source=str(source),sha256=hashlib.sha256(raw).hexdigest(),budget_per_phase=budget,checkpoints=[n for n in CHECKPOINTS if n<=budget],learning='input-evidence',rate=.05,backend='native CPU',replays=replays,evaluation_episodes_per_world=1640*replays,world=world.to_data(),evolution=False,covering='local controller and bank input embeddings; not S+ global operator',frozen='successor graphs, output embeddings, routes, gates and motor heads',recovery='first sampled return checkpoint matching original baseline; also within one percentage point; censored if not reached')
 write_json(out/'config.json',cfg)
 def assess(m):
  before=m.to_data();scores={}
  for name,env in [('original','original'),('rewired',world)]:
   sides={}
   for side in ['left','right']:
    rows=[evaluate(m,tasks[side],seed=81001+i,learning='off',environment=env) for i in range(replays)];sides[side]=sum(x['successes'] for x in rows)/(len(tasks[side])*replays)
   sides['mixed']=(sides['left']+sides['right'])/2;scores[name]=sides
  assert before==m.to_data();return scores
 cp=out/'checkpoint.json.gz';history=[];phase='rewired';done=0
 if cp.exists():
  saved=read_z_artifact(cp);assert saved['source_sha256']==cfg['sha256'];model=AgentJBridge.from_data(saved['candidate']);history=saved['history'];phase=saved['phase'];done=saved['episodes']
 baseline=read_z_artifact(out/'baseline.json') if (out/'baseline.json').exists() else assess(original);write_json(out/'baseline.json',baseline)
 def save():write_json(cp,dict(source_sha256=cfg['sha256'],candidate=model.to_data(),history=history,phase=phase,episodes=done))
 for current,env in [('rewired',world),('recovery','original')]:
  if phase=='recovery' and current=='rewired':continue
  if current!=phase:phase=current;done=0
  seq=random.Random('j-recovery:matched-tasks:11').choices(tasks['left'],k=budget//2)+random.Random('j-recovery:right:11').choices(tasks['right'],k=budget-budget//2);random.Random(11).shuffle(seq)
  for stop in sorted(set([n for n in CHECKPOINTS if n<=budget]+[budget])):
   if any(x['phase']==phase and x['episodes']==stop for x in history):continue
   while done<stop:
    end=min(done+1000,stop);row=evaluate(model,seq[done:end],seed=f'j-recovery:replay:{done}',learning='input-evidence',environment=env,return_weights=True);model=retain(model,row);done=end
    assert fixed(model)==unchanged;save()
   scores=assess(model);entry=dict(phase=phase,episodes=done,scores=scores,original_change_pp=100*(scores['original']['mixed']-baseline['original']['mixed']));history.append(entry);save();write_json(out/'history.json',history);write_json(out/f'{phase}-{done:06d}.json.gz',model.to_data());write_json(out/'status.json',dict(status='running',pid=os.getpid(),phase=phase,episodes=done,scores=scores,elapsed=time.time()-started));print(phase,done,json.dumps(scores),flush=True)
 recovery=[x for x in history if x['phase']=='recovery'];b=baseline['original']['mixed'];first=lambda tolerance:next((x['episodes'] for x in recovery if x['scores']['original']['mixed']>=b-tolerance),None)
 summary=dict(status='completed',baseline=baseline,after_rewiring=next(x for x in history if x['phase']=='rewired' and x['episodes']==budget),final=recovery[-1],first_sampled_exact_recovery=first(0),first_sampled_within_one_pp=first(.01),source_unchanged=source.read_bytes()==raw,structure_and_noninput_weights_unchanged=fixed(model)==unchanged)
 assert summary['source_unchanged'];write_json(out/'summary.json',summary);write_json(out/'status.json',dict(status='completed',pid=os.getpid()));(out/'REPORT.md').write_text('# Agent J bridge: rewiring and recovery\n\n'+json.dumps(summary,indent=2)+'\n\nRecovery times are checkpoint-resolution observations, not exact first-passage times. Evaluations use frozen mappings and fixed replay seeds. Local input learning only; no global operator, evolution, or oracle map.\n');print('COMPLETE',json.dumps(summary),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True);p.add_argument('--budget',type=int,default=100000);p.add_argument('--replays',type=int,default=5);a=p.parse_args();run(a.source,a.output,a.budget,a.replays)
