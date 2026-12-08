"""Repeated-switch native S+ bank-clock pilot; source and structure fixed."""
import argparse,json,random,time,os,hashlib,copy
from pathlib import Path
from static_agent_training.experimental.agent_s_bridge import AgentSBridge
from static_agent_training.experimental.agent_s_plus_bank_bridge import create,evaluate
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experimental.agent_s_experiment import grid
from static_agent_training.experiment import write_json

def run(source,output,episodes=10000,replicates=3,grounding=0):
 out=Path(output);out.mkdir(parents=True,exist_ok=True);raw=Path(source).read_bytes();m=AgentSBridge.from_data(read_z_artifact(source));initial=create(m);tasks={s:grid(tuple(range(-20,21)),s) for s in ['left','right']};pool=tasks['left']+tasks['right'];evaltasks=random.Random('bank-clock:held').choices(pool,k=2000);started=time.time()
 calibration=evaluate(initial,random.Random('bank-clock:calibration').choices(pool,k=1000),seed='bank-clock:calibration');rates=[v/1000 for v in calibration['bank_tested']];halves=[max(1,v*1000) for v in rates]
 cfg=dict(source=str(source),sha256=hashlib.sha256(raw).hexdigest(),phase_episodes=episodes,replicates=replicates,clocks=['permanent','global','local'],conditions=['switching','stationary'],switching=['original','rewired','original','rewired','original'],stationary=['original']*5,half_life_episodes=1000,local_half_lives_feedback=halves,calibration_feedback_per_episode=rates,evaluation_episodes_per_world=2000,bridge_input_learning=False,routes_frozen=True,original_banks_frozen=True,source_cover_initialization='identity with zero evidence; first original phase warms evidence',pilot=True,negative_control='stationary original world; no incompatible-environment arm in this pilot',clock_semantics='global before each physical episode; local before every tested feedback recipient, including zero support; fitting once at round end',matching='local half lives calibrated once from frozen source; realized activity may differ across arms',paired_replays='same tasks and 100-episode chunk seeds across arms; trajectory RNG consumption can diverge')
 cfg['grounding_episodes']=grounding
 cfg['grounding_clock']='shared permanent evidence before splitting arms'
 if grounding:
  cfg.update(switching=['rewired','original','rewired','original'],stationary=['original']*4,source_cover_initialization='shared grounded covering and evidence copied identically to all arms')
 write_json(out/'config.json',cfg)
 def assess(s):
  old=json.dumps(s,sort_keys=True);scores={}
  for world in ['original','rewired']:
   row=evaluate(s,evaltasks,seed='bank-clock:frozen',environment=world);scores[world]=row['successes']/len(evaltasks)
  assert old==json.dumps(s,sort_keys=True);return scores
 raw_baseline=assess(initial);write_json(out/'ungrounded-baseline.json',raw_baseline)
 if grounding:
  groundfile=out/'grounded-state.json.gz';groundhistory=[];done=0
  if (out/'grounding-checkpoint.json.gz').exists():
   saved=read_z_artifact(out/'grounding-checkpoint.json.gz');initial=saved['candidate'];done=saved['episodes'];groundhistory=saved['history']
  seq=random.Random('bank-clock:shared-grounding').choices(pool,k=grounding)
  while done<grounding:
   end=min(done+100,grounding);row=evaluate(initial,seq[done:end],seed=f'bank-clock:grounding:{done}',clock='permanent',environment='original');initial=row['state'];done=end
   if done%1000==0 or done==grounding:
    scores=assess(initial);groundhistory.append(dict(episodes=done,scores=scores,evidence_counts=[c['evidence_count'] for c in initial['covers']]));write_json(out/'grounding-checkpoint.json.gz',dict(candidate=initial,episodes=done,history=groundhistory));write_json(out/'status.json',dict(status='grounding',episodes=done,pid=os.getpid()));print('GROUNDING',done,scores,flush=True)
  write_json(groundfile,initial);write_json(out/'grounding-history.json',groundhistory)
  calibration=evaluate(initial,random.Random('bank-clock:calibration').choices(pool,k=1000),seed='bank-clock:calibration');rates=[v/1000 for v in calibration['bank_tested']];halves=[max(1,v*1000) for v in rates];cfg.update(local_half_lives_feedback=halves,calibration_feedback_per_episode=rates);write_json(out/'config.json',cfg)
 baseline=assess(initial);write_json(out/'baseline.json',baseline)
 results=[]
 for seed in range(replicates):
  for condition in cfg['conditions']:
   for clock in cfg['clocks']:
    directory=out/f'seed-{seed}-{condition}-{clock}';directory.mkdir(exist_ok=True);cp=directory/'checkpoint.json.gz';state=copy.deepcopy(initial);history=[];phase=0;done=0
    if cp.exists():
     saved=read_z_artifact(cp);state=saved['candidate'];history=saved['history'];phase=saved['phase'];done=saved['episodes']
    worlds=cfg['switching' if condition=='switching' else 'stationary']
    for phase_index,world in enumerate(worlds):
     if phase_index<phase:continue
     if phase_index!=phase:done=0;phase=phase_index
     seq=random.Random(f'bank-clock:{seed}:{phase}:tasks').choices(pool,k=episodes)
     marks=sorted(set([0,100,500,1000,3000,5000,episodes]));marks=[x for x in marks if x<=episodes]
     for stop in marks:
      if any(x['phase']==phase and x['episodes']==stop for x in history):continue
      totals=[0]*len(m.parents);updates=[0]*len(m.parents)
      while done<stop:
       # Native evaluator advances clocks at each episode/event; matched 100-episode chunk seeds.
       end=min(done+100,stop);row=evaluate(state,seq[done:end],seed=f'bank-clock:{seed}:{phase}:{done}',clock=clock,half_life=1000,local_half_lives=halves,environment=world);state=row['state'];done=end
       totals=[a+b for a,b in zip(totals,row['bank_tested'])];updates=[a+b for a,b in zip(updates,row['bank_cover_updates'])]
      scores=assess(state);entry=dict(phase=phase,world=world,episodes=done,scores=scores,bank_tested_since_checkpoint=totals,bank_updates_since_checkpoint=updates,permutations=[c['permutation'] for c in state['covers']],evidence_mass=[sum(map(sum,c['evidence'])) for c in state['covers']],evidence_counts=[c['evidence_count'] for c in state['covers']],cover_score_advantage_over_identity=[sum(c['evidence'][c['permutation'][j]][j]-c['evidence'][j][j] for j in range(len(c['permutation']))) for c in state['covers']]);history.append(entry)
      assert state['source']==initial['source'];write_json(cp,dict(candidate=state,history=history,phase=phase,episodes=done));write_json(directory/'history.json',history);write_json(out/'status.json',dict(status='running',seed=seed,condition=condition,clock=clock,phase=phase,episodes=done,pid=os.getpid(),elapsed=time.time()-started));print(seed,condition,clock,phase,done,scores,flush=True)
    results.append(dict(seed=seed,condition=condition,clock=clock,history=history));write_json(out/'results.json',results)
 assert Path(source).read_bytes()==raw;write_json(out/'summary.json',dict(status='completed',baseline=baseline,results=results,source_unchanged=True));write_json(out/'status.json',dict(status='completed',pid=os.getpid()));report(out)
def report(out):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 summary=read_z_artifact(out/'summary.json');cfg=read_z_artifact(out/'config.json');rows=summary['results'];lines=['# Native S+ bank-clock pilot','',f"One fixed seed-11 coherent bridge; {cfg['replicates']} interaction replays, not independent evolutionary seeds. {cfg['phase_episodes']:,} episodes per phase, phases; structures, bridge mappings and routing fixed. Only separate specialist global coverings adapt.",'','Baseline original success: '+format(summary['baseline']['original'],'.2%'),'', '| Condition | Clock | Final original success: mean ± replay SD |','|---|---|---:|']
 import statistics
 fig,axs=plt.subplots(1,2,figsize=(12,4),sharey=True)
 for ax,condition in zip(axs,['switching','stationary']):
  for clock in cfg['clocks']:
   group=[r for r in rows if r['condition']==condition and r['clock']==clock];vals=[r['history'][-1]['scores']['original'] for r in group];lines.append(f"| {condition} | {clock} | {statistics.mean(vals):.2%} ± {statistics.stdev(vals) if len(vals)>1 else 0:.2%} |")
   for idx,r in enumerate(group):
    x=[h['phase']*cfg['phase_episodes']+h['episodes'] for h in r['history']];y=[100*h['scores']['original'] for h in r['history']];ax.plot(x,y,alpha=.45,label=clock if idx==0 else None)
  ax.set_title(condition);ax.set_xlabel('Lifetime episodes');ax.grid(alpha=.2);ax.legend()
 axs[0].set_ylabel('Frozen original-world success (%)');fig.tight_layout();fig.savefig(out/'retention.png',dpi=150);plt.close(fig)
 lines+=['','Local decay ticks on tested feedback recipients, including zero-support events; inactive banks do not decay. Global decay ticks at every episode. Local half-lives use frozen-policy calibration; actual feedback volume can differ after adaptation. Every arm uses identical tasks and chunk seeds, but closed-loop RNG consumption may diverge.','', 'Frozen 2,000-episode evaluation sets are identical at every checkpoint. Evaluation changes no state. Evidence is not reset at environment switches.','', 'Reported score advantage over identity is a diagnostic contrast, not the minimum margin over all alternate coverings. This pilot does not include forced routing, incompatible environments, or bridge-input-correction arms. It cannot establish a causal coherence advantage. Full histories and adapted states are saved.']
 (out/'REPORT.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True);p.add_argument('--episodes',type=int,default=10000);p.add_argument('--replicates',type=int,default=3);p.add_argument('--grounding',type=int,default=0);a=p.parse_args();run(a.source,a.output,a.episodes,a.replicates,a.grounding)
