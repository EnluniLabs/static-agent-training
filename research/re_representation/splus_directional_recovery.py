"""Left-evolved S+: right-only exposure then left-only return, native clocks."""
import argparse,hashlib,json,random,os,time,statistics
from pathlib import Path
from static_agent_training.experimental.agent_s_plus import AgentSPlus,evaluate as frozen,retained
from static_agent_training.experimental.agent_s_plus_feedback_clock import evaluate
from static_agent_training.experimental.agent_s_experiment import grid
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experiment import write_json
MARKS=[0,100,500,1000,3000,5000,10000,20000,30000,50000,75000,100000]
def run(source,output,budget=100000,replays=3):
 source=Path(source);out=Path(output);out.mkdir(parents=True,exist_ok=True);raw=source.read_bytes();data=read_z_artifact(source);model=AgentSPlus.from_data(data.get('champion',data));assert model.adaptation=='none';tasks={s:grid(tuple(range(-20,21)),s) for s in ['left','right']};started=time.time()
 def assess(m):
  before=m.to_data();scores={}
  for side in ['left','right']:
   rows=[frozen(m,tasks[side],seed=81001+i,learning='off') for i in range(5)];scores[side]=sum(x['successes'] for x in rows)/(len(tasks[side])*5)
  scores['mixed']=(scores['left']+scores['right'])/2;assert before==m.to_data();return scores
 baseline=assess(model);cal=frozen(model,random.Random('direction:calibration').choices(tasks['left'],k=1000),seed=11,learning='off');local_half=max(1,cal['tested']);cfg=dict(source=str(source),sha256=hashlib.sha256(raw).hexdigest(),budget_per_phase=budget,interaction_replays=replays,conditions=['right_then_left','left_then_left'],clocks=['permanent','global','local'],half_life_episodes=1000,feedback_half_life=local_half,feedback_rate_calibration=cal['tested']/1000,learning='global positive-support S+ covering; structure and source unchanged',evolution=False,rewiring=False,assessment_episodes_per_direction=4100,original_cover='unchanged evolved source; identity permutation and zero initial evidence',matching='same directional task sequence and 1000-episode chunk seeds across clock arms; realized trajectories can diverge',baseline=baseline)
 write_json(out/'config.json',cfg);results=[]
 for seed in range(replays):
  for condition in cfg['conditions']:
   for clock in cfg['clocks']:
    directory=out/f'{condition}-{clock}-seed{seed}';directory.mkdir(exist_ok=True);cp=directory/'checkpoint.json.gz';m=AgentSPlus.from_data(model.to_data());history=[];phase=0;done=0
    if cp.exists():
     saved=read_z_artifact(cp);m=AgentSPlus.from_data(saved['candidate']);history=saved['history'];phase=saved['phase'];done=saved['episodes']
    for phase_index,side in enumerate(['right' if condition=='right_then_left' else 'left','left']):
     if phase_index<phase:continue
     if phase_index!=phase:phase=phase_index;done=0
     seq=random.Random(f'direction:{seed}:{phase}:tasks').choices(tasks[side],k=budget)
     for stop in sorted(set([n for n in MARKS if n<=budget]+[budget])):
      if any(x['phase']==phase and x['episodes']==stop for x in history):continue
      while done<stop:
       end=min(done+1000,stop);row=evaluate(m,seq[done:end],seed=f'direction:{seed}:{phase}:{done}',clock=clock,feedback_half_life=local_half);m=retained(row);done=end
      assert m.base.to_data()==model.base.to_data();scores=assess(m);history.append(dict(phase=phase,training_direction=side,episodes=done,scores=scores,evidence_count=m.evidence_count,evidence_mass=sum(map(sum,m.evidence)),permutation=m.permutation));write_json(cp,dict(candidate=m.to_data(),history=history,phase=phase,episodes=done));write_json(directory/'history.json',history);write_json(out/'status.json',dict(status='running',seed=seed,condition=condition,clock=clock,phase=phase,episodes=done,scores=scores,pid=os.getpid(),elapsed=time.time()-started));print(seed,condition,clock,phase,done,scores,flush=True)
    recovery=[x for x in history if x['phase']==1];first=lambda tol:next((x['episodes'] for x in recovery if x['scores']['left']>=baseline['left']-tol),None);results.append(dict(seed=seed,condition=condition,clock=clock,final=history[-1]['scores'],after_exposure=next(x['scores'] for x in history if x['phase']==0 and x['episodes']==budget),first_sampled_recovery=first(0),first_sampled_within_one_pp=first(.01),history=history));write_json(out/'results.json',results)
 assert source.read_bytes()==raw;write_json(out/'summary.json',dict(status='completed',baseline=baseline,results=results,source_unchanged=True));report(out);write_json(out/'status.json',dict(status='completed',pid=os.getpid()))
def report(out):
 d=read_z_artifact(out/'summary.json');lines=['# Left S+ specialist: right exposure and left recovery','',f"Initial frozen left: {d['baseline']['left']:.2%}; right: {d['baseline']['right']:.2%}.",'','| Condition | Clock | Left after exposure | Left after return | Right after return |','|---|---|---:|---:|---:|']
 for condition in ['right_then_left','left_then_left']:
  for clock in ['permanent','global','local']:
   group=[x for x in d['results'] if x['condition']==condition and x['clock']==clock];avg=lambda key,side:statistics.mean(x[key][side] for x in group);lines.append(f"| {condition} | {clock} | {avg('after_exposure','left'):.2%} | {avg('final','left'):.2%} | {avg('final','right'):.2%} |")
 lines+=['','Three interaction replay seeds from one evolved candidate, not independent evolutionary seeds. Only S+ global coordinate coverings adapt. No rewiring, oracle mappings, evolution or structural updates. Frozen exhaustive directional task grids use five replay seeds (4,100 episodes per side). Recovery times are sampled checkpoint crossings, with unrecovered cases censored at 100,000 episodes.']
 (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True);p.add_argument('--budget',type=int,default=100000);p.add_argument('--replays',type=int,default=3);a=p.parse_args();run(a.source,a.output,a.budget,a.replays)
