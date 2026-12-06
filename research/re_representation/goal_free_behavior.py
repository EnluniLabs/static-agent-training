"""Isolated native no-goal diagnostic; historical evaluator sources stay unchanged."""
import ctypes as c,json,random,shutil,subprocess,hashlib,math
from pathlib import Path
from datetime import datetime
from collections import Counter
from static_agent_training.experimental.agent_s_plus import AgentSPlus,evaluate,retained
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experimental import agent_s_plus_kernels as kernels
from static_agent_training.experiment import write_json

def main():
 out=Path('runs')/('splus-goal-free-learning-'+datetime.now().strftime('%Y%m%d-%H%M%S'));out.mkdir();native=out/'native';native.mkdir()
 source=Path('static_agent_training/native')
 for p in source.iterdir():
  if p.suffix in ('.cpp','.hpp','.h'):shutil.copy2(p,native/p.name)
 p=native/'evaluate_agent_z.cpp';s=p.read_text();changes=[('bool success() const { return position == goal; }','bool success() const { return false; }'),('int value = (point < -20 || point > 20) ? 2 : int(point == goal);','int value = (point < -20 || point > 20) ? 2 : 0;'),('(encode(goal-position)<<8)','(0<<8)'),('(((goal-position) & 255) << 8)','(0 << 8)')]
 for a,b in changes:
  assert s.count(a)==1,(a,s.count(a));s=s.replace(a,b)
 p.write_text(s)
 sp=native/'evaluate_agent_s_plus.cpp';code=sp.read_text();needle='++tested;correct+=rec.mismatches==0;';assert code.count(needle)==1;code='static double diagnostic_nll=0;\n'+code.replace(needle,needle+'for(int j=0;j<bits;++j)diagnostic_nll+=empirical_loss(expectations[rec.result*bits+j],measured[j]);');code+='\nextern \"C\" double goal_free_nll(){return diagnostic_nll;}\nextern \"C\" void goal_free_reset(){diagnostic_nll=0;}\n';sp.write_text(code)
 original_lib=kernels.library();libpath=out/'goal-free.so';subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(native/'evaluate_agent_s_plus.cpp'),'-o',str(libpath)],check=True)
 lib=c.CDLL(str(libpath.resolve()));lib.sp_evaluate.argtypes=original_lib.sp_evaluate.argtypes;lib.sp_evaluate.restype=c.c_int;lib.goal_free_nll.restype=c.c_double;kernels.library=lambda:lib
 new=Path(Path('runs/AGENT_S_PLUS_SELF_SCORED_CURRENT_RUN.txt').read_text().strip());old=Path(Path('runs/AGENT_S_PLUS_MULTISEED_CURRENT_RUN.txt').read_text().strip())/'seed-11/left'
 starts=list(range(-20,21))*25;random.Random(55019).shuffle(starts);tasks=[(s,0) for s in starts] # goal argument ignored by patched world
 config=dict(generation=740,episodes=len(tasks),starts=starts,learning='global',environment='no goal: position plus ordinary neighbors and walls; zero displacement field; no success termination',round_limit=64,action_limit=12,seed=55020,source_paths=[str(new/'snapshots/00740.json.gz'),str(old/'snapshots/00740.json.gz')],original_sources_unchanged=True)
 write_json(out/'config.json',config);summaries={}
 for label,run in [('self-scored',new),('goal-only',old)]:
  src=run/'snapshots/00740.json.gz';before=src.read_bytes();m=AgentSPlus.from_data(read_z_artifact(src));lib.goal_free_reset();r=evaluate(m,tasks,seed=55020,learning='global',trace=True,return_state=True);t=r.pop('trace');adapted=retained(r);write_json(out/(label+'-adapted.json.gz'),adapted.to_data());write_json(out/(label+'-trace.json.gz'),t)
  by={i:[] for i in range(len(tasks))}
  for row in t:by[row['episode']].append(row)
  moves=m.base.world().actions;actions=Counter();episodes=[]
  for i,rows in by.items():
   last=starts[i];positions={last};directions=[];counts=[]
   for row in rows:
    pos=row['position'];positions.add(pos)
    if pos!=last:directions.append(1 if pos>last else -1)
    last=pos
    if row['mode']=='action':actions[moves[bytes([int(row['signal'],16)&255])]]+=1
   episodes.append(dict(start=starts[i],end=last,displacement=last-starts[i],visited=len(positions),boundary=bool({-20,20}&positions),reversals=sum(a!=b for a,b in zip(directions,directions[1:])),actions=max((x['actions'] for x in rows),default=0),rounds=len(set(x['round'] for x in rows)),tested=sum(x['observation'] is not None for x in rows)))
  def aggregate(es):
   n=len(es);return dict(episodes=n,mean_displacement=sum(x['displacement'] for x in es)/n,mean_end=sum(x['end'] for x in es)/n,mean_actions=sum(x['actions'] for x in es)/n,mean_rounds=sum(x['rounds'] for x in es)/n,mean_observed_positions=sum(x['visited'] for x in es)/n,boundary_fraction=sum(x['boundary'] for x in es)/n,mean_reversals=sum(x['reversals'] for x in es)/n,no_actions_fraction=sum(x['actions']==0 for x in es)/n,end_left_fraction=sum(x['end']<x['start'] for x in es)/n,end_right_fraction=sum(x['end']>x['start'] for x in es)/n,end_unchanged_fraction=sum(x['end']==x['start'] for x in es)/n)
  nll=lib.goal_free_nll();coverage=sum(x['tested']>0 for x in episodes)/len(episodes);likelihood=math.exp(-nll/(24*r['tested'])) if r['tested'] else 0
  summary=dict(expectation_score=coverage*likelihood,per_bit_likelihood=likelihood,nll_per_bit=nll/max(1,24*r['tested']),prediction_coverage=coverage,exact_accuracy=r['correct']/max(1,r['tested']),all=aggregate(episodes),first_205=aggregate(episodes[:205]),last_205=aggregate(episodes[-205:]),action_emission_counts=dict(sorted(actions.items())),stats={k:v for k,v in r.items() if k!='state'},changed_coordinates=sum(a!=b for a,b in enumerate(adapted.permutation)),final_permutation=adapted.permutation,original_unchanged=src.read_bytes()==before)
  assert summary['original_unchanged'] and adapted.base.to_data()==m.base.to_data();write_json(out/(label+'-episodes.json'),episodes);write_json(out/(label+'-summary.json'),summary);summaries[label]=summary;print(label,json.dumps(summary),flush=True)
 write_json(out/'summary.json',summaries);Path('runs/GOAL_FREE_BEHAVIOR_CURRENT.txt').write_text(str(out.resolve())+'\n');print('OUTPUT',out,flush=True)
if __name__=='__main__':main()
