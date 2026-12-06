"""Native S+ return-learning diagnosis; no bridge, no changes to learning rules."""
import argparse,json,random,hashlib,time,math
from pathlib import Path
from static_agent_training.experimental.agent_s_plus import AgentSPlus,evaluate,retained,represent
from static_agent_training.experimental.agent_s_plus_kernels import fit_cover
from static_agent_training.experimental.agent_s_plus_environment import RewiredNumberLine
from static_agent_training.experimental.agent_s_experiment import grid
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experiment import write_json

CHECKPOINTS=[0,100,500,1000,3000,5000,10000,20000,30000,50000,75000,100000,150000,200000,300000]
def inverse(p):return [p.index(j) for j in range(len(p))]
def with_map(m,p,clear=False):
 d=m.to_data();d.update(permutation=list(p),embedding=[[r[0]]+[r[i+1] for i in p] for r in m.base.embedding],expectations=[[r[i] for i in p] for r in m.base.expectations])
 if clear:d.update(evidence=[[0.]*m.width for _ in range(m.width)],evidence_count=0)
 return AgentSPlus.from_data(d)
def run(output,source,seeds=(11,23,37,51,71)):
 output=Path(output);output.mkdir(parents=True,exist_ok=True);source=Path(source).resolve();raw=source.read_bytes();adapted=AgentSPlus.from_data(read_z_artifact(source));original=adapted.reset_covering();base=original.base.to_data();env=RewiredNumberLine.create();identity=list(range(original.width));tasks=grid(tuple(range(-20,21)),'left');eval_seeds=list(range(81001,81006));cache={}
 cfg=dict(source=str(source),source_sha256=hashlib.sha256(raw).hexdigest(),seeds=list(seeds),checkpoints=CHECKPOINTS,environment='original left -20..20',evaluation_episodes=4100,evaluation_seeds=eval_seeds,backend='native CPU',arms=['retained_evidence','cleared_evidence_same_map','same_world_original'],budget_return=300000,budget_same_world=100000,source_rewired_episodes=100000)
 if (output/'config.json').exists():assert json.loads((output/'config.json').read_text())==cfg
 write_json(output/'config.json',cfg)
 def assess(m,world='original'):
  key=(tuple(m.permutation),str(world))
  if key not in cache:
   state=m.to_data();rows=[evaluate(m,tasks,seed=s,learning='off',environment=world) for s in eval_seeds];assert state==m.to_data();cache[key]=sum(x['successes'] for x in rows)/4100
  return cache[key]
 baseline=assess(original);oracle=with_map(original,env.permutation)
 # Exact physical/sensory equivalence check across all possible 24-bit basis vectors.
 assert all(represent(represent(1<<j,env.permutation,24),inverse(env.permutation),24)==1<<j for j in range(24))
 checks=dict(baseline=baseline,adapted_original=assess(adapted),adapted_rewired=assess(adapted,env),oracle_rewired=assess(oracle,env),inverse_adapted_original=assess(with_map(original,inverse(adapted.permutation))),identity_original=assess(with_map(adapted,identity)),learned_permutation=adapted.permutation,known_environment_permutation=list(env.permutation),learned_inverse=inverse(adapted.permutation),learned_truth_matches=sum(a==b for a,b in zip(adapted.permutation,env.permutation)),inverse_roundtrip_verified=True,absolute_map_not_incremental=True)
 write_json(output/'validation.json',checks)
 # Diagnose objective with FIXED trajectories, without grading actions not executed.
 diagnostic=[]
 for name,m,world in [('original_policy_original',original,'original'),('adapted_policy_original',adapted,'original'),('adapted_policy_rewired',adapted,env)]:
  row=evaluate(m,random.Random('fixed-diagnostic').choices(tasks,k=1000),seed='fixed-diagnostic:replay',learning='off',environment=world,trace=True)
  logits=[];observations=[];bit_correct=bits=0;nll=0.
  for t in row['trace']:
   if t['mode']!='expectation' or t['observation'] is None or t['result'] is None:continue
   z=m.base.expectations[m.base.output_index[t['result']]];obs=int(t['observation'],16);logits.append(z);observations.append(obs)
   for j,v in enumerate(m.expectations[m.base.output_index[t['result']]]):
    y=(obs>>(m.width-j-1))&1;nll+=max(v,0)-v*y+math.log1p(math.exp(-abs(v)));bit_correct+=(v>=0)==bool(y);bits+=1
  fits={}
  for objective in ['positive-support','nll']:
   clean=AgentSPlus(m.base);fitted=fit_cover(clean,logits,observations,objective=objective)
   scores=lambda p:sum(fitted.evidence[p[j]][j] for j in range(m.width))/max(1,fitted.evidence_count)
   fits[objective]=dict(permutation=fitted.permutation,identity_matches=sum(i==v for i,v in enumerate(fitted.permutation)),identity_objective=scores(identity),selected_objective=scores(fitted.permutation),current_objective=scores(m.permutation),original_score=assess(fitted),count=fitted.evidence_count)
  diagnostic.append(dict(name=name,episodes=1000,tested=row['tested'],correct=row['correct'],bit_accuracy=bit_correct/max(bits,1),nll_per_bit=nll/max(bits,1),uniform_nll=math.log(2),fits=fits))
 write_json(output/'fixed_trajectory_diagnostics.json',diagnostic)
 results=[]
 for seed in seeds:
  seq=random.Random(f'linear-return:{seed}:tasks').choices(tasks,k=300000)
  for arm in cfg['arms']:
   directory=output/f'{arm}-seed{seed}';directory.mkdir(exist_ok=True);cp=directory/'checkpoint.json.gz';done=0;history=[]
   model=original if arm=='same_world_original' else with_map(adapted,adapted.permutation,clear=arm=='cleared_evidence_same_map')
   if cp.exists():
    saved=read_z_artifact(cp);model=AgentSPlus.from_data(saved['candidate']);done=saved['episodes'];history=saved['history']
   horizon=100000 if arm=='same_world_original' else 300000
   for stop in [n for n in CHECKPOINTS if n<=horizon]:
    if history and stop<=done:continue
    while done<stop:
     end=min(done+1000,stop);row=evaluate(model,seq[done:end],seed=f'linear-return:{seed}:replay:{done}',learning='global',environment='original',return_state=True);model=retained(row);done=end
    score=assess(model);entry=dict(episodes=stop,success=score,change_pp=(score-baseline)*100,identity_matches=sum(j==v for j,v in enumerate(model.permutation)),permutation=model.permutation,evidence_count=model.evidence_count)
    history.append(entry);write_json(directory/'history.json',history);write_json(cp,dict(candidate=model.to_data(),episodes=done,history=history));write_json(directory/f'candidate-{done:06d}.json.gz',model.to_data());write_json(output/'status.json',dict(seed=seed,arm=arm,episodes=done,score=score));print(seed,arm,done,score,entry['identity_matches'],flush=True)
   assert model.base.to_data()==base
   recovered=[x['episodes'] for x in history if x['success']>=baseline]
   within1=[x['episodes'] for x in history if x['success']>=baseline-.01]
   results.append(dict(seed=seed,arm=arm,first_exact_recovery=min(recovered) if recovered else None,first_within_one_pp=min(within1) if within1 else None,final=history[-1]['success'],best=max(x['success'] for x in history),history=history));write_json(output/'results.json',results)
 assert source.read_bytes()==raw
 write_json(output/'summary.json',dict(baseline=baseline,validation=checks,results=results,source_unchanged=True,structure_and_base_unchanged=True,status='completed'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True);a=p.parse_args();run(a.output,a.source)
