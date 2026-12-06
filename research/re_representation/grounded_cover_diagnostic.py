"""Empirically ground term decoders; isolate lack of reference constraints.
Diagnostic copies only. Native execution, no structure or motor/gate mutation.
"""
import json,random,math,argparse
from pathlib import Path
from static_agent_training.experimental.agent_s_plus import AgentSPlus,evaluate,retained
from static_agent_training.experimental.agent_s import AgentS
from static_agent_training.experimental.agent_s_experiment import grid
from static_agent_training.experimental.agent_s_plus_environment import RewiredNumberLine
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experimental.agent_s_plus_kernels import fit_cover
from static_agent_training.experiment import write_json

def tests_from(model,row):
 result=[]
 for t in row['trace']:
  if t['mode']=='expectation' and t['observation'] is not None and t['result'] is not None:
   result.append((model.base.output_index[t['result']],int(t['observation'],16)))
 return result

def run(output):
 out=Path(output);out.mkdir(parents=True,exist_ok=True);source=Path(Path('runs/AGENT_S_PLUS_TRAINING_CURRENT_RUN.txt').read_text().strip())/'result.json.gz';raw=source.read_bytes();m=AgentSPlus.from_data(read_z_artifact(source)['champion']);tasks=grid(tuple(range(-20,21)),'left');env=RewiredNumberLine.create();rng=random.Random(2907)
 config=dict(source=str(source),calibration_episodes=10000,validation_episodes=2000,phases=['rewired','return-original'],episodes_per_phase=100000,seeds=[11,23],objectives=['positive-support','nll'],diagnostic_only=True,structure_frozen=True,learning_targets='actual observation conditional on actually reached result term',no_goal_targets=True,paired_world_observations_used=False,backend='native CPU')
 write_json(out/'config.json',config)
 reference=evaluate(m,rng.choices(tasks,k=10000),seed='ground-reference',trace=True,learning='off');records=tests_from(m,reference);counts=[0]*len(m.term_ids);ones=[[0]*m.width for _ in m.term_ids]
 for c,o in records:
  counts[c]+=1
  for j in range(m.width):ones[c][j]+=(o>>(m.width-1-j))&1
 data=m.base.to_data()
 # Beta(1/2,1/2) smoothing; no estimates for unobserved result terms.
 for c,n in enumerate(counts):
  if n:data['expectations'][c]=[math.log((v+.5)/(n-v+.5)) for v in ones[c]]
 grounded=AgentSPlus(AgentS.from_data(data));write_json(out/'grounded-reference-candidate.json.gz',grounded.to_data())
 validation_tasks=rng.choices(tasks,k=2000);a=evaluate(m,validation_tasks,seed='ground-validation',trace=True,learning='off');b=evaluate(grounded,validation_tasks,seed='ground-validation',trace=True,learning='off')
 def projection(r):return [[t[k] for k in ['episode','round','region','pair','result','next_pair','status','position','actions','mode','beta_steps','budget_before','budget_after','pooled_chains']]+[t['signal'] if t['mode']=='action' else None] for t in r['trace']]
 assert projection(a)==projection(b),'Decoder grounding changed physical/structural execution'
 def loss(model,row):
  rs=tests_from(model,row);total=0
  for c,o in rs:
   total+=sum(max(v,0)-v*((o>>(model.width-1-j))&1)+math.log1p(math.exp(-abs(v))) for j,v in enumerate(model.expectations[c]))
  return total/max(1,len(rs)*model.width)
 diag=dict(observed_terms=sum(n>0 for n in counts),total_terms=len(counts),counts=counts,tests=len(records),physical_trace_exact=True,validation_original_nll=loss(m,a),validation_grounded_nll=loss(grounded,b))
 for label,model,row in [('raw',m,a),('grounded',grounded,b)]:
  rs=tests_from(model,row)
  for objective in ['positive-support','nll']:
   fit=fit_cover(model, [model.base.expectations[c] for c,o in rs],[o for c,o in rs],objective=objective)
   diag[label+'_'+objective+'_identity_matches']=sum(i==v for i,v in enumerate(fit.permutation))
 write_json(out/'grounding-validation.json',diag);print('GROUNDING',diag,flush=True)
 def assess(model,world):
  rows=[evaluate(model,tasks,seed=s,environment=world,learning='off') for s in range(81001,81006)];return sum(r['successes'] for r in rows)/4100
 allrows=[]
 for seed in config['seeds']:
  for objective in config['objectives']:
   model=AgentSPlus.from_data(grounded.to_data());mode='global' if objective=='positive-support' else 'global-legacy';directory=out/f'{objective}-seed{seed}';directory.mkdir(exist_ok=True);history=[]
   for phase,world in [('rewired',env),('return-original','original')]:
    seq=random.Random(f'ground:{phase}:{seed}').choices(tasks,k=100000);done=0
    for stop in [0,100,500,1000,3000,10000,30000,100000]:
     while done<stop:
      end=min(done+1000,stop);r=evaluate(model,seq[done:end],seed=f'ground:{phase}:{seed}:{done}',environment=world,learning=mode,return_state=True);model=retained(r);done=end
     row=dict(seed=seed,objective=objective,phase=phase,episodes=done,original=assess(model,'original'),rewired=assess(model,env),identity_matches=sum(i==v for i,v in enumerate(model.permutation)),rewiring_matches=sum(i==v for i,v in zip(env.permutation,model.permutation)),permutation=model.permutation)
     history.append(row);allrows.append(row);write_json(directory/'history.json',history);write_json(directory/'checkpoint.json.gz',dict(candidate=model.to_data(),phase=phase,episodes=done));write_json(out/'results.json',allrows);print(row,flush=True)
    write_json(directory/(phase+'-candidate.json.gz'),model.to_data())
 assert source.read_bytes()==raw
 write_json(out/'summary.json',dict(status='completed',validation=diag,source_unchanged=True,rows=allrows))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('output');run(p.parse_args().output)
