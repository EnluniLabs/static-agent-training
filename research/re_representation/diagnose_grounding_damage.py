"""Causal mapping ablation and fixed-trajectory covering diagnostic; no learning-rule changes."""
import copy,json,random,math,hashlib
from pathlib import Path
from static_agent_training.experimental.agent_s_bridge import AgentSBridge
from static_agent_training.experimental.agent_s_plus_bank_bridge import create,evaluate
from static_agent_training.experimental.agent_s_plus import AgentSPlus
from static_agent_training.experimental.agent_s_plus_kernels import fit_cover
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experimental.agent_s_experiment import grid
from static_agent_training.experiment import write_json

def main():
 run=Path(Path('runs/SPLUS_GROUNDED_BANK_CLOCK_CURRENT_RUN.txt').read_text().strip());ground=read_z_artifact(run/'grounded-state.json.gz');original=create(AgentSBridge.from_data(ground['source']));out=run/'grounding-diagnosis';out.mkdir(exist_ok=True);pool=grid(tuple(range(-20,21)),'left')+grid(tuple(range(-20,21)),'right');tasks=random.Random('bank-clock:held').choices(pool,k=2000)
 def score(state):
  row=evaluate(state,tasks,seed='bank-clock:frozen');return row['successes']/len(tasks)
 ablations={}
 for name in ['original','grounded','restore_inputs_only','restore_outputs_only','restore_both']:
  s=copy.deepcopy(original if name=='original' else ground)
  for i,b in enumerate(s['covers']):
   if name in ('restore_inputs_only','restore_both'):b['embedding']=copy.deepcopy(original['covers'][i]['embedding'])
   if name in ('restore_outputs_only','restore_both'):b['expectations']=copy.deepcopy(original['covers'][i]['expectations'])
  ablations[name]=score(s)
 print('ABLATIONS',ablations,flush=True)
 # Reconstruct learned weights directly from each original source and permutation.
 for c in ground['covers']:
  b=AgentSPlus.from_data(c);p=b.permutation
  assert b.embedding==[[r[0]]+[r[j+1] for j in p] for r in b.base.embedding]
  assert b.expectations==[[r[j] for j in p] for r in b.base.expectations]
 # Collect feedback from actual frozen execution; fit and test on distinct records.
 traces=evaluate(original,random.Random('diagnose:tasks').choices(pool,k=1000),seed='diagnose:trace',trace=True)['trace'];bybank=[[] for _ in original['covers']]
 bankmodels=[AgentSPlus.from_data(c) for c in original['covers']]
 for t in traces:
  if t['bank']<0 or t['mode']!='expectation' or t['observation'] is None or t['result'] is None:continue
  p=t['bank'];b=bankmodels[p];z=b.base.expectations[b.base.output_index[t['result']]];bybank[p].append((z,int(t['observation'],16)))
 def metrics(records,perm):
  nll=support=bits=correct=0
  for z,o in records:
   for j,i in enumerate(perm):
    y=(o>>(24-j-1))&1;v=z[i];loss=max(v,0)-v*y+math.log1p(math.exp(-abs(v)));nll+=loss;support+=max(0,math.log(2)-loss);bits+=1;correct+=(v>=0)==bool(y)
  return dict(nll_per_bit=nll/max(1,bits),positive_support_per_bit=support/max(1,bits),modal_bit_accuracy=correct/max(1,bits),bits=bits)
 fits=[];fixedstates={name:copy.deepcopy(original) for name in ['positive-support','nll','shuffled-positive-support']}
 for bank,records in enumerate(bybank):
  random.Random(11).shuffle(records);cut=len(records)//2;train,test=records[:cut],records[cut:];base=AgentSPlus.from_data(original['covers'][bank]);info=dict(bank=bank,records=len(records),identity_test=metrics(test,list(range(24))),fits={})
  for name in fixedstates:
   observations=[o for z,o in train]
   if name.startswith('shuffled'):random.Random(17).shuffle(observations)
   objective='nll' if name=='nll' else 'positive-support';fitted=fit_cover(base,[z for z,o in train],observations,objective=objective);fixedstates[name]['covers'][bank]=fitted.to_data();info['fits'][name]=dict(permutation=fitted.permutation,moved_coordinates=sum(i!=j for j,i in enumerate(fitted.permutation)),train=metrics(train,fitted.permutation),test=metrics(test,fitted.permutation))
  fits.append(info)
 scores={k:score(v) for k,v in fixedstates.items()};summary=dict(ablations=ablations,learned_permutations=[c['permutation'] for c in ground['covers']],grounded_evidence_counts=[c['evidence_count'] for c in ground['covers']],weight_changes_exactly_coordinate_permutations=True,fixed_trajectory_fits=fits,fixed_fit_goal_scores=scores,uniform_bit_nll=math.log(2),interpretation_limits='Fixed-record fit metrics concern frozen original trajectories; closed-loop trajectories change after remapping. Shuffling retains marginals but breaks event pairing. One candidate.')
 write_json(out/'diagnosis.json',summary);print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
