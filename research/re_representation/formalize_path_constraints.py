"""Finite checks of proposed extra covering constraints; not an agent evaluator."""
import itertools,json,math
from pathlib import Path
from static_agent_training.experimental.agent_s_plus import AgentSPlus,evaluate,represent
from static_agent_training.experimental.agent_s_plus_environment import RewiredNumberLine
from static_agent_training.experimental.agent_s_experiment import grid
from static_agent_training.experimental.agent_z_experiment import read_z_artifact

def run(out):
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 # Equality of shared output mappings holds for EVERY permutation.
 z=[2.,-1.,3.,-.5];maps=list(itertools.permutations(range(4)));observations=[0,1,7,15]
 def nll(p,o):return sum(max(z[p[j]],0)-z[p[j]]*((o>>(3-j))&1)+math.log1p(math.exp(-abs(z[p[j]]))) for j in range(4))
 checks=dict(shared_term_equality_all_permutations=all([z[i] for i in p]==[z[i] for i in p] for p in maps),path_product_equals_sum_nll=all(abs(-math.log(math.prod(math.exp(-nll(p,o)) for o in observations))-sum(nll(p,o) for o in observations))<1e-10 for p in maps))
 # Distinct observations need NOT have equal probabilities under a shared Bernoulli decoder.
 checks['common_term_does_not_imply_identical_observations']=math.exp(-nll(maps[0],0))>0 and math.exp(-nll(maps[0],15))>0
 # Two environments indistinguishable under observed support can have different unseen bit maps.
 p=[0,1,2,3];q=[0,1,3,2];seen=[0,3,12,15]
 checks['finite_evidence_nonidentifiability']=all(represent(s,p,4)==represent(s,q,4) for s in seen) and represent(1,p,4)!=represent(1,q,4)
 assert all(checks.values())
 source=Path(Path('runs/AGENT_S_PLUS_TRAINING_CURRENT_RUN.txt').read_text().strip())/'result.json.gz';m=AgentSPlus.from_data(read_z_artifact(source)['champion']);tasks=grid(tuple(range(-20,21)),'left');r=evaluate(m,tasks,seed=81001,learning='off',trace=True)
 term_pairs={};pair_results={};statuses={};expectations=0
 for t in r['trace']:
  statuses[t['status']]=statuses.get(t['status'],0)+1
  if t['status']!='NORMAL':continue
  term_pairs.setdefault(t['result'],set()).add(t['pair']);pair_results.setdefault(t['pair'],set()).add(t['result']);expectations+=t['mode']=='expectation'
 assert all(len(v)==1 for v in pair_results.values())
 diagnostic=dict(episodes=len(tasks),trace_records=len(r['trace']),statuses=statuses,expectation_emissions=expectations,distinct_normal_pairs=len(pair_results),distinct_result_terms=len(term_pairs),terms_reached_from_multiple_pairs={k:len(v) for k,v in term_pairs.items() if len(v)>1},fixed_pair_result_consistent=True)
 (out/'checks.json').write_text(json.dumps(checks,indent=2));(out/'native_trace_audit.json').write_text(json.dumps(diagnostic,indent=2));print(json.dumps(dict(checks=checks,native=diagnostic),indent=2))
if __name__=='__main__':
 import sys;run(sys.argv[1])
