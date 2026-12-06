"""Read-only native mechanism diagnostics; production learning rules unchanged."""
import ctypes as c,json,math,random,hashlib
from collections import Counter
from pathlib import Path
from static_agent_training.initialize import I,K,pair_id,term_id
from static_agent_training.experimental.agent_s import AgentS,evaluate as single
from static_agent_training.experimental.agent_s_kernels import library
from static_agent_training.experimental.agent_s_bridge import AgentSBridge,evaluate,retain_lifetime,identity
from static_agent_training.experimental.agent_s_plus_environment import RewiredNumberLine
from static_agent_training.experimental.agent_s_experiment import grid
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experiment import write_json

def clone_s(model,result):
 data=model.to_data();data.update(embedding=result['embedding'],expectations=result['expectations']);return AgentS.from_data(data)
def activation_probabilities(model,signal,region=0):
 lib=library();f=lib.z_embedding;D=c.POINTER(c.c_double);f.argtypes=[c.c_int]*4+[D]*3;f.restype=None
 rows=(c.c_double*(len(model.ids)*(model.width+1)))(*(v for row in model.embedding for v in row));values=(c.c_double*model.width)(*((signal>>(model.width-j-1))&1 for j in range(model.width)));out=(c.c_double*len(model.ids))();f(len(model.ids),model.width,region,model.regions,rows,values,out);return list(out)
def toy(failure=True,learning='input'):
 omega=('abs',('app',('var',0),('var',0)));bad=(omega,omega) if failure else (I,K);pairs={pair_id(I,I):(I,I),pair_id(*bad):bad};terms={term_id(t):t for pair in pairs.values() for t in pair};qgood=pair_id(I,I);z=math.log(.99/.01)
 model=AgentS(pairs,[[math.log(4) if q==qgood else 0.]+[0.]*8 for q in sorted(pairs)],[[(-z if j<7 else z) if t==term_id(I) else (z if j<7 else -z) for j in range(8)] for t in sorted(terms)],[[0.]*9 for _ in terms],[[-1000.] for _ in terms],terms=terms,width=8,balanced_input=False,regions=1,reduction_budget=1)
 original=model.to_data();q=model.index[qgood];history=[dict(episodes=0,probability_good=activation_probabilities(model,1)[q])];done=0
 for endpoint in [100,300,1000,3000,10000,30000]:
  r=single(model,[(0,1)]*(endpoint-done),seed=f'input-objective-toy:{done}:7',learning=learning,rate=.05,round_limit=1,return_weights=True);model=clone_s(model,r);done=endpoint;history.append(dict(episodes=done,probability_good=activation_probabilities(model,1)[q],prediction_events_in_block=r['tested'],prediction_exact_accuracy=r['correct']/r['tested'] if r['tested'] else None,invalid_executions=r['budget_failures']))
 assert model.expectations==original['expectations']
 return dict(failure_branch=failure,learning=learning,good_prediction_bit_probability=.99,good_mean_nll=-math.log(.99),invalid_branch_has_no_empirical_update=failure,history=history)

def physical_trace(result):return [(e['episode'],e['round'],e['bank'],e['region'],e['pair'],e['next_pair'],e['status'],e['mode'],e['signal'] if e['mode']=='action' else None,e['position'],e['actions']) for e in result['trace']]
def compact(model,tasks,environment):
 result=evaluate(model,tasks,seed=71,learning='off',environment=environment,trace=True);events=result['trace'];episodes={}
 for e in events:episodes.setdefault(e['episode'],[]).append(e)
 internal=[e for e in events if e['kind']=='internal'];tested=[e for e in events if e['observation'] is not None];loss=0.
 for e in tested:
  row=model.parents[e['bank']].expectations[model.parents[e['bank']].output_index[e['result']]];obs=int(e['observation'],16)
  for j,z in enumerate(row):loss+=max(z,0)-z*((obs>>(model.width-j-1))&1)+math.log1p(math.exp(-abs(z)))
 counts=Counter((e['status'],e['pair']) for e in internal)
 report=dict(success=result['successes']/len(tasks),actions_per_episode=result['actions']/len(tasks),tests_per_episode=result['tested']/len(tasks),zero_action_episodes=sum(not any(e['actions'] for e in events) for events in episodes.values()),episodes=len(tasks),internal_failures=sum(e['status']!='NORMAL' for e in internal),internal_attempts=len(internal),top_internal=[dict(status=k[0],pair=k[1],count=v) for k,v in counts.most_common(3)],mean_prediction_nll=loss/(len(tested)*model.width) if tested else None)
 return report,result

def run(source_experiment,output):
 source_experiment=Path(source_experiment).resolve();output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True);cfg=json.loads((source_experiment/'config.json').read_text());source=Path(cfg['source']);payload=source.read_bytes();original=AgentSBridge.from_data(read_z_artifact(source));adapted=AgentSBridge.from_data(read_z_artifact(source_experiment/'adapted-candidate.json.gz'));spec=RewiredNumberLine.create();tasks=random.Random(71).choices(grid(tuple(range(-20,21)),'mixed'),k=1000)
 write_json(output/'config.json',dict(source=str(source),source_sha256=hashlib.sha256(payload).hexdigest(),adapted_experiment=str(source_experiment),replays_seed=71,tasks=1000,learning_during_diagnostics='off',learning_rule_changed=False))
 report={'toy':{}}
 for name,failure,mode in [('failure_available',True,'input'),('frozen_control',True,'off'),('both_predictions_valid',False,'input')]:
  report['toy'][name]=toy(failure,mode);write_json(output/'results.json',report)
 print('TOYS',json.dumps({k:v['history'][-1] for k,v in report['toy'].items()}),flush=True)
 # Reset individual learned input tables in adapted state; never alter source files.
 reset_controller=adapted.to_data();reset_controller['controller']['embedding']=[r[:] for r in original.embedding]
 reset_banks=adapted.to_data()
 for i,p in enumerate(reset_banks['parents']):p['embedding']=[r[:] for r in original.parents[i].embedding]
 reset_banks['parent_ids']=[identity(AgentS.from_data(p)) for p in reset_banks['parents']]
 variants={'original':original,'adapted':adapted,'restore_controller_input':AgentSBridge.from_data(reset_controller),'restore_bank_inputs':AgentSBridge.from_data(reset_banks)};report['real_agent']={}
 for name,model in variants.items():
  record,_=compact(model,tasks,spec);report['real_agent'][name]=record
  invalid=[i for i,status in enumerate(model.core.plan['status']) if status!=0];mass=[]
  for task in tasks:
   signal=int.from_bytes(spec.world().reset(task),'big');p=activation_probabilities(model.core,signal);mass.append(sum(p[i] for i in invalid))
  record['mean_initial_controller_mass_on_failed_pairs']=sum(mass)/len(mass)
 write_json(output/'results.json',report);print('COMPONENTS',json.dumps(report['real_agent']),flush=True)
 # Perturb only expectation decoder rows. With learning off these should have
 # no causal influence on actions/fitness under explicit emission modes.
 baseline,base_trace=compact(original,tasks,'original');neutral=[]
 for label in ['uniform','negated']:
  data=original.to_data()
  for p in data['parents']:p['expectations']=[[0. if label=='uniform' else -v for v in row] for row in p['expectations']]
  data['parent_ids']=[identity(AgentS.from_data(p)) for p in data['parents']];changed=AgentSBridge.from_data(data);metrics,traces=compact(changed,tasks,'original');same=physical_trace(base_trace)==physical_trace(traces)
  neutral.append(dict(change=label,physical_trace_identical=same,before=baseline,after=metrics))
  assert same,'Decoder unexpectedly affects frozen physical execution'
 report['decoder_fitness_invariance']=neutral
 assert source.read_bytes()==payload
 write_json(output/'results.json',report)
 lines=['# Agent S input-learning collapse diagnostic','','Production learning rules were not changed. All real-agent probes are native and frozen.','', '## Minimal causal counterexample','', '| Condition | Initial good-route probability | After 30,000 episodes |','|---|---:|---:|']
 for name,value in report['toy'].items():lines.append(f"| {name} | {value['history'][0]['probability_good']:.6f} | {value['history'][-1]['probability_good']:.6f} |")
 lines+=['','The good route predicts the actual sensory bit correctly with probability 0.99 on every bit. Its NLL remains positive. The failure route produces no prediction and receives no update. With one choice and one possible prediction per episode, no pooling or stale eligibility is needed for this failure. The objective J(p)=p*(-log .99) is minimized at p=0 when the alternative has zero recorded cost. If both alternatives must predict and the second is wrong, the same native input rule instead favors the better predictor.','', '## Real-agent component interventions','', '| State | Success | Moves/episode | Tests/episode | Initial failed-pair mass |','|---|---:|---:|---:|---:|']
 for name,row in report['real_agent'].items():lines.append(f"| {name} | {row['success']:.2%} | {row['actions_per_episode']:.3f} | {row['tests_per_episode']:.3f} | {row['mean_initial_controller_mass_on_failed_pairs']:.2%} |")
 lines+=['','## Predictor calibration and selection','',f"The original frozen decoder's mean per-bit NLL on original-world feedback is {baseline['mean_prediction_nll']}; an uninformative Bernoulli predictor has NLL log(2)={math.log(2)}. Replacing every expectation decoder with uniform or negated logits leaves the entire physical execution trace identical. Consequently, navigation selection with lifetime learning off did not directly constrain these decoders to make accurate predictions. A good navigation score does not establish a calibrated empirical critic.",'', '## Interpretation','', 'There is a direct zero-evidence escape in the implemented empirical-cost objective. Freezing output embeddings cannot remove it. An unreliable frozen predictor is a second problem. A correction must address both; reducing the learning rate or freezing additional parameters does not remove the zero-cost optimum. Coherence, shared-term outputs and pooling are not sufficient diagnoses of this particular objective failure.','', 'No new penalty, reward, mask, baseline, or posterior update was installed. Decide the intended handling of invalid/nonpredicting hypotheses and establish a calibrated original prediction covering before selecting a replacement correction. The full result JSON preserves every diagnostic and measurement.']
 (output/'REPORT.md').write_text('\n'.join(lines)+'\n');print('DONE',output,flush=True)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--source-experiment',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();run(a.source_experiment,a.output)
