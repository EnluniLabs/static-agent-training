"""Small native S+ re-representation pilot; preserves its Agent S source."""
import argparse,hashlib,json,random,time
from pathlib import Path
from .agent_s import AgentS
from .agent_s_plus import AgentSPlus,evaluate,retained
from .agent_s_experiment import build,grid,sample
from .agent_z_experiment import read_z_artifact
from ..evolution import TrainingConfig,partitions
from ..structure_profiles import apply_structure_arguments
from ..initialize import generate_term
from ..mutation import mutate_seed_pairs
from ..experiment import write_json

def scratch(config,environment_map,tasks,seed):
 rng=random.Random(seed);members=[]
 for _ in range(8):
  seeds=[(generate_term(rng,config.mutation.generator),generate_term(rng,config.mutation.generator)) for _ in range(config.initial_pairs)];budgets=[config.chain_budget]*len(seeds);m,stops=build(seeds,budgets,rng,config);members.append((m,seeds,budgets,stops))
 history=[];actions=0
 for generation in range(4):
  batch=tasks[generation*128:generation*128+16];results=[evaluate(AgentSPlus(m),batch,seed=f'splus:scratch:{seed}:{generation}',environment_permutation=environment_map) for m,*_ in members];actions+=sum(r['actions'] for r in results);ranks=sorted(range(8),key=lambda j:-results[j]['successes']);champion=members[ranks[0]][0];history.append(dict(generation=generation+1,best=results[ranks[0]]['successes']/len(batch)))
  if generation==3:break
  pool=[members[j] for j in ranks[:2]];children=[pool[0]]
  for _ in range(7):
   parent,seeds,budgets,stops=rng.choice(pool);mut=config.mutation;prob=dict(subtree=mut.subtree_probability,term=mut.term_probability,insert=mut.insertion_probability,delete=mut.deletion_probability);selected={k:rng.random()<p for k,p in prob.items()};newseeds,newbudgets,_=mutate_seed_pairs(seeds,budgets,config=mut,selected=selected,seeds={k:rng.getrandbits(64) for k in prob});m,end=build(newseeds,newbudgets,rng,config,parent=parent,mutate_weights=rng.random()<mut.weight_probability);children.append((m,newseeds,newbudgets,end))
  members=children
 return AgentSPlus(champion),dict(training_episodes=512,actions=actions,history=history,population=8,generations=4,episodes_per_candidate=16,selection='top-quarter mutation plus one elite; no speciation')

def run(source,output,seed=7,direction='right'):
 source=Path(source).resolve();output=Path(output).resolve()
 if (output/'config.json').exists():raise ValueError('Choose a fresh pilot directory')
 output.mkdir(parents=True,exist_ok=True);payload=source.read_bytes();data=read_z_artifact(source);base=AgentS.from_data(data.get('champion',data));m=AgentSPlus(base);rng=random.Random(seed);permutation=list(range(base.width))
 for region in range(base.regions):
  columns=list(range(region,base.width,base.regions));shuffled=columns[:];rng.shuffle(shuffled)
  for column,index in zip(columns,shuffled):permutation[column]=index
 split=partitions(seed,include_zero=True,environment='original');train=[]
 for generation in range(4):train+=sample(f'splus:{seed}:train:{generation}',16,split['training'],direction,1,40)*8
 test=list(grid(tuple(split['assessment']),direction));original=list(grid(tuple(range(-20,21)),direction))
 config=dict(protocol='splus-global-cover-pilot-v2',cover_objective='positive-support',source=str(source),source_sha256=hashlib.sha256(payload).hexdigest(),source_schema=base.schema,seed=seed,direction=direction,training_episodes=512,evaluation_tasks=len(test),environment_permutation=permutation,cover_family='shared region-preserving coordinate permutation',learning_signal='actual result-term prediction likelihood; no paired old/new observations',backend='native CPU',scope='single-source single-seed pilot; scratch is a deliberately small compute-matched evolutionary control',unchanged_baseline='Agent S and its local learning rule')
 write_json(output/'config.json',config)
 def probe(model,envmap=permutation,environment='original'):
  batch=test if environment=='original' else [(b,0) for b in range(1,16)]*100
  result=evaluate(model,batch,seed='splus:assessment:7',environment_permutation=envmap,environment=environment)
  return dict(success=result['successes']/len(batch),episodes=len(batch),actions_per_episode=result['actions']/len(batch),tested=result['tested'],prediction_accuracy=result['correct']/result['tested'] if result['tested'] else None)
 original_result=evaluate(m,original,seed='splus:original:7');results={};config_train=apply_structure_arguments(TrainingConfig(),{'structure_preset':'baseline'})
 for condition,mode in [('frozen','off'),('existing_local','local'),('global','global')]:
  model=AgentSPlus(base);history=[];started=time.perf_counter();fit_seconds=0.;seen=set();actions=0
  for start in range(0,512,128):
   batch=train[start:start+128];fit_start=time.perf_counter();result=evaluate(model,batch,seed=f'splus:adapt:{seed}:{start}',learning=mode,environment_permutation=permutation,return_state=True,trace=True);model=retained(result);fit_seconds+=time.perf_counter()-fit_start;actions+=result['actions']
   seen.update(e['observation'] for e in result['trace'] if e['observation'] is not None)
   history.append(dict(episodes=start+128,assessment=probe(model),permutation=model.permutation[:],evidence_count=model.evidence_count));write_json(output/f'{condition}-checkpoint.json.gz',model.to_data());write_json(output/f'{condition}-history.json',history)
  active_return=evaluate(model,original,seed='splus:original:7');restored=evaluate(model.reset_covering(),original,seed='splus:original:7')
  results[condition]=dict(assessment=probe(model),fit_seconds=fit_seconds,training_actions=actions,observed_feedback_signals=len(seen),permutation_accuracy=sum(i==j for i,j in zip(model.permutation,permutation))/base.width if mode!='local' else None,return_original_active_cover=active_return['successes']/len(original),return_original_restored_cover=restored['successes']/len(original),original_restoration_exact=restored==original_result,base_unchanged=model.base.to_data()==base.to_data())
  write_json(output/'results.json',results);print(condition,json.dumps(results[condition]),flush=True)
 started=time.perf_counter();fresh,training=scratch(config_train,permutation,train,seed);scratch_seconds=time.perf_counter()-started;results['from_scratch']=dict(assessment=probe(fresh),fit_seconds=scratch_seconds,training=training);write_json(output/'scratch-candidate.json.gz',fresh.to_data())
 # Different physical transformation control: same source, XOR button puzzle.
 negative=AgentSPlus(base);puzzle=[(b,0) for b in range(1,16)];before=probe(negative,list(range(base.width)),'lights-out-2x2')
 for start in range(0,512,128):
  batch=random.Random(f'splus:puzzle:{start}').choices(puzzle,k=128);negative=retained(evaluate(negative,batch,seed=f'splus:puzzle:{start}',learning='global',environment='lights-out-2x2',return_state=True))
 results['different_transformations_control']=dict(before=before,after=probe(negative,list(range(base.width)),'lights-out-2x2'),note='Lower predictive contradiction on a different physical world is not evidence of a correct structural covering.')
 write_json(output/'negative-control-candidate.json.gz',negative.to_data());write_json(output/'results.json',results)
 assert source.read_bytes()==payload,'Source candidate changed'
 lines=['# Agent S+ global re-representation pilot','','This is a minimal native CPU pilot, not a completed general re-representation algorithm. The shared transform changes input and expectation-output embedding coordinates only. Source weights, lambda structure, motor and gate heads are preserved.','','| Condition | Held-out success | Fitting seconds |','|---|---:|---:|']
 for condition in ['frozen','existing_local','global','from_scratch']:
  row=results[condition];lines.append(f"| {condition} | {row['assessment']['success']:.2%} | {row['fit_seconds']:.3f} |")
 lines+=['','The frozen/local/global arms use the same 512 adaptation tasks in the same four blocks. The scratch arm uses 8 fresh candidates, 4 generations, 16 episodes each: 512 training episodes, with top-quarter mutation selection and no speciation. This small scratch baseline is not a state-of-the-art learning benchmark. All final task tests are frozen on held-out goal contexts. These are unseen task contexts, not previously unknown primitive actions.','','The transform is an exact region-preserving bit-coordinate permutation, represented as one shared matrix acting on both embedding tables. Above-uninformative empirical support accumulates globally; native maximum-support Hungarian assignment maintains a bijection. The true environment permutation is used for environment construction and evaluation only. No paired original/new sensory observations enter the fitting kernel.','','The source was trained for task success with lifetime learning off; its expectation decoder was not necessarily calibrated. Identifiability and representation collapse of the source remain possible even though the new transform itself is invertible. An ambiguous or incorrect source predictor can produce an incorrect covering.','','The synthetic native tests demonstrate that three compatible predictive constraints can recover a global permutation and remap an unobserved output term. This is an algorithmic fixture, not evidence that lambda coherence provides an advantage. The real-agent pilot must be judged separately.','','The original covering is retained in each candidate; explicit context reset recovers it. Active-cover retention and restored-cover retention are reported separately. The negative control changes physical dynamics to Lights Out XOR transformations. Improved prediction fit there would not establish structural compatibility.','','Limitations: one source and one seed, a restricted permutation family, no action-alphabet remapping, no general dense linear transform, no composite S-bridge support, no workspace setup integration. Existing Agent S and bridge activation rules were preserved as requested.']
 (output/'REPORT.md').write_text('\n'.join(lines)+'\n');print('REPORT',output/'REPORT.md',flush=True)
 return results

def main():
 import sys
 if len(sys.argv)>1 and sys.argv[1]=='assess':
  sys.argv.pop(1)
  from .agent_s_plus_assess import main as assess_main
  return assess_main()
 if len(sys.argv)>1 and sys.argv[1]=='train':
  sys.argv.pop(1)
  from .agent_s_plus_training import main as train_main
  return train_main()
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',required=True,type=Path);parser.add_argument('--output',required=True,type=Path);parser.add_argument('--seed',type=int,default=7);parser.add_argument('--direction',choices=('left','right','mixed'),default='right');a=parser.parse_args();run(a.source,a.output,a.seed,a.direction)
if __name__=='__main__':main()
