"""Native four-specialist acquisition, then frozen-specialist bridge evolution."""
import argparse,hashlib,json,os,random,signal,statistics,sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
from dataclasses import asdict
from static_agent_training.evolution import TrainingConfig
from static_agent_training.structure_profiles import apply_structure_arguments
from static_agent_training.initialize import generate_term
from static_agent_training.mutation import mutate_seed_pairs
from static_agent_training.agent_z_speciation import Niches
from static_agent_training.experimental.agent_z_plus import AgentZPlus
from static_agent_training.experimental.agent_z_experiment import build as build_specialist,read_z_artifact
from static_agent_training.experimental.agent_z_kernels import NativeKernels
from static_agent_training.experimental.agent_internal_bridge import AgentInternalBridge,evaluate as evaluate_bridge
from static_agent_training.experimental.agent_internal_bridge_accelerated import NativeInternalBridge
from static_agent_training.experimental.agent_bridge_experiment import build as build_bridge
from static_agent_training.experiment import write_json
from static_agent_training.repertoire import freeze

DOMAINS=('left-short','right-short','left-long','right-long')
HELD=frozenset((3,7,12,17))
CONFIG=apply_structure_arguments(TrainingConfig(),{'structure_preset':'baseline'})

def digest(data):return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()

@lru_cache(maxsize=None)
def task_grid(domain,split):
 if domain not in (*DOMAINS,'mixed') or split not in ('training','assessment','full'):raise ValueError('Invalid task domain/split')
 result=[]
 for start in range(-20,21):
  for goal in range(-20,21):
   if start==goal:continue
   if split!='full' and ((abs(goal) in HELD)!=(split=='assessment')):continue
   if domain!='mixed':
    side,length=domain.split('-');d=goal-start
    if (d<0)!=(side=='left') or (abs(d)<=12)!=(length=='short'):continue
   result.append((start,goal))
 if not result:raise ValueError('Empty task domain')
 return tuple(result)

def sample(seed,count,domain,split='training'):
 return random.Random(seed).choices(task_grid(domain,split),k=count)

def evaluate(model,tasks,seed,bridge=False,trace=False):
 if bridge:return evaluate_bridge(model,tasks,seed=seed,learning='off',round_limit=64,trace=trace)
 return model.kernels.evaluate(model,tasks,random.Random(seed),round_limit=64,empirical_rate=0,structural_rate=0,trace=trace,metrics=True)

def make(rng,parents=(),parent=None,seeds=None,budgets=None,inherited=None,mutate_weights=True,kernels=None):
 if seeds is None:
  seeds=[(generate_term(rng,CONFIG.mutation.generator),generate_term(rng,CONFIG.mutation.generator)) for _ in range(CONFIG.initial_pairs)]
  budgets=[CONFIG.chain_budget]*len(seeds)
 if parents:
  m,stops=build_bridge(parents,seeds,budgets,rng,CONFIG,kernels=kernels,parent=parent,inherited_structure=inherited,mutate_weights=mutate_weights,exploration=0,vacant_only=False)
 else:
  m,stops=build_specialist(seeds,budgets,rng,kernels,2,CONFIG,parent=parent,inherited_structure=inherited,mutate_weights=mutate_weights,family='agent-z-plus',width=24,categorical_actions=True,evolved_mode=True,balanced_interface=True)
 return m,seeds,budgets,stops

def offspring(record,rng,parents,kernels):
 m,seeds,budgets,stops=record;mutation=CONFIG.mutation
 probabilities=dict(subtree=mutation.subtree_probability,term=mutation.term_probability,insert=mutation.insertion_probability,delete=mutation.deletion_probability)
 selected={k:rng.random()<p for k,p in probabilities.items()}
 newseeds,newbudgets,_=mutate_seed_pairs(seeds,budgets,config=mutation,selected=selected,seeds={k:rng.getrandbits(64) for k in probabilities})
 same=newseeds==seeds and newbudgets==budgets
 return make(rng,parents,m,newseeds,newbudgets,(m.structure,stops) if same else None,rng.random()<mutation.weight_probability,kernels)

def pack(record,strip=False):
 m,seeds,budgets,stops=record;raw=m.to_data()
 if strip:raw.pop('parents')
 return dict(individual=raw,seeds=seeds,budgets=budgets,stops=stops)

def unpack(row,kernels,parents=()):
 raw=row['individual']
 if parents:raw=dict(raw,parents=[p.to_data() for p in parents]);m=AgentInternalBridge.from_data(raw,kernels=kernels)
 else:m=AgentZPlus.from_data(raw,kernels=kernels)
 return m,[tuple(freeze(t) for t in pair) for pair in row['seeds']],row['budgets'],row['stops']

def atomic(path,data):
 write_json(path,data)

def assessment(model,bridge=False,seed='four-specialist:final'):
 scores={}
 for domain in (*DOMAINS,'mixed'):
  tasks=task_grid(domain,'full');results=[evaluate(model,tasks,f'{seed}:{replay}:{domain}',bridge) for replay in range(5)]
  scores[domain]=dict(success=sum(r['successes'] for r in results)/(len(tasks)*5),episodes=len(tasks)*5,actions_per_episode=sum(r['actions'] for r in results)/(len(tasks)*5))
 return scores

def train_stage(directory,role,settings,seed,parents=(),campaign=None):
 started=time.perf_counter()
 directory=Path(directory);directory.mkdir(parents=True,exist_ok=True);bridge=bool(parents);domain='mixed' if bridge else role
 family='agent-bridge' if bridge else 'agent-z-plus';population=settings['population'];generations=settings['generations'];episodes=settings['episodes']
 signature=digest(dict(settings=settings,seed=seed,role=role,parent_ids=[digest(p.to_data()) for p in parents]))
 kernels=NativeInternalBridge() if bridge else NativeKernels();rng=random.Random(seed)
 checkpoint=directory/'checkpoint.json.gz';history=[];start=0
 report_config=dict(settings,seed=seed,model=family,environment='original',regions=1 if bridge else 2,sensory_partitions=1 if bridge else 2,action_policy='batch',learning='off',domain=domain,balanced_interface=True,neighbors=True,categorical_actions=True,evolved_mode=True,parent_count=len(parents),structure_preset='baseline',speciation=True,merge_rate=0,efficiency_bonus=0,checkpoint_schema='research-four-specialist-checkpoint-v1')
 def report(status):atomic(directory/'report.json',dict(schema_version=f'crt-{family}-run-v1',status=status,pid=os.getpid(),config=report_config))
 report('running')
 if (directory/'FINAL.json').exists():report('completed');return json.loads((directory/'FINAL.json').read_text())
 if checkpoint.exists():
  saved=read_z_artifact(checkpoint)
  if saved['signature']!=signature:raise ValueError('Resume configuration/parents differ')
  members=[unpack(row,kernels,parents) for row in saved['population']];history=saved['history'];start=len(history)
  version,state,gauss=saved['rng'];rng.setstate((version,tuple(state),gauss));niches=Niches(population,saved['niches'])
 else:
  members=[make(rng,parents,kernels=kernels) for _ in range(population)];niches=Niches(population);niches.seed(m.structure for m,*_ in members)
 def checkpoint_now():
  atomic(checkpoint,dict(schema_version='research-four-specialist-checkpoint-v1',signature=signature,settings=report_config,history=history,rng=rng.getstate(),niches=niches.to_data(),parents=[p.to_data() for p in parents],population=[pack(m,bridge) for m in members]))
 if not checkpoint.exists():checkpoint_now()
 held=sample(f'four:{role}:held',episodes,domain,'assessment')
 try:
  for generation in range(start,generations):
   if campaign and (Path(campaign)/'STOP').exists():checkpoint_now();report('stopped');return dict(role=role,status='stopped',generation=len(history))
   tasks=sample(f'four:{seed}:train:{generation}',episodes,domain)
   scores=[evaluate(m,tasks,f'four:{seed}:replay:{generation}',bridge) for m,*_ in members]
   ranks=sorted(range(population),key=lambda i:-scores[i]['successes']);champion=members[ranks[0]][0]
   test=evaluate(champion,held,f'four:{role}:held:replay',bridge)
   row=dict(generation=generation+1,mean=sum(r['successes'] for r in scores)/(population*episodes),best=scores[ranks[0]]['successes']/episodes,held_out=test['successes']/episodes,held_out_frozen=test['successes']/episodes,repertoire=len(champion.ids),mean_repertoire=statistics.mean(len(m.ids) for m,*_ in members),species_count=sum(bool(g) for g in niches.group(ranks)),domain=domain,learning='off',seconds_this_process=time.perf_counter()-started)
   history.append(row);atomic(directory/'summaries'/f'{generation+1:05d}.json',row)
   atomic(directory/'progress.json',row);atomic(directory/'history.json',history)
   # Compact top19 list; checkpoint is latest population only. No per-generation population archive.
   selected=ranks[:19]
   atomic(directory/'best-population.json.gz',dict(schema_version=f'crt-{family}-population-v1',name=directory.name,config=report_config,source_type='generation',members=[dict(pack(members[i]),generation=generation+1,training_success=scores[i]['successes']/episodes) for i in selected]))
   if generation==0 or (generation+1)%10==0 or generation+1==generations:
    atomic(directory/'snapshots'/f'{generation+1:05d}.json.gz',champion.to_data())
    print(role,json.dumps(row),flush=True)
   next_members=[];assignments=[]
   for species,group in enumerate(niches.group(ranks)):
    if not group:continue
    survivors=group[:max(1,len(group)//2)];next_members.extend(members[i] for i in survivors);assignments.extend([species]*len(survivors))
    for _ in range(len(group)-len(survivors)):
     parent=members[rng.choice(survivors)];child=offspring(parent,rng,parents,kernels);next_members.append(child)
     assignments.append(niches.classify(child[0].structure,parent=(parent[0].structure,species)))
   members=next_members;niches.assignments=assignments
   if (generation+1)%10==0 or generation+1==generations:checkpoint_now()
  # Select among final training top19 using a separate, fixed TRAINING-goal validation set.
  pool=read_z_artifact(directory/'best-population.json.gz')['members']
  selection=sample(f'four:{role}:candidate-selection',10000,domain,'training')
  candidates=[unpack(r,kernels,parents)[0] for r in pool]
  calibration=[evaluate(m,selection,'four:select:replay',bridge)['successes']/len(selection) for m in candidates]
  best=max(range(len(candidates)),key=lambda i:calibration[i]);chosen=candidates[best]
  atomic(directory/'selected-candidate.json.gz',chosen.to_data())
  final=dict(role=role,status='completed',selected_index=best+1,calibration=calibration,selected_id=digest(chosen.to_data()),scores=assessment(chosen,bridge),generation=generations,parent_ids=[digest(p.to_data()) for p in parents])
  atomic(directory/'FINAL.json',final);report('completed');return final
 except BaseException:
  report('failed');raise

def run(output,settings):
 output=Path(output);output.mkdir(parents=True,exist_ok=True);manifest=output/'config.json'
 config=dict(protocol='four-number-line-specialists-v1',settings=settings,specialist_seeds=dict(zip(DOMAINS,[7,1007,2007,3007])),bridge_seed=4007,domains=dict(short='1..12',long='13..40'),held_absolute_goals=sorted(HELD),backend='native CPU',bridge='single evolved internal bridge addressing all four frozen banks',lifetime_learning='off')
 if manifest.exists() and json.loads(manifest.read_text())!=config:raise ValueError('Campaign settings changed')
 atomic(manifest,config)
 source_files=[Path(__file__)]+[Path(p) for p in ['static_agent_training/experimental/agent_z.py','static_agent_training/experimental/agent_z_plus.py','static_agent_training/experimental/agent_z_experiment.py','static_agent_training/experimental/agent_z_kernels.py','static_agent_training/experimental/agent_internal_bridge.py','static_agent_training/experimental/agent_internal_bridge_accelerated.py','static_agent_training/experimental/agent_bridge_experiment.py','static_agent_training/native/evaluate_internal_bridge.cpp','static_agent_training/native/evaluate_agent_bridge.cpp','static_agent_training/native/evaluate_agent_z.cpp','static_agent_training/agent_z_speciation.py','static_agent_training/mutation.py','static_agent_training/structure_profiles.py']]
 hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
 if (output/'source-hashes.json').exists() and json.loads((output/'source-hashes.json').read_text())!=hashes:raise ValueError('Source changed; refuse mixed-version campaign')
 atomic(output/'source-hashes.json',hashes)
 for f in source_files:
  target=output/'source'/f;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(f.read_bytes())
 atomic(output/'status.json',dict(status='training-specialists',pid=os.getpid(),completed=[]))
 completed=[];failures={}
 with ProcessPoolExecutor(max_workers=4) as pool:
  jobs={pool.submit(train_stage,str(output/role),role,settings,seed,campaign=str(output)):role for role,seed in config['specialist_seeds'].items()}
  for job in as_completed(jobs):
   try:result=job.result()
   except BaseException as e:
    failures[jobs[job]]=repr(e);atomic(output/'status.json',dict(status='specialist-failed',pid=os.getpid(),completed=completed,failures=failures));continue
   if result['status']!='completed':continue
   completed.append(jobs[job]);atomic(output/'status.json',dict(status='training-specialists',pid=os.getpid(),completed=completed))
 if len(completed)!=4:
  atomic(output/'status.json',dict(status='failed' if failures else 'stopped',completed=completed,failures=failures));return
 parents=[AgentZPlus.from_data(read_z_artifact(output/role/'selected-candidate.json.gz')) for role in DOMAINS]
 atomic(output/'specialist-assessment.json',{role:json.loads((output/role/'FINAL.json').read_text()) for role in DOMAINS})
 atomic(output/'status.json',dict(status='training-four-specialist-bridge',pid=os.getpid(),completed=completed))
 result=train_stage(output/'bridge','bridge',settings,config['bridge_seed'],parents,campaign=str(output))
 atomic(output/'status.json',dict(status=result['status'],pid=os.getpid(),completed=completed+(['bridge'] if result['status']=='completed' else [])))

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path)
 p.add_argument('--population',type=int,default=1000);p.add_argument('--generations',type=int,default=1000);p.add_argument('--episodes',type=int,default=500)
 a=p.parse_args()
 if min(a.population,a.generations,a.episodes)<1:raise ValueError('Positive budgets required')
 run(a.output,dict(population=a.population,generations=a.generations,episodes=a.episodes))
if __name__=='__main__':main()
