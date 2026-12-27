"""Evolve a native, internal-only S bridge with independently frozen specialist banks."""
import argparse,json,os,random,time
from pathlib import Path
from functools import lru_cache
from dataclasses import asdict
from ..initialize import generate_term,term_id
from ..mutation import mutate_seed_pairs
from ..repertoire import freeze
from ..evolution import TrainingConfig,partitions
from ..structure_profiles import apply_structure_arguments
from ..agent_z_speciation import Niches
from ..experiment import write_json
from .agent_z import Structure
from .agent_z_experiment import read_z_artifact
from .agent_s_bridge import AgentSBridge,identity,evaluate
from .agent_s_bridge import AgentSBridge as AgentS
from .agent_s_kernels import NativeS

@lru_cache(maxsize=None)
def grid(goals,direction='mixed',minimum=1,maximum=40):
 return tuple((x,g) for x in range(-20,21) for g in goals if x!=g and minimum<=abs(g-x)<=maximum and (direction=='mixed' or (g<x)==(direction=='left')))

def sample(seed,count,goals,direction,minimum,maximum):
 tasks=grid(tuple(goals),direction,minimum,maximum)
 if not tasks:raise ValueError('No tasks satisfy the requested domain')
 return random.Random(seed).choices(tasks,k=count)

def build(seeds,budgets,rng,config,*,parents,parent=None,kernels=None,mutate_weights=True,inherited_structure=None,reduction_budget=64,max_nodes=256,reduction_seed=None,regions=1):
 structure,stops=inherited_structure or Structure.develop(seeds,budget=budgets,seed=rng.getrandbits(64),max_nodes=config.development.max_nodes,max_transitions=config.development.max_transitions)
 terms=dict(sorted({term_id(t):t for pair in structure.pairs.values() for t in pair}.items()))
 targets=tuple((p,q) for p,bank in enumerate(parents) for q in bank.ids)+tuple((len(parents),q) for q in structure.pairs)
 def mutate(v):return v+rng.gauss(0,config.mutation.weight_stddev) if mutate_weights else v
 embedding=[]
 for q in structure.pairs:
  old=parent.embedding[parent.index[q]] if parent is not None and q in parent.index else None
  embedding.append([mutate(v) for v in old] if old is not None else [rng.gauss(0,.5) for _ in range(parents[0].width+1)])
 routes=[]
 for t in terms:
  old=dict(zip(parent.targets,parent.target_logits[parent.output_index[t]])) if parent is not None and t in parent.output_index else {}
  routes.append([mutate(old[target]) if target in old else rng.gauss(0,.5) for target in targets])
 model=AgentSBridge(parents,structure.pairs,terms,embedding,routes,regions=parent.regions if parent else regions,reduction_budget=parent.reduction_budget if parent else reduction_budget,max_nodes=parent.max_nodes if parent else max_nodes,reduction_seed=parent.core.reduction_seed if parent else reduction_seed if reduction_seed is not None else rng.getrandbits(64))
 return model,stops

def run(*,directory,parents,seed=7,population=8,generations=3,episodes=100,learning='off',rate=.05,speciation=True,structure_preset='baseline',backend='native',round_limit=64,reduction_budget=64,max_nodes=256,direction='mixed',min_distance=1,max_distance=40,resume=False,initial_population=None,progress=None,evaluation_protocol=None,migrate_backend=False,environment="original",regions=2):
 if environment not in ('original','grid-2d','light-grid'):raise ValueError('Unsupported bridge training environment')
 if learning not in ('off','global-input','global-all','global-banks'):raise ValueError('Choose off, global-input, global-all or global-banks')
 if any(type(v)is not int or v<1 for v in [population,generations,episodes,round_limit]) or direction not in ('mixed','left','right') or not 1<=min_distance<=max_distance<=40 or learning not in ('off','global-input','global-all','global-banks') or backend not in ('native','gpu','cpu-batch'):raise ValueError('Invalid Agent S run settings')
 if backend!='native':
  from .agent_s_bridge_population_eval import PROTOCOL
  if evaluation_protocol not in (None,PROTOCOL):raise ValueError('Unsupported bridge evaluation seed protocol')
  evaluation_protocol=PROTOCOL
 elif evaluation_protocol is not None:raise ValueError('Historical native uses serial RNG')
 directory=Path(directory);directory.mkdir(parents=True,exist_ok=True);checkpoint=directory/'checkpoint.json.gz'
 settings=dict(parent_ids=[identity(p) for p in parents],seed=seed,population=population,generations=generations,episodes=episodes,learning=learning,rate=rate,speciation=speciation,structure_preset=structure_preset,backend=backend,round_limit=round_limit,reduction_budget=reduction_budget,max_nodes=max_nodes,direction=direction,min_distance=min_distance,max_distance=max_distance)
 if regions!=1:settings['regions']=regions
 if environment!='original':settings['environment']=environment
 if evaluation_protocol is not None:settings['evaluation_protocol']=evaluation_protocol
 kernels=NativeS();config=apply_structure_arguments(TrainingConfig(),{'structure_preset':structure_preset});rng=random.Random(seed);history=[];members=[];niches=None
 def load(row):return (AgentS.from_data(row['individual'],kernels=kernels),[tuple(freeze(t) for t in p) for p in row['seeds']],row['budgets'],row['stops'])
 def pack(record):
  model,seeds,budgets,stops=record;return dict(individual=model.to_data(),seeds=seeds,budgets=budgets,stops=stops)
 if resume:
  saved=read_z_artifact(checkpoint)
  previous_settings=saved['settings']
  if migrate_backend:
   if backend!='gpu' or previous_settings.get('backend')!='native':raise ValueError('Only native-to-GPU exact-stream bridge migration is supported')
   expected=dict(previous_settings);expected.update(backend='gpu',evaluation_protocol='native-serial-v1')
   if {**settings,'generations':expected['generations']}!=expected:raise ValueError('Migration must preserve every non-backend setting')
   backup=directory/f'checkpoint-native-before-gpu-{len(saved["history"]):05d}.json.gz'
   if not backup.exists():backup.write_bytes(checkpoint.read_bytes())
   write_json(directory/'backend-migration.json',dict(from_backend='native',to_backend='gpu',generation=len(saved['history']),rng_protocol='native-serial-v1',random_state_unchanged=True,original_checkpoint=str(backup)))
   saved['settings']=expected
  if saved.get('schema_version')!='crt-agent-s-bridge-checkpoint-v1' or {**settings,'generations':saved['settings']['generations']}!=saved['settings']:raise ValueError('Resume settings differ from the checkpoint')
  if generations<=len(saved['history']):raise ValueError('Target must exceed completed generations')
  (directory/'STOP').unlink(missing_ok=True)
  members=[load(r) for r in saved['population']];history=saved['history'];v,state,g=saved['rng'];rng.setstate((v,tuple(state),g))
  if speciation:niches=Niches(population,saved['niches'])
 elif checkpoint.exists():raise ValueError('Choose a new directory or explicitly resume')
 else:
  if initial_population:
   data=read_z_artifact(initial_population)
   if data.get('schema_version')!='crt-agent-s-bridge-population-v1':raise ValueError('Expected Agent S candidates')
   members=[load(r) for r in data['members'][:population]]
   if any((m.width,m.regions,m.balanced_input,m.reduction_budget,m.max_nodes)!=(24,regions,True,reduction_budget,max_nodes) for m,*_ in members):raise ValueError('Seed Agent S candidates must match the24-bit two-region interface and reduction limits')
  for _ in range(len(members),population):
   seeds=[(generate_term(rng,config.mutation.generator),generate_term(rng,config.mutation.generator)) for _ in range(config.initial_pairs)];budgets=[config.chain_budget]*len(seeds)
   model,stops=build(seeds,budgets,rng,config,parents=parents,kernels=kernels,reduction_budget=reduction_budget,max_nodes=max_nodes,regions=regions);members.append((model,seeds,budgets,stops))
  if speciation:niches=Niches(population);niches.seed(m.structure for m,*_ in members)
 def report(status):write_json(directory/'report.json',dict(schema_version='crt-agent-s-bridge-run-v1',status=status,pid=os.getpid(),config=settings|dict(model='agent-s-bridge',environment=environment,regions=regions,sensory_partitions=regions,action_policy='batch')))
 def save():write_json(checkpoint,dict(schema_version='crt-agent-s-bridge-checkpoint-v1',settings=settings,history=history,rng=rng.getstate(),population=[pack(m) for m in members],**({'niches':niches.to_data()} if niches else {})),fast=True)
 def offspring(record):
  parent,seeds,budgets,stops=record;mut=config.mutation;operators=dict(subtree=mut.subtree_probability,term=mut.term_probability,insert=mut.insertion_probability,delete=mut.deletion_probability)
  selected={k:rng.random()<p for k,p in operators.items()};newseeds,newbudgets,_=mutate_seed_pairs(seeds,budgets,config=mut,selected=selected,seeds={k:rng.getrandbits(64) for k in operators})
  same=newseeds==seeds and newbudgets==budgets
  model,stops=build(newseeds,newbudgets,rng,config,parents=parents,parent=parent,kernels=kernels,inherited_structure=(parent.structure,stops) if same else None,mutate_weights=rng.random()<mut.weight_probability)
  return model,newseeds,newbudgets,stops
 if environment=='light-grid':
  from .light_sensor_grid import task_split,sample_tasks,eligible_tasks,SIZE
  split=task_split(seed)
  def draw(label,allowed,side=None):
   if side is None:return sample_tasks(label,episodes,allowed)
   candidates=[]
   for start,goal in eligible_tasks(tuple(allowed)):
    x,y=start%SIZE,start//SIZE;gx,gy=goal%SIZE,goal//SIZE
    if {'left':gx<x,'right':gx>x,'up':gy<y,'down':gy>y}[side]:candidates.append((start,goal))
   return random.Random(label).choices(candidates,k=episodes)
  write_json(directory/'task-split.json',split)
 elif environment=='grid-2d':
  from .grid_2d_environment import task_split,sample_tasks,decode
  split=task_split(seed)
  def draw(label,allowed,side=None):
   if side is None:return sample_tasks(label,episodes,allowed)
   candidates=[]
   for start in range(49):
    x,y=decode(start)
    for goal in allowed:
     gx,gy=decode(goal)
     if {'left':gx<x,'right':gx>x,'up':gy>y,'down':gy<y}[side]:candidates.append((start,goal))
   return random.Random(label).choices(candidates,k=episodes)
  write_json(directory/'task-split.json',split)
 else:
  split=partitions(seed,include_zero=True,environment='original')
  def draw(label,allowed,side=None):return sample(label,episodes,allowed,direction if side is None else side,min_distance,max_distance)
 def score(model,tasks,**kw):
  mode=kw.pop('learning','off')
  if mode in ('global-all','global-banks'):
   if environment not in ('original','light-grid'):raise ValueError('Lifetime bridge coverings require original number line or light grid')
   if environment=='light-grid':
    from .agent_s_plus_learning_light_bridge_gpu import scores_initial
    return scores_initial([model],tasks,seed=kw.get('seed',0),round_limit=round_limit,bridge_learning=mode=='global-all',specialist_learning=True)[0]
   from .agent_s_plus_learning_bridge import create,evaluate as package_evaluate
   kw.pop('rate',None)
   return package_evaluate(create(model),tasks,bridge_learning=mode=='global-all',specialist_learning=True,**kw)
  if mode=='global-input':
   if environment!='original':raise ValueError('Input-cover bridge currently supports original number line only')
   from .agent_s_plus_input_bridge import create,evaluate as input_evaluate
   kw.pop('rate',None)
   return input_evaluate(create(model),tasks,learning=True,**kw)
  if environment=='light-grid':
   if mode!='off':raise ValueError('Light-grid bridge evolution currently uses frozen lifetime evaluation')
   from .agent_s_bridge_resident import ResidentBridge
   return ResidentBridge([model],round_limit=round_limit,environment=environment).evaluate_serial_population(tasks,seed=kw.get('seed',0))['rows'][0]
  return evaluate(model,tasks,environment=environment,learning=mode,**kw)
 held=draw(f's:{seed}:held',split['assessment']);started=time.perf_counter()
 save();report('running')
 try:
  for generation in range(len(history),generations):
   if (directory/'STOP').exists():save();report('stopped');return dict(settings=settings,history=history,status='stopped')
   generation_started=time.perf_counter()
   tasks=draw(f's:{seed}:train:{generation}',split['training'])
   evaluation_started=time.perf_counter()
   if backend=='native':scores=[score(m,tasks,seed=f's:{seed}:replay:{generation}',learning=learning,rate=rate,round_limit=round_limit) for m,*_ in members]
   else:
    if learning in ('global-all','global-banks'):
     if backend!='gpu' or environment not in ('original','light-grid'):raise ValueError('Package-cover population backend requires GPU and supported environment')
     if environment=='light-grid':
      from .agent_s_plus_learning_light_bridge_gpu import scores_initial as package_scores
     else:
      from .agent_s_plus_learning_bridge_gpu import scores_initial as package_scores
     scores=package_scores([m for m,*_ in members],tasks,seed=f's:{seed}:replay:{generation}',round_limit=round_limit,bridge_learning=learning=='global-all',specialist_learning=True)
    elif learning=='global-input':
     if backend!='gpu' or environment!='original':raise ValueError('Global-input population backend requires GPU and original number line')
     from .agent_s_plus_input_bridge import create
     from .agent_s_plus_input_bridge_gpu import scores as input_scores
     scores=input_scores([create(m) for m,*_ in members],tasks,seed=f's:{seed}:replay:{generation}',round_limit=round_limit)
    else:
     from .agent_s_bridge_population_eval import scores as population_scores
     scores=population_scores([m for m,*_ in members],tasks,seed=f's:{seed}:replay:{generation}',backend=backend,round_limit=round_limit,environment=environment)
   evaluation_seconds=time.perf_counter()-evaluation_started
   ranks=sorted(range(population),key=lambda i:-scores[i]['successes']);champion=members[ranks[0]][0]
   test=score(champion,held,seed=f's:{seed}:held:replay',learning='off',round_limit=round_limit)
   row=dict(generation=generation+1,mean=sum(r['successes'] for r in scores)/(population*episodes),best=scores[ranks[0]]['successes']/episodes,held_out=test['successes']/episodes,held_out_frozen=test['successes']/episodes,repertoire=len(champion.ids),output_terms=len(champion.term_ids),mean_repertoire=sum(len(m.ids) for m,*_ in members)/population,mean_output_terms=sum(len(m.term_ids) for m,*_ in members)/population,predictions=sum(r['tested'] for r in scores),correct_predictions=sum(r['correct'] for r in scores),logical_beta_steps=sum(r['logical_beta_steps'] for r in scores),budget_failures=sum(r['budget_failures'] for r in scores),size_failures=sum(r['size_failures'] for r in scores),unmapped_results=sum(r['unmapped_results'] for r in scores))
   directional_champion=champion
   if learning in ('global-input','global-all','global-banks'):
    if learning=='global-input':
     from .agent_s_plus_input_bridge import materialize
    else:
     from .agent_s_plus_learning_bridge import materialize
    learned=scores[ranks[0]];directional_champion=materialize(learned['state'])
    post=score(directional_champion,held,seed=f's:{seed}:held:replay',learning='off',round_limit=round_limit)
    row.update(held_out_after_lifetime=post['successes']/episodes,champion_cover_updates=learned['cover_updates'],champion_tested_predictions=learned['bridge_tested'],champion_moved_coordinates=sum(i!=j for j,i in enumerate(learned['state']['permutation'])))
    write_json(directory/'adapted-champions'/f'{generation+1:05d}.json.gz',learned['state'])
    if 'bank_cover_updates' in learned:row.update(champion_bank_cover_updates=learned['bank_cover_updates'],champion_bank_tested=learned['bank_tested'],champion_bank_moved_coordinates=[sum(j!=i for j,i in enumerate(c['permutation'])) for c in learned['state']['bank_covers']])
   for side in (['left','right','up','down'] if environment in ('grid-2d','light-grid') else ['left','right']):
    directional=draw(f's:{seed}:held:{side}',split['assessment'],side)
    row['held_out_'+side]=score(directional_champion,directional,seed=f's:{seed}:held:{side}:replay',round_limit=round_limit)['successes']/episodes
   if niches:row['species_count']=sum(bool(g) for g in niches.group(ranks))
   history.append(row);write_json(directory/'history.json',history);write_json(directory/'summaries'/f'{generation+1:05d}.json',row)
   write_json(directory/'best-population.json.gz',dict(schema_version='crt-agent-s-bridge-population-v1',source_type='generation',name=directory.name,config=settings|dict(model='agent-s-bridge',environment=environment,sensory_partitions=champion.regions),members=[dict(pack(members[i]),generation=generation+1,training_success=scores[i]['successes']/episodes) for i in ranks[:19]]))
   if generation==0 or (generation+1)%10==0 or generation+1==generations:write_json(directory/'snapshots'/f'{generation+1:05d}.json.gz',champion.to_data())
   reproduction_started=time.perf_counter()
   if niches:
    children=[];assignments=[]
    for species,group in enumerate(niches.group(ranks)):
     if not group:continue
     survivors=group[:max(1,len(group)//2)];children.extend(members[i] for i in survivors);assignments.extend([species]*len(survivors))
     for _ in range(len(group)-len(survivors)):
      parent=members[rng.choice(survivors)];child=offspring(parent);children.append(child);assignments.append(niches.classify(child[0].structure,parent=(parent[0].structure,species)))
    members=children;niches.assignments=assignments
   else:
    pool=[members[i] for i in ranks[:max(1,population//4)]];members=[pool[0]]+[offspring(rng.choice(pool)) for _ in range(population-1)]
   reproduction_seconds=time.perf_counter()-reproduction_started
   checkpoint_started=time.perf_counter();save();checkpoint_seconds=time.perf_counter()-checkpoint_started
   write_json(directory/'timings'/f'{generation+1:05d}.json',dict(generation=generation+1,backend=backend,evaluation_seconds=evaluation_seconds,reproduction_seconds=reproduction_seconds,checkpoint_seconds=checkpoint_seconds,total_seconds=time.perf_counter()-generation_started))
   if progress:progress(row)
  result=dict(settings=settings,history=history,champion=champion.to_data(),seconds=time.perf_counter()-started,status='completed');write_json(directory/'result.json.gz',result);report('completed');return result
 except KeyboardInterrupt:
  report('stopped');return dict(settings=settings,history=read_z_artifact(checkpoint)['history'],status='stopped')
 except BaseException:report('failed');raise

def main():
 from .agent_s import AgentS as Specialist
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--workspace-directory',type=Path);parser.add_argument('--resume',type=Path);parser.add_argument('--migrate-gpu',action='store_true')
 parser.add_argument('--parent-a',type=Path);parser.add_argument('--parent-b',type=Path)
 parser.add_argument('--parent-a-index',type=int,default=1);parser.add_argument('--parent-b-index',type=int,default=1)
 parser.add_argument('--initial-population',type=Path);parser.add_argument('--environment',choices=('original','grid-2d'),default='original')
 parser.add_argument('--backend',choices=('native','gpu'),default='native');parser.add_argument('--regions',type=int,choices=range(1,9),default=2)
 parser.add_argument('--learning',choices=('off','global-input','global-all','global-banks'),default='off');parser.add_argument('--structure-preset',choices=('baseline','exploratory'),default='baseline')
 for key,default in [('seed',7),('population',128),('generations',1000),('episodes',500)]:parser.add_argument('--'+key,type=int,default=default)
 parser.add_argument('--speciation',action=argparse.BooleanOptionalAction,default=True)
 args=parser.parse_args();directory=args.resume or args.workspace_directory
 if directory is None:parser.error('Choose a run directory')
 if args.resume:
  saved=read_z_artifact(directory/'checkpoint.json.gz');raw=saved['population'][0]['individual'];parents=[Specialist.from_data(p) for p in raw['parents']];settings={k:v for k,v in saved['settings'].items() if k!='parent_ids'};settings['generations']=args.generations;settings.setdefault('regions',1)
  if args.migrate_gpu:settings.update(backend='gpu',evaluation_protocol='native-serial-v1',migrate_backend=True)
 else:
  parents=[]
  if args.initial_population:
   data=read_z_artifact(args.initial_population);parents=[Specialist.from_data(p) for p in data['members'][0]['individual']['parents']]
  else:
   if args.parent_a is None or args.parent_b is None:parser.error('Choose two frozen S specialists')
   for path,index in [(args.parent_a,args.parent_a_index),(args.parent_b,args.parent_b_index)]:
    data=read_z_artifact(path)
    if 'members' in data:
     if not 1<=index<=len(data['members']):raise ValueError('Parent index outside saved population')
     data=data['members'][index-1]['individual']
    elif index!=1:raise ValueError('Standalone parent index must be one')
    parents.append(Specialist.from_data(data.get('champion',data)))
  settings=dict(seed=args.seed,population=args.population,generations=args.generations,episodes=args.episodes,speciation=args.speciation,learning=args.learning,structure_preset=args.structure_preset,backend=args.backend,environment=args.environment,regions=args.regions)
 def progress(row):print(f"Generation {row['generation']} | mean {row['mean']:.1%} | best {row['best']:.1%} | mixed held-out {row['held_out']:.1%}",flush=True)
 result=run(directory=directory,parents=parents,resume=bool(args.resume),initial_population=args.initial_population,progress=progress,**settings)
 if result['status']=='completed' and settings.get('environment','original')=='original':
  model=AgentSBridge.from_data(result['champion']);scores={}
  if settings['learning'] in ('global-input','global-all','global-banks'):
   if settings['learning']=='global-input':
    from .agent_s_plus_input_bridge import materialize
   else:
    from .agent_s_plus_learning_bridge import materialize
   model=materialize(read_z_artifact(directory/'adapted-champions'/f"{len(result['history']):05d}.json.gz"))
  for side in ['left','right']:
   tasks=grid(tuple(range(-20,21)),side);rows=[evaluate(model,tasks,seed=s) for s in [81001,81002,81003,81004,81005]]
   scores[side]=dict(success=sum(r['successes'] for r in rows)/(len(tasks)*len(rows)),episodes=len(tasks)*len(rows))
  scores['mixed']=(scores['left']['success']+scores['right']['success'])/2
  write_json(directory/'merged-assessment.json',scores);write_json(directory/'merged-candidate.json.gz',model.to_data())
  print('FINAL_ASSESSMENT',json.dumps(scores),flush=True)
if __name__=='__main__':main()
