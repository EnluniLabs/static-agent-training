"""Evolve, resume, save, load and assess Agent S+ on the number line."""
import argparse,json,os,random,time
from pathlib import Path
from .oriented_light_grid import PIXEL_CONTRAST, PIXEL_PAIRS, PIXEL_EVOLVED, HORIZONTAL_PIXEL, LAMP_PIXEL, LAMP_PAIRED, LAMP_ACTIONS, PIXEL_REGION_WORLDS
from functools import lru_cache
from dataclasses import asdict,replace
from ..initialize import generate_term,term_id
from ..mutation import mutate_seed_pairs
from ..repertoire import freeze
from ..evolution import TrainingConfig,partitions
from ..structure_profiles import apply_structure_arguments
from ..agent_z_speciation import Niches
from ..experiment import write_json
from .agent_z import Structure
from .agent_z_experiment import read_z_artifact
from .agent_s_plus import AgentSPlus,AgentSPlus as AgentS,evaluate as evaluate_plus
from .agent_s_kernels import NativeS

@lru_cache(maxsize=None)
def grid(goals,direction='mixed',minimum=1,maximum=40):
 return tuple((x,g) for x in range(-20,21) for g in goals if x!=g and minimum<=abs(g-x)<=maximum and (direction=='mixed' or (g<x)==(direction=='left')))

def sample(seed,count,goals,direction,minimum,maximum):
 tasks=grid(tuple(goals),direction,minimum,maximum)
 if not tasks:raise ValueError('No tasks satisfy the requested domain')
 return random.Random(seed).choices(tasks,k=count)

def build(*args,parent=None,**kwargs):
 from .agent_s_experiment import build as build_source
 from .agent_s import AgentS as SourceAgent
 inherited=None
 if parent is not None:
  data=parent.base.to_data();data.update(embedding=parent.embedding,expectations=parent.expectations)
  inherited=SourceAgent.from_data(data)
 model,stops=build_source(*args,parent=inherited,**kwargs)
 return AgentSPlus(model),stops

def evaluate(model,tasks,*,learning='off',**kwargs):
 return evaluate_plus(model,tasks,learning='local-legacy' if learning=='empirical' else 'local' if learning=='input-evidence' else learning,**kwargs)

def run(*,directory,seed=7,population=8,generations=3,episodes=100,learning='global',rate=.05,speciation=True,structure_preset='baseline',backend='native',round_limit=64,reduction_budget=64,max_nodes=256,direction='mixed',min_distance=1,max_distance=40,resume=False,initial_population=None,progress=None,environment='original',evaluation_protocol=None,self_score_weight=0.,self_score_protocol=None,measure_expectations=False,evidence_clock='permanent',feedback_half_life=10000,measure_directions=False,sensory_regions=2,chains_per_region=1,freeze_goal_cover=False,cross_region_cover=False,view_ranking=False,move_cap=12,aggressive_structure=False):
 if any(type(v)is not int or v<1 for v in [population,generations,episodes,round_limit]) or direction not in ('mixed','left','right','vertical','horizontal') or not 1<=min_distance<=max_distance<=40 or learning not in ('off','global','local','input-evidence','local-legacy','global-legacy','empirical') or backend not in ('native','gpu','cpu-batch'):raise ValueError('Invalid Agent S+ run settings')
 if type(sensory_regions) is not int or not 1<=sensory_regions<=8 or type(chains_per_region) is not int or not 1<=chains_per_region<=(24 if environment in ('light-grid','light-grid-difference','light-grid-oriented','light-grid-oriented-views','light-grid-oriented-eyes','light-grid-oriented-pixels',*PIXEL_REGION_WORLDS,'light-grid-48') else 16)//sensory_regions:raise ValueError('Invalid specialist activation capacity')
 if (sensory_regions,chains_per_region)!=(2,1) and not (backend=='native' or (backend=='gpu' and learning=='global' and evidence_clock=='local')):raise ValueError('Expanded activation requires native CPU or cooperative GPU local-clock learning')
 if self_score_protocol not in (None,'coverage-geomean-likelihood-v1'):raise ValueError('Unsupported self-scoring protocol')
 if not 0<=self_score_weight<=1:raise ValueError('Self score weight must be in [0,1]')
 if self_score_weight and backend!='native' and learning!='off':raise ValueError('Lifetime self-scoring requires the native CPU backend')
 if measure_expectations and environment!='original':raise ValueError('Expectation correlation currently requires original number line')
 if direction=='vertical' and environment not in ('grid-2d','light-grid','light-grid-difference','light-grid-oriented','light-grid-oriented-views','light-grid-oriented-eyes','light-grid-oriented-pixels',*PIXEL_REGION_WORLDS,'light-grid-48'):raise ValueError('Vertical training requires a 2D grid')
 if environment=='lights-out-3x3':environment='lights-out'
 if environment not in ('original','lights-out','lights-out-2x2','grid-2d','light-grid','light-grid-difference','light-grid-oriented','light-grid-oriented-views','light-grid-oriented-eyes','light-grid-oriented-pixels',*PIXEL_REGION_WORLDS,'light-grid-48'):raise ValueError('Unsupported training environment')
 if cross_region_cover and (environment!='light-grid' or not freeze_goal_cover or backend!='gpu' or learning!='global' or evidence_clock!='local'):raise ValueError('S+ Global requires 24-bit light-grid GPU learning and frozen goal cover')
 if freeze_goal_cover and (environment not in ('light-grid','light-grid-difference','light-grid-48') or backend!='gpu' or learning!='global' or evidence_clock!='local'):raise ValueError('Frozen goal covering requires light-grid GPU global local-clock learning')
 gpu_learning=backend=='gpu' and learning=='global' and evidence_clock=='local'
 if environment in (PIXEL_EVOLVED,HORIZONTAL_PIXEL,LAMP_PIXEL,LAMP_PAIRED) and (not gpu_learning or sensory_regions!=6 or chains_per_region!=4):
  raise ValueError('Evolved regions require GPU covering learning, six maximum regions and four slots per region')
 if environment==PIXEL_CONTRAST and (not gpu_learning or sensory_regions!=6):
  raise ValueError('Pixel contrast training requires GPU, global learning, local evidence and six regions')
 if gpu_learning:
  if environment not in ('original','lights-out-2x2','grid-2d','light-grid','light-grid-difference','light-grid-oriented','light-grid-oriented-views','light-grid-oriented-eyes','light-grid-oriented-pixels',*PIXEL_REGION_WORLDS,'light-grid-48') or self_score_weight or measure_expectations or round_limit!=64:raise ValueError('GPU local-clock learning requires a supported world, 64 rounds and goal-only fitness')
  if evaluation_protocol not in (None,'native-serial-learning-v1'):raise ValueError('Unsupported GPU learning RNG protocol')
  evaluation_protocol='native-serial-learning-v1'
 elif backend!='native':
  from .agent_s_plus_population_eval import PROTOCOL
  if learning!='off' or environment!='original':raise ValueError('GPU population requires frozen learning or local-clock global covering learning')
  if evaluation_protocol not in (None,PROTOCOL):raise ValueError('Unsupported evaluation seed protocol')
  evaluation_protocol=PROTOCOL
 elif evaluation_protocol is not None:raise ValueError('Native historical backend uses the original serial RNG protocol')
 if evidence_clock not in ('permanent','local','global') or feedback_half_life<=0:raise ValueError('Invalid evidence clock')
 if evidence_clock!='permanent' and ((backend!='native' and not gpu_learning) or learning!='global' or (environment!='original' and not (gpu_learning and environment in ('lights-out-2x2','grid-2d','light-grid','light-grid-difference','light-grid-oriented','light-grid-oriented-views','light-grid-oriented-eyes','light-grid-oriented-pixels',*PIXEL_REGION_WORLDS,'light-grid-48'))) or round_limit!=64):raise ValueError('Unsupported evidence clock/backend combination')
 directory=Path(directory);directory.mkdir(parents=True,exist_ok=True);checkpoint=directory/'checkpoint.json.gz'
 settings=dict(seed=seed,population=population,generations=generations,episodes=episodes,learning=learning,rate=rate,speciation=speciation,structure_preset=structure_preset,backend=backend,round_limit=round_limit,reduction_budget=reduction_budget,max_nodes=max_nodes,direction=direction,min_distance=min_distance,max_distance=max_distance)
 if view_ranking:
  if not gpu_learning or environment not in ('light-grid-oriented','light-grid-oriented-views'):raise ValueError('View ranking requires oriented GPU lifetime training')
  from .view_race import view_race
  import numpy as np
  settings['view_ranking']=True
 if freeze_goal_cover:settings['freeze_goal_cover']=True
 if cross_region_cover:settings['cross_region_cover']=True
 if move_cap!=12:
  if environment not in (PIXEL_EVOLVED,LAMP_PIXEL,LAMP_PAIRED) or type(move_cap)!=int or move_cap<1:
   raise ValueError('Custom move caps require the evolved pixel world')
  settings['move_cap']=move_cap
 if aggressive_structure:settings['aggressive_structure']=True
 if sensory_regions!=2:settings['sensory_regions']=sensory_regions
 if chains_per_region!=1:settings['chains_per_region']=chains_per_region
 if evidence_clock!='permanent':settings.update(evidence_clock=evidence_clock,feedback_half_life=feedback_half_life)
 if measure_expectations:settings['measure_expectations']=True
 if measure_directions:settings['measure_directions']=True
 if self_score_weight:settings.update(self_score_weight=self_score_weight,self_score_protocol='coverage-geomean-likelihood-v1')
 if evaluation_protocol is not None:settings['evaluation_protocol']=evaluation_protocol
 if environment!='original':settings['environment']=environment
 kernels=NativeS();config=apply_structure_arguments(TrainingConfig(),{'structure_preset':structure_preset});rng=random.Random(seed);history=[];members=[];niches=None
 def load(row):return (AgentS.from_data(row['individual'],kernels=kernels),[tuple(freeze(t) for t in p) for p in row['seeds']],row['budgets'],row['stops'])
 def pack(record):
  model,seeds,budgets,stops=record;return dict(individual=model.to_data(),seeds=seeds,budgets=budgets,stops=stops)
 if resume:
  saved=read_z_artifact(checkpoint)
  if saved.get('schema_version')!='crt-agent-s-plus-checkpoint-v1' or {**settings,'generations':saved['settings']['generations']}!=saved['settings']:raise ValueError('Resume settings differ from the checkpoint')
  if generations<=len(saved['history']):raise ValueError('Target must exceed completed generations')
  (directory/'STOP').unlink(missing_ok=True)
  members=[load(r) for r in saved['population']];history=saved['history'];v,state,g=saved['rng'];rng.setstate((v,tuple(state),g))
  if speciation:niches=Niches(population,saved['niches'])
 elif checkpoint.exists():raise ValueError('Choose a new directory or explicitly resume')
 else:
  if initial_population:
   data=read_z_artifact(initial_population)
   if data.get('schema_version')!='crt-agent-s-plus-population-v1':raise ValueError('Expected Agent S+ candidates')
   members=[load(r) for r in data['members'][:population]]
   if environment in (PIXEL_EVOLVED,HORIZONTAL_PIXEL,LAMP_PIXEL,LAMP_PAIRED):
    for m,*_ in members:
     if (m.width!=(36 if environment==LAMP_PAIRED else 24) or not 1<=m.regions<=6 or m.sensory_wiring is None
         or m.base.action_count!=12 or m.balanced_input!=(environment!=LAMP_PAIRED) or m.adaptation!='none'
         or m.evidence_count or m.reduction_budget!=reduction_budget or m.max_nodes!=max_nodes):
      raise ValueError('Invalid evolved sensory seed')
   else:
    if any((m.width,m.regions,m.balanced_input,m.reduction_budget,m.max_nodes)!=(48 if environment=='light-grid-48' else 24,sensory_regions,environment!='light-grid-48',reduction_budget,max_nodes) for m,*_ in members):raise ValueError('Seed Agent S+ candidates must match the configured 24-bit sensory interface and reduction limits')
  for _ in range(len(members),population):
   seeds=[(generate_term(rng,config.mutation.generator),generate_term(rng,config.mutation.generator)) for _ in range(config.initial_pairs)];budgets=[config.chain_budget]*len(seeds)
   model,stops=build(seeds,budgets,rng,config,kernels=kernels,reduction_budget=reduction_budget,max_nodes=max_nodes,sensory_regions=sensory_regions,sensory_width=36 if environment==LAMP_PAIRED else 48 if environment=='light-grid-48' else 24,action_count=12 if environment in ('light-grid','light-grid-difference','light-grid-oriented','light-grid-oriented-views','light-grid-oriented-eyes','light-grid-oriented-pixels',*PIXEL_REGION_WORLDS,'light-grid-48') else 9)
   if environment in (PIXEL_EVOLVED,HORIZONTAL_PIXEL,LAMP_PIXEL,LAMP_PAIRED):
    model.base.regions=rng.randint(1,6)
    model=AgentSPlus(model.base,sensory_wiring=rng.sample(range(model.width),model.width))
   members.append((model,seeds,budgets,stops))
  if speciation:niches=Niches(population);niches.seed(m.structure for m,*_ in members)
 def report(status):write_json(directory/'report.json',dict(schema_version='crt-agent-s-plus-run-v1',status=status,pid=os.getpid(),config=settings|dict(model='agent-s-plus',environment=environment,regions=sensory_regions,sensory_partitions=sensory_regions,action_policy='batch')))
 def save():write_json(checkpoint,dict(schema_version='crt-agent-s-plus-checkpoint-v1',settings=settings,history=history,rng=rng.getstate(),population=[pack(m) for m in members],**({'niches':niches.to_data()} if niches else {})),fast=True)
 def mutate_layout(parent,base):
   wires=parent.sensory_wiring[:]
   if rng.random()<0.15:
    base.regions=rng.choice([n for n in (parent.regions-1,parent.regions+1) if 1<=n<=6])
   if rng.random()<0.25:
    left,right=rng.sample(range(parent.width),2)
    wires[left],wires[right]=wires[right],wires[left]
   return AgentSPlus(base,sensory_wiring=wires,protected_pairs=parent.protected_pairs)
 def offspring(record):
  parent,seeds,budgets,stops=record;mut=config.mutation
  if aggressive_structure:
   mut=replace(mut,subtree_probability=.35,term_probability=.20,insertion_probability=.25,deletion_probability=.02)
  # Directly merged developed terms can exceed the original seed-generator
  # envelope. Grandfather their actual size/depth; never truncate inherited terms.
  from ..initialize import depth,node_count
  mut=replace(mut,max_depth=max(mut.max_depth,max(depth(t) for pair in seeds for t in pair)),max_nodes=max(mut.max_nodes,max(node_count(t) for pair in seeds for t in pair)))
  operators=dict(subtree=mut.subtree_probability,term=mut.term_probability,insert=mut.insertion_probability,delete=mut.deletion_probability)
  selected={k:rng.random()<p for k,p in operators.items()};newseeds,newbudgets,_=mutate_seed_pairs(seeds,budgets,config=mut,selected=selected,seeds={k:rng.getrandbits(64) for k in operators})
  if parent.protected_pairs:
   # Only the additional chains have mutable development seeds.
   extra,extra_stops=Structure.develop(newseeds,budget=newbudgets,seed=rng.getrandbits(64),
       max_nodes=config.development.max_nodes,max_transitions=config.development.max_transitions)
   inherited={q:parent.base.pairs[q] for q in parent.protected_pairs}
   union=Structure({**inherited,**extra.pairs},{})
   child,_=build(newseeds,newbudgets,rng,config,parent=parent,kernels=kernels,
       inherited_structure=(union,extra_stops),mutate_weights=rng.random()<mut.weight_probability,
       protected_pairs=parent.protected_pairs,protected_terms=parent.protected_terms)
   for q in inherited:
    for field,ids in [('next','ids'),('result','term_ids')]:
     def mapped(base):
      index=base.plan[field][base.index[q]]
      return getattr(base,ids)[index] if index>=0 else None
     if mapped(parent.base)!=mapped(child.base):
      return record
   child=mutate_layout(parent,child.base)
   return child,newseeds,newbudgets,extra_stops
  same=newseeds==seeds and newbudgets==budgets
  model,stops=build(newseeds,newbudgets,rng,config,parent=parent,kernels=kernels,inherited_structure=(parent.structure,stops) if same else None,mutate_weights=rng.random()<mut.weight_probability)
  if environment in (PIXEL_EVOLVED,HORIZONTAL_PIXEL,LAMP_PIXEL,LAMP_PAIRED):
   model=mutate_layout(parent,model.base)
  return model,newseeds,newbudgets,stops
 if environment=='original':
  split=partitions(seed,include_zero=True,environment='original')
  def draw(label,allowed):return sample(label,episodes,allowed,direction,min_distance,max_distance)
 elif environment in ('light-grid','light-grid-difference','light-grid-oriented','light-grid-oriented-views','light-grid-oriented-eyes','light-grid-oriented-pixels',*PIXEL_REGION_WORLDS,'light-grid-48'):
  if environment=='light-grid-48':
   from .light_sensor_grid_48 import task_split,sample_tasks
  elif environment in ('light-grid-oriented','light-grid-oriented-views','light-grid-oriented-eyes','light-grid-oriented-pixels',*PIXEL_REGION_WORLDS):
   from .oriented_light_grid import task_split,sample_tasks
   if direction not in ('mixed','horizontal','vertical'):raise ValueError('Oriented light navigation uses mixed, horizontal, or vertical local views')
   if environment in ('light-grid-oriented-eyes','light-grid-oriented-pixels',*PIXEL_REGION_WORLDS):
    from functools import partial
    layout='pixels' if environment in ('light-grid-oriented-pixels',*PIXEL_REGION_WORLDS) else True
    task_split=partial(task_split,tuned=layout)
    sample_tasks=partial(sample_tasks,tuned=layout)
  else:
   from .light_sensor_grid import task_split,sample_tasks
  if environment in (LAMP_PIXEL,LAMP_PAIRED):
   from .oriented_light_grid import lamp_split as task_split, sample_lamp_tasks as sample_tasks
  if environment==HORIZONTAL_PIXEL:
   from .oriented_light_grid import horizontal_split as task_split,horizontal_tasks as sample_tasks
  split=task_split(seed)
  def draw(label,allowed):return sample_tasks(label,episodes,allowed,axis=direction)
  write_json(directory/'task-split.json',split)
 elif environment=='grid-2d':
  from .grid_2d_environment import task_split,sample_tasks
  split=task_split(seed)
  def draw(label,allowed):
   if direction!='vertical':return sample_tasks(label,episodes,allowed)
   rows=[[],[]]
   for goal in allowed:
    for y in range(7):
     start=y*7+goal%7
     if start!=goal:rows[int(start>goal)].append((start,goal))
   rng=random.Random(label)
   tasks=rng.choices(rows[0],k=(episodes+1)//2)+rng.choices(rows[1],k=episodes//2)
   rng.shuffle(tasks)
   return tasks
  write_json(directory/'task-split.json',split)
 else:
  from ..lights_out import solutions,sample_tasks
  boards=sorted(set(solutions(environment))-{0});random.Random(f'splus:puzzle:split:{seed}').shuffle(boards);cut=max(1,len(boards)//5);split={'assessment':boards[:cut],'training':boards[cut:]}
  def draw(label,allowed):return sample_tasks(label,episodes,allowed,environment)
  write_json(directory/'task-split.json',split)
 def score(model,tasks,**kwargs):
  if environment in ('light-grid','light-grid-difference','light-grid-oriented','light-grid-oriented-views','light-grid-oriented-eyes','light-grid-oriented-pixels',*PIXEL_REGION_WORLDS,'light-grid-48'):
   from .agent_s_plus_learning_gpu import scores as light_scores
   learning_mode=kwargs.pop('learning', 'off')
   result=light_scores([model],tasks,move_cap=move_cap,seed=kwargs.pop('seed',0),
       feedback_half_life=feedback_half_life,round_limit=round_limit,
       chains_per_region=chains_per_region,environment=environment,
       learning=learning_mode!='off',freeze_goal_cover=freeze_goal_cover,cross_region_cover=cross_region_cover,_continue_state=model.adaptation=='global')[0]
   if kwargs.pop('return_state',False):
    result['state']=result['_cover_state']
   return result
  if evidence_clock!='permanent' and kwargs.get('learning')=='global':
   from .agent_s_plus_feedback_clock import evaluate as clock_evaluate
   keep=kwargs.pop('return_state',False);kwargs.pop('learning');kwargs.pop('rate',None);kwargs.pop('round_limit',None)
   result=clock_evaluate(model,tasks,clock=evidence_clock,feedback_half_life=feedback_half_life,chains_per_region=chains_per_region,**kwargs)
   if not keep:result.pop('state')
   return result
  return evaluate(model,tasks,environment=environment,chains_per_region=chains_per_region,**kwargs)
 held=draw(f's:{seed}:held',split['assessment']);started=time.perf_counter()
 if environment in ('light-grid-oriented','light-grid-oriented-views','light-grid-oriented-eyes','light-grid-oriented-pixels',*PIXEL_REGION_WORLDS):
  from .oriented_light_grid import random_success
  write_json(directory/'random-baseline.json',dict(episodes=len(held),action_budget=move_cap,policy='independent uniform physical action per step; stop on matching view',success=random_success(held,steps=move_cap,tuned='lamps',actions=LAMP_ACTIONS) if environment in (LAMP_PIXEL,LAMP_PAIRED) else random_success(held,actions=range(8,12),tuned='pixels') if environment==HORIZONTAL_PIXEL else random_success(held,steps=move_cap,tuned='pixels' if environment in ('light-grid-oriented-pixels',*PIXEL_REGION_WORLDS) else environment=='light-grid-oriented-eyes')))
 save();report('running')
 try:
  for generation in range(len(history),generations):
   if (directory/'STOP').exists():save();report('stopped');return dict(settings=settings,history=history,status='stopped')
   generation_started=time.perf_counter()
   tasks=draw(f's:{seed}:train:{generation}',split['training'])
   evaluation_started=time.perf_counter()
   if backend=='native':scores=[score(m,tasks,seed=f's:{seed}:replay:{generation}',learning=learning,rate=rate,round_limit=round_limit) for m,*_ in members]
   elif gpu_learning:
    from .agent_s_plus_learning_gpu import scores as learning_scores
    scores=learning_scores([m for m,*_ in members],tasks,move_cap=move_cap,seed=f's:{seed}:replay:{generation}',feedback_half_life=feedback_half_life,round_limit=round_limit,chains_per_region=chains_per_region,environment=environment,freeze_goal_cover=freeze_goal_cover,cross_region_cover=cross_region_cover,view_trace=view_ranking)
    if view_ranking:
     paths=np.stack([r.pop('view_trace') for r in scores])
     ranking=view_race(tasks,paths,split['training'],direction).mean(axis=1)
   else:
    from .agent_s_plus_population_eval import scores as population_scores
    scores=population_scores([m for m,*_ in members],tasks,seed=f's:{seed}:replay:{generation}',backend=backend,round_limit=round_limit,self_score=bool(self_score_weight or measure_expectations))
   if self_score_weight:
    from .agent_s_plus_self_score import fitness_components
    for result in scores:result.update(fitness_components(result,self_score_weight))
   evaluation_seconds=time.perf_counter()-evaluation_started
   if view_ranking:
    ranks=sorted(range(population),key=lambda i:(-ranking[i],-scores[i]['successes']))
   else:
    ranks=sorted(range(population),key=lambda i:-(scores[i]['selection_fitness'] if self_score_weight else scores[i]['successes']))
   champion=members[ranks[0]][0]
   test=score(champion,held,seed=f's:{seed}:held:replay',learning='off',round_limit=round_limit)
   row=dict(generation=generation+1,move_cap=move_cap,aggressive_structure=aggressive_structure,mean=sum(r['successes'] for r in scores)/(population*episodes),best=scores[ranks[0]]['successes']/episodes,held_out=test['successes']/episodes,held_out_frozen=test['successes']/episodes,repertoire=len(champion.ids),output_terms=len(champion.term_ids),mean_repertoire=sum(len(m.ids) for m,*_ in members)/population,mean_output_terms=sum(len(m.term_ids) for m,*_ in members)/population,predictions=sum(r['tested'] for r in scores),correct_predictions=sum(r['correct'] for r in scores),logical_beta_steps=sum(r['logical_beta_steps'] for r in scores),budget_failures=sum(r['budget_failures'] for r in scores),size_failures=sum(r['size_failures'] for r in scores),unmapped_results=sum(r['unmapped_results'] for r in scores))
   if environment in (PIXEL_EVOLVED,HORIZONTAL_PIXEL,LAMP_PIXEL,LAMP_PAIRED):
    row.update(champion_regions=champion.regions,region_counts=[sum(m.regions==n for m,*_ in members) for n in range(1,7)])
   if evidence_clock!='permanent':
    from .agent_s_plus import retained
    if gpu_learning:
     from .agent_s_plus_learning_gpu import adapted as gpu_adapted
     learned=scores[ranks[0]];adapted=gpu_adapted(champion,learned)
    else:
     learned=score(champion,tasks,seed=f's:{seed}:replay:{generation}',learning=learning,return_state=True);adapted=retained(learned)
    post=score(adapted,held,seed=f's:{seed}:held:replay',learning='off',round_limit=round_limit)
    row.update(held_out_after_lifetime=post['successes']/episodes,champion_cover_updates=learned['cover_updates'],champion_tested_predictions=learned['tested'],champion_moved_coordinates=sum(i!=j for j,i in enumerate(adapted.permutation)))
    write_json(directory/'adapted-champions'/f'{generation+1:05d}.json.gz',adapted.to_data())
   if view_ranking:
    row.update(selection_fitness=float(ranking[ranks[0]]),mean_selection_fitness=float(ranking.mean()),max_goal_success=max(s['successes'] for s in scores)/episodes)
   if measure_directions and environment=='original':
    directional_champion=adapted if evidence_clock!='permanent' else champion
    for side in ['left','right']:
     directional=sample(f's:{seed}:held:{side}',episodes,split['assessment'],side,min_distance,max_distance)
     row['held_out_'+side]=score(directional_champion,directional,seed=f's:{seed}:held:{side}:replay',learning='off',round_limit=round_limit)['successes']/episodes
   if self_score_weight:
    row.update(selection_fitness=scores[ranks[0]]['selection_fitness'],mean_selection_fitness=sum(r['selection_fitness'] for r in scores)/population,expectation_score=scores[ranks[0]]['expectation_score'],mean_expectation_score=sum(r['expectation_score'] for r in scores)/population,prediction_coverage=scores[ranks[0]]['prediction_coverage'],mean_prediction_coverage=sum(r['prediction_coverage'] for r in scores)/population,max_goal_success=max(r['successes'] for r in scores)/episodes)
   if measure_expectations:
    from .agent_s_score_correlation import measurements
    observations,correlation=measurements(scores,[m for m,*_ in members])
    write_json(directory/'correlations'/f'{generation+1:05d}.json.gz',dict(generation=generation+1,selection='goal-only' if not self_score_weight else 'weighted',agents=observations,summary=correlation))
    row.update(goal_expectation_pearson=correlation['all_agents']['pearson'],goal_expectation_spearman=correlation['all_agents']['spearman'],mean_expectation_score=correlation['mean_expectation_score'],expectation_score=correlation['goal_champion']['expectation_score'],prediction_coverage=correlation['goal_champion']['prediction_coverage'])
   if niches:row['species_count']=sum(bool(g) for g in niches.group(ranks))
   history.append(row);write_json(directory/'history.json',history);write_json(directory/'summaries'/f'{generation+1:05d}.json',row)
   write_json(directory/'best-population.json.gz',dict(schema_version='crt-agent-s-plus-population-v1',source_type='generation',name=directory.name,config=settings|dict(model='agent-s-plus',environment=environment,sensory_partitions=champion.regions),members=[dict(pack(members[i]),generation=generation+1,training_success=scores[i]['successes']/episodes,**({k:scores[i][k] for k in ['selection_fitness','expectation_score','prediction_coverage']} if self_score_weight else ({'expectation_score':observations[i]['expectation_score'],'prediction_coverage':observations[i]['prediction_coverage']} if measure_expectations else {}))) for i in ranks[:19]]))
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
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--workspace-directory',type=Path);parser.add_argument('--resume',type=Path);parser.add_argument('--candidate',type=Path);parser.add_argument('--initial-population',type=Path);parser.add_argument('--output',type=Path)
 for key,default in [('seed',7),('population',8),('generations',3),('episodes',100),('round-limit',64),('reduction-budget',64),('max-nodes',256),('min-distance',1),('max-distance',40),('sensory-regions',2),('chains-per-region',1)]:parser.add_argument('--'+key,type=int,default=default)
 parser.add_argument('--move-cap',type=int,default=12)
 parser.add_argument('--environment',choices=('original','lights-out','lights-out-3x3','lights-out-2x2','grid-2d','light-grid','light-grid-difference','light-grid-oriented','light-grid-oriented-views','light-grid-oriented-eyes','light-grid-oriented-pixels',*PIXEL_REGION_WORLDS,'light-grid-48'),default='original')
 parser.add_argument('--evidence-clock',choices=('permanent','global','local'),default='permanent');parser.add_argument('--feedback-half-life',type=float,default=10000)
 parser.add_argument('--self-score-weight',type=float,default=0.);parser.add_argument('--measure-expectations',action='store_true');parser.add_argument('--measure-directions',action='store_true')
 parser.add_argument('--view-ranking',action='store_true',help='Rank oriented candidates by target versus alternative view arrival order')
 parser.add_argument('--freeze-goal-cover',action='store_true');parser.add_argument('--cross-region-cover',action='store_true')
 parser.add_argument('--learning',choices=('off','global','local','input-evidence','local-legacy','global-legacy','empirical'),default='global');parser.add_argument('--rate',type=float,default=.05);parser.add_argument('--backend',choices=('native','gpu'),default='native');parser.add_argument('--direction',choices=('mixed','left','right','vertical','horizontal'),default='mixed');parser.add_argument('--structure-preset',choices=('baseline','exploratory'),default='baseline');parser.add_argument('--speciation',action=argparse.BooleanOptionalAction,default=True)
 args=parser.parse_args()
 if args.candidate:
  raw=read_z_artifact(args.candidate);raw=raw.get('champion',raw)
  if 'members' in raw:raw=raw['members'][0]['individual']
  model=AgentS.from_data(raw,kernels=NativeS())
  if args.environment in ('light-grid-oriented','light-grid-oriented-views','light-grid-oriented-eyes','light-grid-oriented-pixels',*PIXEL_REGION_WORLDS):
   from .oriented_light_grid import task_split,sample_tasks
   tasks=sample_tasks(f's:{args.seed}:assessment',args.episodes,task_split(args.seed,tuned='pixels' if args.environment in ('light-grid-oriented-pixels',*PIXEL_REGION_WORLDS) else args.environment=='light-grid-oriented-eyes')['assessment'],tuned='pixels' if args.environment in ('light-grid-oriented-pixels',*PIXEL_REGION_WORLDS) else args.environment=='light-grid-oriented-eyes')
   from .agent_s_plus_learning_gpu import scores as oriented_scores
   if args.environment in (LAMP_PIXEL,LAMP_PAIRED):
    from .oriented_light_grid import lamp_split,sample_lamp_tasks
    tasks=sample_lamp_tasks(f's:{args.seed}:assessment',args.episodes,lamp_split(args.seed)['assessment'])
   if args.environment==HORIZONTAL_PIXEL:
    from .oriented_light_grid import horizontal_split,horizontal_tasks
    tasks=horizontal_tasks(f's:{args.seed}:assessment',args.episodes,horizontal_split(args.seed)['assessment'])
   print(json.dumps(oriented_scores([model],tasks,move_cap=args.move_cap,seed=args.seed,environment=args.environment,learning=args.learning!='off',chains_per_region=args.chains_per_region,_continue_state=model.adaptation=='global')[0],indent=2));return
  if args.environment=='grid-2d':
   from .grid_2d_environment import task_split,sample_tasks
   tasks=sample_tasks(f's:{args.seed}:assessment',args.episodes,task_split(args.seed)['assessment'])
  elif args.environment.startswith('lights-out'):
   from ..lights_out import sample_tasks
   tasks=sample_tasks(f's:{args.seed}:assessment',args.episodes,environment='lights-out' if args.environment=='lights-out-3x3' else args.environment)
  else:
   split=partitions(args.seed,include_zero=True,environment='original');tasks=sample(f's:{args.seed}:assessment',args.episodes,split['assessment'],args.direction,args.min_distance,args.max_distance)
  print(json.dumps(evaluate(model,tasks,seed=args.seed,learning=args.learning,rate=args.rate,round_limit=args.round_limit,chains_per_region=args.chains_per_region,environment='lights-out' if args.environment=='lights-out-3x3' else args.environment),indent=2));return
 directory=args.resume or args.workspace_directory
 if directory is None:parser.error('Choose --workspace-directory, --resume or --candidate')
 settings={k:getattr(args,k) for k in ['move_cap','seed','population','generations','episodes','learning','rate','speciation','structure_preset','backend','round_limit','reduction_budget','max_nodes','direction','min_distance','max_distance','environment','self_score_weight','measure_expectations','measure_directions','evidence_clock','feedback_half_life','sensory_regions','chains_per_region','freeze_goal_cover','cross_region_cover','view_ranking']}
 if args.resume:
  saved=read_z_artifact(directory/'checkpoint.json.gz');target=settings['generations'];settings=saved['settings']|dict(generations=target)
 def progress(row):print(f"Generation {row['generation']}/{settings['generations']} | mean {row['mean']:.1%} | best {row['best']:.1%} | frozen {row['held_out']:.1%} | pairs {row['repertoire']} | result terms {row['output_terms']}",flush=True)
 result=run(directory=directory,resume=bool(args.resume),initial_population=args.initial_population,progress=progress,**settings)
 if args.output:write_json(args.output,result)
 print(json.dumps(dict(status=result['status'],generations=len(result['history'])),indent=2))
if __name__=='__main__':main()
