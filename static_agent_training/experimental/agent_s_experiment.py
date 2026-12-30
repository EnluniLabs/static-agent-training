"""Evolve, resume, save, load and assess Agent S on the number line."""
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
from .agent_s import AgentS,evaluate
from .agent_s_kernels import NativeS

@lru_cache(maxsize=None)
def grid(goals,direction='mixed',minimum=1,maximum=40):
 return tuple((x,g) for x in range(-20,21) for g in goals if x!=g and minimum<=abs(g-x)<=maximum and (direction=='mixed' or (g<x)==(direction=='left')))

def sample(seed,count,goals,direction,minimum,maximum):
 tasks=grid(tuple(goals),direction,minimum,maximum)
 if not tasks:raise ValueError('No tasks satisfy the requested domain')
 return random.Random(seed).choices(tasks,k=count)

def build(seeds,budgets,rng,config,*,parent=None,kernels=None,mutate_weights=True,inherited_structure=None,reduction_budget=64,max_nodes=256,reduction_seed=None,sensory_regions=2,sensory_width=24,action_count=9,protected_pairs=(),protected_terms=(),agent_type=AgentS,draw_weights=None):
 structure,stops=inherited_structure or Structure.develop(seeds,budget=budgets,seed=rng.getrandbits(64),max_nodes=config.development.max_nodes,max_transitions=config.development.max_transitions)
 terms=dict(sorted({term_id(t):t for pair in structure.pairs.values() for t in pair}.items()))
 def weights(key,name,width,input_row=False):
  index=(parent.index if input_row else parent.output_index) if parent is not None else {}
  if key in index:
   row=getattr(parent,name)[index[key]]
   protected=key in (protected_pairs if input_row else protected_terms)
   if draw_weights is not None and mutate_weights and not protected:return draw_weights(rng,width,config.mutation.weight_stddev,row)
   return [v+rng.gauss(0,config.mutation.weight_stddev) for v in row] if mutate_weights and not protected else row[:]
  if draw_weights is not None:return draw_weights(rng,width,.5)
  return [rng.gauss(0,.5) for _ in range(width)]
 action_count=parent.action_count if parent else action_count
 width=parent.width if parent else sensory_width;regions=parent.regions if parent else sensory_regions;balanced=parent.balanced_input if parent else width==24
 m=agent_type(structure.pairs,[weights(q,'embedding',width+1,True) for q in structure.pairs],[weights(t,'expectations',width) for t in terms],[weights(t,'action_logits',action_count) for t in terms],[weights(t,'mode_logits',1) for t in terms],terms=terms,regions=regions,width=width,balanced_input=balanced,kernels=kernels,reduction_budget=parent.reduction_budget if parent else reduction_budget,max_nodes=parent.max_nodes if parent else max_nodes,reduction_seed=parent.reduction_seed if parent else reduction_seed if reduction_seed is not None else rng.getrandbits(64),action_count=action_count)
 return m,stops

def run(*,directory,seed=7,population=8,generations=3,episodes=100,learning='input-evidence',rate=.05,speciation=True,structure_preset='baseline',backend='native',round_limit=64,reduction_budget=64,max_nodes=256,direction='mixed',min_distance=1,max_distance=40,resume=False,initial_population=None,progress=None):
 if any(type(v)is not int or v<1 for v in [population,generations,episodes,round_limit]) or direction not in ('mixed','left','right') or not 1<=min_distance<=max_distance<=40 or learning not in ('off','empirical','input','input-evidence') or backend!='native':raise ValueError('Invalid Agent S run settings')
 directory=Path(directory);directory.mkdir(parents=True,exist_ok=True);checkpoint=directory/'checkpoint.json.gz'
 settings=dict(seed=seed,population=population,generations=generations,episodes=episodes,learning=learning,rate=rate,speciation=speciation,structure_preset=structure_preset,backend=backend,round_limit=round_limit,reduction_budget=reduction_budget,max_nodes=max_nodes,direction=direction,min_distance=min_distance,max_distance=max_distance)
 kernels=NativeS();config=apply_structure_arguments(TrainingConfig(),{'structure_preset':structure_preset});rng=random.Random(seed);history=[];members=[];niches=None
 def load(row):return (AgentS.from_data(row['individual'],kernels=kernels),[tuple(freeze(t) for t in p) for p in row['seeds']],row['budgets'],row['stops'])
 def pack(record):
  model,seeds,budgets,stops=record;return dict(individual=model.to_data(),seeds=seeds,budgets=budgets,stops=stops)
 if resume:
  saved=read_z_artifact(checkpoint)
  if saved.get('schema_version')!='crt-agent-s-checkpoint-v1' or {**settings,'generations':saved['settings']['generations']}!=saved['settings']:raise ValueError('Resume settings differ from the checkpoint')
  if generations<=len(saved['history']):raise ValueError('Target must exceed completed generations')
  (directory/'STOP').unlink(missing_ok=True)
  members=[load(r) for r in saved['population']];history=saved['history'];v,state,g=saved['rng'];rng.setstate((v,tuple(state),g))
  if speciation:niches=Niches(population,saved['niches'])
 elif checkpoint.exists():raise ValueError('Choose a new directory or explicitly resume')
 else:
  if initial_population:
   data=read_z_artifact(initial_population)
   if data.get('schema_version')!='crt-agent-s-population-v1':raise ValueError('Expected Agent S candidates')
   members=[load(r) for r in data['members'][:population]]
   if any((m.width,m.regions,m.balanced_input,m.reduction_budget,m.max_nodes)!=(24,2,True,reduction_budget,max_nodes) for m,*_ in members):raise ValueError('Seed Agent S candidates must match the24-bit two-region interface and reduction limits')
  for _ in range(len(members),population):
   seeds=[(generate_term(rng,config.mutation.generator),generate_term(rng,config.mutation.generator)) for _ in range(config.initial_pairs)];budgets=[config.chain_budget]*len(seeds)
   model,stops=build(seeds,budgets,rng,config,kernels=kernels,reduction_budget=reduction_budget,max_nodes=max_nodes);members.append((model,seeds,budgets,stops))
  if speciation:niches=Niches(population);niches.seed(m.structure for m,*_ in members)
 def report(status):write_json(directory/'report.json',dict(schema_version='crt-agent-s-run-v1',status=status,pid=os.getpid(),config=settings|dict(model='agent-s',environment='original',regions=2,sensory_partitions=2,action_policy='batch')))
 def save():write_json(checkpoint,dict(schema_version='crt-agent-s-checkpoint-v1',settings=settings,history=history,rng=rng.getstate(),population=[pack(m) for m in members],**({'niches':niches.to_data()} if niches else {})))
 def offspring(record):
  parent,seeds,budgets,stops=record;mut=config.mutation;operators=dict(subtree=mut.subtree_probability,term=mut.term_probability,insert=mut.insertion_probability,delete=mut.deletion_probability)
  selected={k:rng.random()<p for k,p in operators.items()};newseeds,newbudgets,_=mutate_seed_pairs(seeds,budgets,config=mut,selected=selected,seeds={k:rng.getrandbits(64) for k in operators})
  same=newseeds==seeds and newbudgets==budgets
  model,stops=build(newseeds,newbudgets,rng,config,parent=parent,kernels=kernels,inherited_structure=(parent.structure,stops) if same else None,mutate_weights=rng.random()<mut.weight_probability)
  return model,newseeds,newbudgets,stops
 split=partitions(seed,include_zero=True,environment='original');held=sample(f's:{seed}:held',episodes,split['assessment'],direction,min_distance,max_distance);started=time.perf_counter()
 save();report('running')
 try:
  for generation in range(len(history),generations):
   if (directory/'STOP').exists():save();report('stopped');return dict(settings=settings,history=history,status='stopped')
   tasks=sample(f's:{seed}:train:{generation}',episodes,split['training'],direction,min_distance,max_distance)
   scores=[evaluate(m,tasks,seed=f's:{seed}:replay:{generation}',learning=learning,rate=rate,round_limit=round_limit) for m,*_ in members]
   ranks=sorted(range(population),key=lambda i:-scores[i]['successes']);champion=members[ranks[0]][0]
   test=evaluate(champion,held,seed=f's:{seed}:held:replay',learning='off',round_limit=round_limit)
   row=dict(generation=generation+1,mean=sum(r['successes'] for r in scores)/(population*episodes),best=scores[ranks[0]]['successes']/episodes,held_out=test['successes']/episodes,held_out_frozen=test['successes']/episodes,repertoire=len(champion.ids),output_terms=len(champion.term_ids),mean_repertoire=sum(len(m.ids) for m,*_ in members)/population,mean_output_terms=sum(len(m.term_ids) for m,*_ in members)/population,predictions=sum(r['tested'] for r in scores),correct_predictions=sum(r['correct'] for r in scores),logical_beta_steps=sum(r['logical_beta_steps'] for r in scores),budget_failures=sum(r['budget_failures'] for r in scores),size_failures=sum(r['size_failures'] for r in scores),unmapped_results=sum(r['unmapped_results'] for r in scores))
   if niches:row['species_count']=sum(bool(g) for g in niches.group(ranks))
   history.append(row);write_json(directory/'history.json',history);write_json(directory/'summaries'/f'{generation+1:05d}.json',row)
   write_json(directory/'best-population.json.gz',dict(schema_version='crt-agent-s-population-v1',source_type='generation',name=directory.name,config=settings|dict(model='agent-s',environment='original',sensory_partitions=champion.regions),members=[dict(pack(members[i]),generation=generation+1,training_success=scores[i]['successes']/episodes) for i in ranks[:19]]))
   if generation==0 or (generation+1)%10==0 or generation+1==generations:write_json(directory/'snapshots'/f'{generation+1:05d}.json.gz',champion.to_data())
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
   save()
   if progress:progress(row)
  result=dict(settings=settings,history=history,champion=champion.to_data(),seconds=time.perf_counter()-started,status='completed');write_json(directory/'result.json.gz',result);report('completed');return result
 except KeyboardInterrupt:
  report('stopped');return dict(settings=settings,history=read_z_artifact(checkpoint)['history'],status='stopped')
 except BaseException:report('failed');raise

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--workspace-directory',type=Path);parser.add_argument('--resume',type=Path);parser.add_argument('--candidate',type=Path);parser.add_argument('--initial-population',type=Path);parser.add_argument('--output',type=Path)
 for key,default in [('seed',7),('population',8),('generations',3),('episodes',100),('round-limit',64),('reduction-budget',64),('max-nodes',256),('min-distance',1),('max-distance',40)]:parser.add_argument('--'+key,type=int,default=default)
 parser.add_argument('--learning',choices=('off','empirical','input','input-evidence'),default='input-evidence');parser.add_argument('--rate',type=float,default=.05);parser.add_argument('--backend',choices=('native',),default='native');parser.add_argument('--direction',choices=('mixed','left','right'),default='mixed');parser.add_argument('--structure-preset',choices=('baseline','exploratory'),default='baseline');parser.add_argument('--speciation',action=argparse.BooleanOptionalAction,default=True)
 args=parser.parse_args()
 if args.candidate:
  raw=read_z_artifact(args.candidate);raw=raw.get('champion',raw)
  if 'members' in raw:raw=raw['members'][0]['individual']
  model=AgentS.from_data(raw,kernels=NativeS());split=partitions(args.seed,include_zero=True,environment='original');tasks=sample(f's:{args.seed}:assessment',args.episodes,split['assessment'],args.direction,args.min_distance,args.max_distance)
  print(json.dumps(evaluate(model,tasks,seed=args.seed,learning=args.learning,rate=args.rate,round_limit=args.round_limit),indent=2));return
 directory=args.resume or args.workspace_directory
 if directory is None:parser.error('Choose --workspace-directory, --resume or --candidate')
 settings={k:getattr(args,k) for k in ['seed','population','generations','episodes','learning','rate','speciation','structure_preset','backend','round_limit','reduction_budget','max_nodes','direction','min_distance','max_distance']}
 if args.resume:
  saved=read_z_artifact(directory/'checkpoint.json.gz');target=settings['generations'];settings=saved['settings']|dict(generations=target)
 def progress(row):print(f"Generation {row['generation']}/{settings['generations']} | mean {row['mean']:.1%} | best {row['best']:.1%} | frozen {row['held_out']:.1%} | pairs {row['repertoire']} | result terms {row['output_terms']}",flush=True)
 result=run(directory=directory,resume=bool(args.resume),initial_population=args.initial_population,progress=progress,**settings)
 if args.output:write_json(args.output,result)
 print(json.dumps(dict(status=result['status'],generations=len(result['history'])),indent=2))
if __name__=='__main__':main()
