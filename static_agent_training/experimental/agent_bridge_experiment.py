"""Create, evolve, resume and assess relational Agent Bridge candidates."""
import argparse
import os
from pathlib import Path
import random
from time import perf_counter

from .. import serialization
from ..agent_z_speciation import Niches
from ..evolution import TrainingConfig, partitions
from ..experiment import write_json
from ..initialize import generate_term
from ..mutation import mutate_seed_pairs
from ..repertoire import freeze
from ..structure_profiles import apply_structure_arguments
from .agent_z import Structure
from .agent_z_plus import AgentZPlus
from .agent_z_experiment import read_z_artifact, sample_tasks
from .agent_internal_bridge import AgentInternalBridge as AgentBridge, evaluate
from .agent_bridge import validate_learning


def load_candidate(path, index=1):
    data = read_z_artifact(path)
    if 'members' in data:
        if not 1 <= index <= len(data['members']):
            raise ValueError('Candidate index is outside the saved population')
        data = data['members'][index - 1]['individual']
    elif index != 1:
        raise ValueError('Standalone candidates have index one')
    return data.get('champion', data)


def load_parent(path, index=1):
    return AgentZPlus.from_data(load_candidate(path, index))


def build(parents, seeds, budgets, rng, config, *, kernels=None, parent=None,
          inherited_structure=None, mutate_weights=True, exploration=.05,vacant_only=False):
    structure, stops = inherited_structure or Structure.develop(
        seeds, budget=budgets, seed=rng.getrandbits(64),
        max_nodes=config.development.max_nodes, max_transitions=config.development.max_transitions)
    targets=tuple((p,q) for p,model in enumerate(parents) for q in model.ids)+tuple((len(parents),q) for q in structure.pairs)
    def inherited(pair,name):
        if parent is None or pair not in parent.index:return None
        return getattr(parent,name)[parent.index[pair]]
    embedding=[];predictions=[]
    for pair in structure.pairs:
        old=inherited(pair,'embedding')
        embedding.append([v+rng.gauss(0,config.mutation.weight_stddev) if mutate_weights else v for v in old] if old is not None else [rng.gauss(0,.5) for _ in range(parents[0].width+1)])
        old=inherited(pair,'predictions')
        lookup=dict(zip(parent.targets,old[0])) if old is not None else {}
        row=[]
        for target in targets:
            if target in lookup:
                v=lookup[target];row.append(v+rng.gauss(0,config.mutation.weight_stddev) if mutate_weights else v)
            else:row.append(rng.gauss(0,.5))
        predictions.append([row])
    agent=AgentBridge(parents,structure,embedding,predictions,kernels=kernels,vacant_only=parent.vacant_only if parent is not None else vacant_only)
    return agent, stops


def run(*, parents=None, parent_a=None, parent_b=None, parent_a_index=1, parent_b_index=1,
        seed=7, backend='native', generations=3, population=8, episodes=30, regions=1,
        learning='off', empirical_rate=.05, structural_rate=.05, exploration=.05,
        structure_preset='baseline', speciation=False, progress=None, directory=None,
        resume=False, initial_population=None, candidate=None, round_limit=64,vacant_only=False):
    validate_learning(learning, empirical_rate, structural_rate)
    if learning != "off": raise ValueError("Shared internal bridge trains through evolution only; lifetime learning must be off")
    if backend not in ('native', 'python') or regions != 1 or any(type(v) is not int or v < 1 for v in (generations,population,episodes,round_limit)):
        raise ValueError('Positive run sizes, one bridge region, and native/python backend required')
    if backend == 'native':
        from .agent_internal_bridge_accelerated import NativeInternalBridge as NativeBridge
        kernels = NativeBridge()
    else:
        kernels = None
    started, rng = perf_counter(), random.Random(seed)
    settings = dict(seed=seed, generations=generations, population=population, episodes=episodes,
                    regions=1, learning=learning, empirical_rate=empirical_rate, structural_rate=structural_rate,
                    exploration=exploration, structure_preset=structure_preset, speciation=speciation,
                    round_limit=round_limit,vacant_only=vacant_only)
    directory = Path(directory) if directory is not None else None
    saved = None
    if resume:
        if directory is None:
            raise ValueError('Resume requires a run directory')
        saved = read_z_artifact(directory / 'checkpoint.json.gz')
        if saved.get('schema_version') != 'crt-agent-bridge-checkpoint-v1':
            raise ValueError('Expected a Bridge checkpoint')
        saved['settings'].setdefault('vacant_only',False)
        if settings | {'generations': saved['settings']['generations']} != saved['settings']:
            raise ValueError('Resume must retain the saved settings')
        parents = [AgentZPlus.from_data(x) for x in saved['parents']]
    elif initial_population is not None:
        initial = read_z_artifact(initial_population)
        if initial.get('schema_version') != 'crt-agent-bridge-population-v1' or not initial.get('members'):
            raise ValueError('Choose saved Bridge candidates')
        parents = AgentBridge.from_data(initial['members'][0]['individual']).parents
    elif candidate is not None:
        agent = AgentBridge.from_data(candidate, kernels=kernels)
        parents = agent.parents
    elif parents is None:
        if parent_a is None or parent_b is None:
            raise ValueError('Choose two preserved Agent Z+ parents')
        parents = (load_parent(parent_a,parent_a_index), load_parent(parent_b,parent_b_index))
    config = apply_structure_arguments(TrainingConfig(), {'structure_preset':structure_preset})
    split = partitions(seed, include_zero=True, environment='original')
    held_out = sample_tasks(f'{seed}:test', episodes, split['assessment'])
    options = dict(learning=learning, round_limit=round_limit, empirical_rate=empirical_rate, structural_rate=structural_rate)
    if candidate is not None:
        return dict(settings=settings, assessment=evaluate(agent, held_out, seed=f'{seed}:assessment', **options),
                    seconds=perf_counter()-started)
    if directory is not None:
        if not resume and any((directory / name).exists() for name in ('checkpoint.json.gz','best-population.json.gz')):
            raise ValueError('Choose a new run directory or explicitly resume')
        directory.mkdir(parents=True, exist_ok=True)
    history, agents = [], []
    niches = Niches(population) if speciation else None
    if saved:
        history = saved['history']
        v, state, gaussian = saved['rng']; rng.setstate((v,tuple(state),gaussian))
        for row in saved['population']:
            data = dict(row['individual'], parents=saved['parents'])
            agents.append((AgentBridge.from_data(data,kernels=kernels),
                           [tuple(map(freeze,p)) for p in row['seeds']], row['budgets'],row['stops']))
        if speciation:
            niches = Niches(population,saved['niches'])
    else:
        if initial_population is not None:
            for row in initial['members'][:population]:
                model = AgentBridge.from_data(row['individual'],kernels=kernels)
                if model.parent_ids != tuple(AgentBridge.from_data(initial['members'][0]['individual']).parent_ids):
                    raise ValueError('Seed candidates must preserve the same parent identities')
                if 'seeds' not in row or 'budgets' not in row:
                    raise ValueError('Evolution requires saved bridge development seeds')
                agents.append((model,[tuple(map(freeze,p)) for p in row['seeds']],row['budgets'],row.get('stops',())))
        for _ in range(len(agents),population):
            seeds = [(generate_term(rng,config.mutation.generator),generate_term(rng,config.mutation.generator))
                     for _ in range(config.initial_pairs)]
            budgets = [config.chain_budget]*len(seeds)
            model,stops = build(parents,seeds,budgets,rng,config,kernels=kernels,exploration=exploration,vacant_only=vacant_only)
            agents.append((model,seeds,budgets,stops))
        if niches:
            niches.seed(model.structure for model,*_ in agents)
    if len(history) >= generations:
        raise ValueError('Choose a target beyond the completed generation count')

    def checkpoint():
        if directory is None:
            return
        rows=[]
        for model,seeds,budgets,stops in agents:
            data=model.to_data();data.pop('parents')
            rows.append(dict(individual=data,seeds=seeds,budgets=budgets,stops=stops))
        write_json(directory/'checkpoint.json.gz',dict(schema_version='crt-agent-bridge-checkpoint-v1',
                   settings=settings,history=history,rng=rng.getstate(),parents=[p.to_data() for p in parents],
                   population=rows,**({'niches':niches.to_data()} if niches else {})))

    def offspring(record):
        parent,seeds,budgets,stops=record
        mutation=config.mutation
        operators=dict(subtree=mutation.subtree_probability,term=mutation.term_probability,
                       insert=mutation.insertion_probability,delete=mutation.deletion_probability)
        selected={key:rng.random()<value for key,value in operators.items()}
        newseeds,newbudgets,_=mutate_seed_pairs(seeds,budgets,config=mutation,selected=selected,
                                              seeds={key:rng.getrandbits(64) for key in operators})
        unchanged=newseeds==seeds and newbudgets==budgets
        model,stops=build(parents,newseeds,newbudgets,rng,config,kernels=kernels,parent=parent,
                          inherited_structure=(parent.structure,stops) if unchanged else None,
                          mutate_weights=rng.random()<mutation.weight_probability,exploration=exploration)
        return model,newseeds,newbudgets,stops

    checkpoint()
    for generation in range(len(history),generations):
        tasks=sample_tasks(f'{seed}:train:{generation}',episodes,split['training'])
        results=[evaluate(model,tasks,seed=f'{seed}:learn:{generation}',**options) for model,*_ in agents]
        ranks=sorted(range(population),key=lambda i:-results[i]['successes'])
        champion=agents[ranks[0]][0]
        # Generalization is always frozen; adaptation metrics remain separate.
        assessment=evaluate(champion,held_out,seed=f'{seed}:assessment',learning='off',round_limit=round_limit)
        row=dict(generation=generation+1,mean=sum(r['successes'] for r in results)/(episodes*population),
                 best=results[ranks[0]]['successes']/episodes,held_out=assessment['successes']/episodes,
                 held_out_frozen=assessment['successes']/episodes,repertoire=len(champion.ids),
                 mean_repertoire=sum(len(a.ids) for a,*_ in agents)/population,
                 mean_empirical_error=sum(r['mean_empirical_error'] for r in results)/population,
                 mean_compatibility=sum(r['mean_compatibility'] for r in results)/population,
                 development_stops=agents[ranks[0]][3])
        if niches:
            groups=niches.group(ranks); row.update(species_count=sum(bool(g) for g in groups),species_sizes=[len(g) for g in groups if g])
        history.append(row)
        if directory is not None:
            write_json(directory/'snapshots'/f'{generation+1:05d}.json.gz',champion.to_data())
            write_json(directory/'summaries'/f'{generation+1:05d}.json',row)
            write_json(directory/'best-population.json.gz',dict(schema_version='crt-agent-bridge-population-v1',
                       name=directory.name,config=dict(model='agent-bridge',environment='original',sensory_partitions=1),
                       source_type='generation',members=[dict(individual=agents[i][0].to_data(),generation=generation,
                       training_success=results[i]['successes']/episodes,seeds=agents[i][1],budgets=agents[i][2],
                       stops=agents[i][3]) for i in ranks]))
        # Always checkpoint the next population, including at the requested end,
        # so extending a completed session matches an uninterrupted run exactly.
        if niches:
            next_agents,assignments=[],[]
            for species,members in enumerate(niches.group(ranks)):
                if not members: continue
                survivors=members[:max(1,len(members)//2)]
                next_agents.extend(agents[i] for i in survivors); assignments.extend([species]*len(survivors))
                for _ in range(len(members)-len(survivors)):
                    parent=agents[rng.choice(survivors)];child=offspring(parent);next_agents.append(child)
                    assignments.append(niches.classify(child[0].structure,parent=(parent[0].structure,species)))
            agents,niches.assignments=next_agents,assignments
        else:
            pool=[agents[i] for i in ranks[:max(1,population//4)]]
            agents=[pool[0]]+[offspring(rng.choice(pool)) for _ in range(population-1)]
        checkpoint()
        if progress: progress(row)
    return dict(settings=settings,history=history,champion=champion.to_data(),seconds=perf_counter()-started)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for side in ('a','b'):
        parser.add_argument('--parent-'+side,type=Path)
        parser.add_argument('--parent-'+side+'-index',type=int,default=1)
    parser.add_argument('--backend',choices=('native','python'),default='native')
    parser.add_argument('--learning',choices=('off','empirical','structural','both'),default='off')
    parser.add_argument('--structure-preset',choices=('baseline','exploratory'),default='baseline')
    for key,default in [('seed',7),('generations',3),('population',8),('episodes',30),('regions',1),('round-limit',64)]:
        parser.add_argument('--'+key,type=int,default=default)
    for key,default in [('exploration',.05),('empirical-rate',.05),('structural-rate',.05)]:
        parser.add_argument('--'+key,type=float,default=default)
    parser.add_argument('--speciation',action='store_true')
    parser.add_argument('--vacant-only',action='store_true')
    parser.add_argument('--initial-population',type=Path)
    parser.add_argument('--candidate',type=Path)
    parser.add_argument('--candidate-index',type=int,default=1)
    parser.add_argument('--create-only',action='store_true',help='Initialize a bridge without training')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--workspace-directory',type=Path)
    mode.add_argument('--resume',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    directory=args.workspace_directory or args.resume
    keys=('parent_a','parent_b','parent_a_index','parent_b_index','seed','backend','generations','population','episodes',
          'regions','learning','empirical_rate','structural_rate','exploration','structure_preset','speciation','round_limit','initial_population','vacant_only')
    settings={key:getattr(args,key) for key in keys}
    if args.resume:
        saved=read_z_artifact(directory/'checkpoint.json.gz')
        target=args.generations
        settings.update(saved['settings']); settings['generations']=target
    if args.create_only:
        if args.output is None or args.parent_a is None or args.parent_b is None:
            parser.error('--create-only requires two parents and --output')
        if args.output.exists(): parser.error('Choose a new output file')
        parents=(load_parent(args.parent_a,args.parent_a_index),load_parent(args.parent_b,args.parent_b_index))
        rng=random.Random(args.seed);config=apply_structure_arguments(TrainingConfig(),{'structure_preset':args.structure_preset})
        seeds=[(generate_term(rng,config.mutation.generator),generate_term(rng,config.mutation.generator)) for _ in range(config.initial_pairs)]
        model,_=build(parents,seeds,[config.chain_budget]*len(seeds),rng,config,exploration=args.exploration)
        write_json(args.output,model.to_data());print(f'Saved untrained relational bridge: {args.output}');return
    if args.output is not None and args.output.exists(): parser.error('Choose a new output file')
    def report(status):
        if directory is not None:
            write_json(directory/'report.json',dict(schema_version='crt-agent-bridge-run-v1',status=status,pid=os.getpid(),
                       config={k:str(v) if isinstance(v,Path) else v for k,v in settings.items()}|{'environment':'original'}))
    def progress(row):
        print(f"Generation {row['generation']}/{settings['generations']} | mean {row['mean']:.1%} | best {row['best']:.1%} | held-out {row['held_out']:.1%}",flush=True)
    report('running')
    try:
        result=run(**settings,directory=directory,resume=bool(args.resume),progress=progress,
                   candidate=load_candidate(args.candidate,args.candidate_index) if args.candidate else None)
    except KeyboardInterrupt:
        report('stopped');raise SystemExit(130)
    except Exception:
        report('failed');raise
    if directory is not None: write_json(directory/'result.json.gz',result)
    if args.output is not None: write_json(args.output,result)
    report('completed')
    print(serialization.dumps({k:v for k,v in result.items() if k!='champion'},indent=2))


if __name__=='__main__':
    main()
