"""Evolve two independently covered S+ banks in one light-grid world.

The GPU controller-shaped packing scaffold never executes. Both specialist
genotypes mutate, while each lifetime starts with its own inherited covering.
"""
import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path
from types import SimpleNamespace

from static_agent_training.agent_z_speciation import Niches
from static_agent_training.evolution import TrainingConfig
from static_agent_training.experiment import write_json
from static_agent_training.initialize import depth, node_count, term_id
from static_agent_training.mutation import mutate_seed_pairs
from static_agent_training.repertoire import freeze
from static_agent_training.speciation import Structure as Descriptor
from static_agent_training.structure_profiles import apply_structure_arguments
from static_agent_training.experimental.agent_s_bridge import AgentSBridge
from static_agent_training.experimental.agent_s_experiment import build as build_bank
from static_agent_training.experimental.agent_s_plus import AgentSPlus
from static_agent_training.experimental.agent_s_plus_merge import materialized_source
from static_agent_training.experimental.agent_s_plus_learning_light_bridge_gpu import scores_initial, scores
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experimental.light_sensor_grid import task_split, sample_tasks

SCHEMA = 'crt-agent-s-plus-direct-banks-evolution-v1'

def signature(banks):
    pairs=set(); edges=set()
    for index,bank in enumerate(banks):
        pairs.update(f'{index}:{name}' for name in bank.structure.pairs)
        edges.update((f'{index}:{name}',f'{index}:{next_id}') for name,next_id in bank.structure.successors.items() if next_id)
    descriptor=Descriptor(frozenset(),frozenset(pairs),frozenset(edges))
    digest=hashlib.sha256(json.dumps(descriptor.to_data(),sort_keys=True).encode()).hexdigest()
    return SimpleNamespace(fingerprint=(digest,descriptor))

def container(banks):
    first=banks[0]
    name,pair=next(iter(first.pairs.items()))
    pairs={name:pair}; terms={term_id(term):term for term in pair}
    targets=sum(len(bank.ids) for bank in banks)+1
    return AgentSBridge(banks,pairs,terms,[[0.]*25],[[0.]*targets for _ in terms],
                        regions=1,reduction_budget=first.reduction_budget,
                        max_nodes=first.max_nodes,reduction_seed=0)

def pack(member):
    return {'banks':[bank.to_data() for bank in member['banks']],
            'seeds':member['seeds'],'budgets':member['budgets'],'stops':member['stops']}

def unpack(row):
    from static_agent_training.experimental.agent_s import AgentS
    return {'banks':[AgentS.from_data(bank) for bank in row['banks']],
            'seeds':[[tuple(freeze(term) for term in pair) for pair in bank] for bank in row['seeds']],
            'budgets':row['budgets'],'stops':row['stops']}

def child(parent,rng,config):
    banks=[];seeds=[];budgets=[];stops=[]
    for old,old_seeds,old_budgets,old_stops in zip(parent['banks'],parent['seeds'],parent['budgets'],parent['stops']):
        mut=config.mutation
        from dataclasses import replace
        mut=replace(mut,max_depth=max(mut.max_depth,max(depth(term) for pair in old_seeds for term in pair)),
                    max_nodes=max(mut.max_nodes,max(node_count(term) for pair in old_seeds for term in pair)))
        operators={'subtree':mut.subtree_probability,'term':mut.term_probability,
                   'insert':mut.insertion_probability,'delete':mut.deletion_probability}
        selected={key:rng.random()<probability for key,probability in operators.items()}
        newer,limits,_=mutate_seed_pairs(old_seeds,old_budgets,config=mut,selected=selected,
                                         seeds={key:rng.getrandbits(64) for key in operators})
        same=newer==old_seeds and limits==old_budgets
        fresh,stopped=build_bank(newer,limits,rng,config,parent=old,
                                 inherited_structure=(old.structure,old_stops) if same else None,
                                 mutate_weights=rng.random()<mut.weight_probability)
        banks.append(fresh);seeds.append(newer);budgets.append(limits);stops.append(stopped)
    return dict(banks=banks,seeds=seeds,budgets=budgets,stops=stops)

def run(directory,first,second,*,seed=11,population=1000,generations=1000,episodes=500,resume=False):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    checkpoint=directory/'checkpoint.json.gz';rng=random.Random(seed)
    config=apply_structure_arguments(TrainingConfig(),{'structure_preset':'baseline'})
    settings=dict(schema_version=SCHEMA,seed=seed,population=population,generations=generations,
                  episodes=episodes,environment='light-grid',backend='gpu',learning='global-banks',
                  action_policy='episode-balanced-batch',coactivation='shared-feedback-available-slots',
                  speciation=True,source_paths=[str(first),str(second)])
    if resume:
        saved=read_z_artifact(checkpoint)
        if {k:v for k,v in saved['settings'].items() if k!='generations'}!={k:v for k,v in settings.items() if k!='generations'}:
            raise ValueError('Resume settings changed')
        members=[unpack(row) for row in saved['population']]
        history=saved['history'];version,state,gaussian=saved['rng'];rng.setstate((version,tuple(state),gaussian))
        niches=Niches(population,saved['niches']);(directory/'STOP').unlink(missing_ok=True)
    else:
        if checkpoint.exists():raise ValueError('Choose a fresh directory or use --resume')
        origins=[]
        for path in (first,second):
            data=read_z_artifact(path);origins.append(materialized_source(AgentSPlus.from_data(data)))
        if any((bank.width,bank.regions,bank.action_count)!=(24,6,12) for bank in origins):
            raise ValueError('Expected two 24-bit, six-region, twelve-action S+ specialists')
        original=dict(banks=origins,seeds=[list(bank.pairs.values()) for bank in origins],
                      budgets=[[0]*len(bank.ids) for bank in origins],stops=[[],[]])
        members=[original]+[unpack(pack(original)) for _ in range(population-1)]
        niches=Niches(population);niches.seed(signature(member['banks']) for member in members)
        history=[]
    split=task_split(seed);write_json(directory/'task-split.json',split)
    held=sample_tasks(f'direct-banks:{seed}:held',episodes,split['assessment'])
    def save():
        write_json(checkpoint,dict(schema_version=SCHEMA,settings=settings,history=history,
                                   population=[pack(member) for member in members],rng=rng.getstate(),
                                   niches=niches.to_data()),fast=True)
    def report(status):
        write_json(directory/'report.json',dict(status=status,pid=os.getpid(),config=settings,
                                                generation=len(history)))
    save();report('running')
    try:
        for generation in range(len(history),generations):
            if (directory/'STOP').exists():save();report('stopped');return
            started=time.perf_counter()
            task_set=sample_tasks(f'direct-banks:{seed}:train:{generation}',episodes,split['training'])
            models=[container(member['banks']) for member in members]
            results=scores_initial(models,task_set,seed=f'direct-banks:{seed}:replay:{generation}',
                                   bridge_learning=False,specialist_learning=True,direct_banks=True)
            order=sorted(range(population),key=lambda i:(-results[i]['successes'],i))
            winner=order[0]
            frozen=scores_initial([models[winner]],held,seed=f'direct-banks:{seed}:held',
                                  bridge_learning=False,specialist_learning=False,direct_banks=True)[0]
            learned=scores([results[winner]['state']],held,seed=f'direct-banks:{seed}:held',
                           bridge_learning=False,specialist_learning=False,direct_banks=True)[0]
            row=dict(generation=generation+1,mean=sum(r['successes'] for r in results)/(population*episodes),
                     best=results[winner]['successes']/episodes,held_out=frozen['successes']/episodes,
                     held_out_after_lifetime=learned['successes']/episodes,
                     specialist_pairs=[len(bank.ids) for bank in members[winner]['banks']],
                     bank_cover_updates=results[winner]['bank_cover_updates'],
                     elapsed_seconds=time.perf_counter()-started)
            row['mean_pairs_bank0']=sum(len(member['banks'][0].ids) for member in members)/population
            row['mean_pairs_bank1']=sum(len(member['banks'][1].ids) for member in members)/population
            row['mean_pairs']=row['mean_pairs_bank0']+row['mean_pairs_bank1']
            row['species_count']=sum(bool(group) for group in niches.group(order))
            history.append(row);write_json(directory/'history.json',history)
            write_json(directory/'best-population.json.gz',dict(schema_version=SCHEMA,
                       members=[dict(pack(members[i]),generation=generation+1,
                                     training_success=results[i]['successes']/episodes) for i in order[:19]]))
            if generation==0 or (generation+1)%10==0:
                write_json(directory/'adapted-champions'/f'{generation+1:05d}.json.gz',results[winner]['state'])
            descendants=[];assignments=[]
            for species,group in enumerate(niches.group(order)):
                if not group:continue
                survivors=group[:max(1,len(group)//2)]
                descendants.extend(members[i] for i in survivors);assignments.extend([species]*len(survivors))
                for _ in range(len(group)-len(survivors)):
                    parent_index=rng.choice(survivors);offspring=child(members[parent_index],rng,config)
                    descendants.append(offspring)
                    assignments.append(niches.classify(signature(offspring['banks']),
                                      parent=(signature(members[parent_index]['banks']),species)))
            members=descendants;niches.assignments=assignments
            save();report('running')
            print(f"Generation {generation+1}/{generations} | mean {row['mean']:.1%} | "
                  f"best {row['best']:.1%} | held {row['held_out']:.1%} | "
                  f"adapted {row['held_out_after_lifetime']:.1%} | "
                  f"pairs {row['specialist_pairs']}",flush=True)
        report('completed')
    except BaseException:
        report('failed');raise

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,required=True)
    parser.add_argument('--horizontal',type=Path,required=True)
    parser.add_argument('--vertical',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=11)
    parser.add_argument('--population',type=int,default=1000)
    parser.add_argument('--generations',type=int,default=1000)
    parser.add_argument('--episodes',type=int,default=500)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();run(args.directory,args.horizontal,args.vertical,seed=args.seed,
                                  population=args.population,generations=args.generations,
                                  episodes=args.episodes,resume=args.resume)

if __name__=='__main__':main()
