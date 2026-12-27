"""S+ evolution on the offline S+ Eyes 2.3 world, with packed GPU coverings."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time

import cupy as cp
import numpy as np

from ..agent_z_speciation import Niches
from ..evolution import TrainingConfig
from ..experiment import write_json
from ..initialize import generate_term
from ..mutation import mutate_seed_pairs
from ..repertoire import freeze
from .agent_s import AgentS
from .agent_s_experiment import build
from .agent_s_plus_rgb332 import score_population, scores
from .agent_z_experiment import read_z_artifact

DATA = Path(__file__).with_name('eye_geometry')
WIDTH = 3456
REGIONS = 6
MOVES = 30


def world():
    views = np.fromfile(DATA/'views.bin', np.uint8).reshape(648,432)
    held = np.load(DATA/'held.npy', allow_pickle=False)
    bits = ((views[:,:,None] >> np.arange(3,-1,-1)) & 1).reshape(648,1728)
    scene = cp.asarray(np.packbits(bits,axis=1,bitorder='little').view(np.uint32))
    ids = [row.tobytes() for row in views]
    excluded = {ids[g] for _,g in held}
    # Match the APK's horizontal task geometry, withholding every target image
    # that appears in the game, including aliases at other poses.
    train = [(s,g) for s in range(648) for g in range(648)
             if (s%81)//9 == (g%81)//9 and 1 <= abs(s%9-g%9) <= 3
             and (s//81)%2 == (g//81)%2 and ids[g] not in excluded and ids[s]!=ids[g]]
    return scene,views,train,held


def baseline(views,tasks):
    dx = [0,1,1,1,0,-1,-1,-1]
    dy = [-1,-1,0,1,1,1,0,-1]
    def transitions(p):
        h,cell=divmod(p,81)
        yield (h-1)%8*81+cell
        yield (h+1)%8*81+cell
        for off in (0,4,6,2):
            d=(h+off)%8
            x=min(8,max(0,cell%9+dx[d]))
            y=min(8,max(0,cell//9+dy[d]))
            yield h*81+y*9+x
    nxt=np.array([list(transitions(i)) for i in range(648)])
    goals,idx=np.unique(tasks[:,1],return_inverse=True)
    matches=np.all(views[goals,None,:]==views[None,:,:],axis=2)
    probability=matches.astype(float)
    for _ in range(MOVES):
        probability=np.where(matches,1.,probability[:,nxt].mean(axis=2))
    return float(probability[idx,tasks[:,0]].mean())


def run(directory, population=32, episodes=16, generations=1000, seed=11, resume=False):
    directory=Path(directory)
    scene,views,train,held=world()
    test=np.array(random.Random(f's:{seed}:held').sample(held.tolist(),500),np.int32)
    held_field=(cp.asarray(test),scene)
    config=TrainingConfig()
    rng=random.Random(seed)
    settings=dict(environment='splus-eyes-2.3',backend='gpu',learning='global',
                  evidence_clock='local',feedback_half_life=10000,speciation=True,
                  population=population,episodes=episodes,held_episodes=len(test),
                  generations=generations,seed=seed,width=WIDTH,regions=REGIONS,
                  sensory_regions=REGIONS,chains_per_region=4,move_cap=MOVES,round_limit=64,
                  direction='horizontal',training_tasks=len(train),held_tasks=len(held),
                  views_sha256=hashlib.sha256(views.tobytes()).hexdigest())
    history=[]
    members=[]
    niches=Niches(population)
    if resume:
        saved=read_z_artifact(directory/'checkpoint.json.gz')
        if saved['settings']!={**settings,'generations':saved['settings']['generations']}:
            raise ValueError('Resume settings changed')
        history=saved['history']
        members=[(AgentS.from_data(r['individual']),[tuple(freeze(t) for t in pair) for pair in r['seeds']],
                  r['budgets'],r['stops']) for r in saved['population']]
        v,state,g=saved['rng']
        rng.setstate((v,tuple(state),g))
        niches=Niches(population,saved['niches'])
        (directory/'STOP').unlink(missing_ok=True)
    else:
        directory.mkdir(parents=True,exist_ok=False)
        for _ in range(population):
            seeds=[tuple(generate_term(rng,config.mutation.generator) for _ in range(2))
                   for _ in range(config.initial_pairs)]
            budgets=[config.chain_budget]*len(seeds)
            model,stops=build(seeds,budgets,rng,config,sensory_regions=REGIONS,
                              sensory_width=WIDTH,action_count=6)
            members.append((model,seeds,budgets,stops))
        niches.seed(m.structure for m,*_ in members)
    def status(state,**progress):
        write_json(directory/'status.json',dict(status=state,pid=os.getpid(),config=settings,**progress))
    def checkpoint():
        rows=(dict(individual=m.to_data(),seeds=s,budgets=b,stops=t) for m,s,b,t in members)
        write_json(directory/'checkpoint.json.gz',dict(settings=settings,history=history,
                   rng=rng.getstate(),niches=niches.to_data()),population=rows,fast=True)
    chance=baseline(views,test)
    write_json(directory/'random-baseline.json',dict(success=chance,episodes=len(test),action_budget=MOVES))
    write_json(directory/'held-tasks.json',test.tolist())
    if not resume:checkpoint()
    status('running',generation=len(history)+1)
    try:
        for generation in range(len(history)+1,generations+1):
            if (directory/'STOP').exists():
                status('stopped',generation=len(history))
                return
            start=time.monotonic()
            task_rng=random.Random(f's:{seed}:train:{generation-1}')
            field=(cp.asarray(task_rng.choices(train,k=episodes),dtype=cp.int32),scene)
            def progress(_,completed):
                status('running',generation=generation,episodes_completed=completed,
                       episodes_total=episodes*population,elapsed_seconds=time.monotonic()-start)
            values,cover=score_population([m for m,*_ in members],field,
                     f's:{seed}:replay:{generation-1}',population,lambda _:None,
                     on_progress=progress,eyes=True,episode_chunk=1)
            rank=sorted(range(population),key=lambda i:-values[i,0])
            winner=rank[0]
            champ=members[winner][0]
            replay=f's:{seed}:held:replay'
            frozen=scores([champ],held_field,replay,learning=False,eyes=True)[0,0]
            adapted=scores([champ],held_field,replay,learning=False,eyes=True,covering=cover)[0,0]
            row=dict(generation=generation,move_cap=MOVES,mean=float(values[:,0].mean()/episodes),
                     best=float(values[winner,0]/episodes),held_out_frozen=float(frozen/len(test)),
                     held_out_after_lifetime=float(adapted/len(test)),repertoire=len(champ.ids),
                     mean_repertoire=float(np.mean([len(m.ids) for m,*_ in members])),
                     species_count=len(set(niches.assignments)),champion_tested_predictions=int(values[winner,4]),
                     predictions=int(values[:,4].sum()),seconds=time.monotonic()-start)
            # Keep the actual adapted state in compact form, without dense 3456² JSON.
            write_json(directory/'champion.json.gz',champ.to_data(),fast=True)
            with (directory/'cover.tmp').open('wb') as file:
                np.savez_compressed(file,permutation=cover[0].get(),evidence=cover[1].get(),count=cover[2].get())
            (directory/'cover.tmp').replace(directory/'champion-cover.npz')
            children=[]
            assignments=[]
            mut=config.mutation
            for species,group in enumerate(niches.group(rank)):
                if not group:continue
                survivors=group[:max(1,len(group)//2)]
                for j in survivors:
                    children.append(members[j])
                    assignments.append(species)
                for _ in range(len(group)-len(survivors)):
                    parent,seeds,budgets,stops=members[rng.choice(survivors)]
                    rates=dict(subtree=mut.subtree_probability,term=mut.term_probability,
                               insert=mut.insertion_probability,delete=mut.deletion_probability)
                    new,budgets2,_=mutate_seed_pairs(seeds,budgets,config=mut,
                        selected={k:rng.random()<v for k,v in rates.items()},
                        seeds={k:rng.getrandbits(64) for k in rates})
                    unchanged=(new==seeds and budgets2==budgets)
                    child,stops2=build(new,budgets2,rng,config,parent=parent,
                        inherited_structure=(parent.structure,stops) if unchanged else None,
                        mutate_weights=rng.random()<mut.weight_probability)
                    children.append((child,new,budgets2,stops2))
                    assignments.append(niches.classify(child.structure,parent=(parent.structure,species)))
            members=children
            niches.assignments=assignments
            history.append(row)
            checkpoint()
            write_json(directory/'history.json',history)
            print(row,flush=True)
    except BaseException:
        status('failed',generation=len(history))
        raise
    status('completed',generation=len(history))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,required=True)
    for name,default in [('population',32),('episodes',16),('generations',1000),('seed',11)]:
        parser.add_argument('--'+name,type=int,default=default)
    parser.add_argument('--resume',action='store_true')
    run(**vars(parser.parse_args()))
