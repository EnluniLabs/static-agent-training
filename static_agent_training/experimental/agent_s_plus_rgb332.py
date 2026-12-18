"""S+ navigation pilot on static RGB332 food layouts, evaluated on CUDA."""
import argparse
from functools import lru_cache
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
from .agent_z_experiment import read_z_artifact
from .agent_s_experiment import build
from .agent_s_frozen_resident import reduction_prefix
from .agent_s_plus import AgentSPlus
from .grid_2d_environment import Grid2D
from .universal_grid import FoodGrid, Scene, gradient_terrain

WIDTH = 200
REGIONS = 4
SLOTS = 16
ROUNDS = 64


def tasks(seed, count, terrain="food"):
    chooser = random.Random(seed)
    coordinates = []
    scenes = np.zeros((count, 49, 7), dtype=np.uint32)
    for i in range(count):
        if terrain == 'gradient':
            scene = Scene(ground=gradient_terrain())
            start = chooser.randrange(49)
        elif terrain == 'food':
            world = FoodGrid(chooser.getrandbits(64))
            scene, start = world.scene, world.position
        else:
            raise ValueError('Unknown training terrain')
        views = [scene.measurement(p) for p in range(49)]
        groups = scene.position_targets()
        # Choose distinct observable goals, rather than overweighting views
        # that happen to be obtainable in many physical cells.
        desired = chooser.choice([view for view in groups if view != views[start]])
        coordinates.append((start, groups[desired][0]))
        bits = np.unpackbits(np.frombuffer(b''.join(views), dtype=np.uint8)).reshape(49, WIDTH)
        for j in range(WIDTH):
            scenes[i,:,j//32] |= bits[:,j].astype(np.uint32) << (j%32)
    return cp.asarray(coordinates,dtype=cp.int32),cp.asarray(scenes)


@lru_cache(maxsize=64)
def kernel(qmax):
    src = Path(__file__).resolve().parents[1] / 'native/agent_s_plus_rgb332.cu'
    defines = f'#define QMAX {qmax}\n#define REGMAX {SLOTS}\n#define CHAINS_PER_REGION 4\n'
    code=defines+src.read_text()
    options=('--std=c++17','--fmad=false')
    return cp.RawKernel(code,'learning_population',options=options),cp.RawKernel(
        code,'prepare_support',options=options)


def scores(models, field, seed, *, learning=True, covering=None, retain=False):
    models=list(models); n=len(models)
    qmax=max(len(m.ids) for m in models); tmax=max(len(m.term_ids) for m in models)
    plans=np.zeros((n,qmax,4),dtype=np.int32)
    weights=np.zeros((n,qmax,WIDTH+1))
    logits=np.zeros((n,tmax,WIDTH))
    gates=np.zeros((n,tmax))
    motor=np.zeros((n,tmax,9))
    for i,m in enumerate(models):
        if (m.width,m.regions)!=(WIDTH,REGIONS):
            raise ValueError('RGB332 uses 200 bits and four regions')
        q,t=len(m.ids),len(m.term_ids)
        plans[i,:q]=reduction_prefix(tuple(m.terms.values()),m.pair_terms,
            m.reduction_seed,m.ids,SLOTS*m.reduction_budget*(ROUNDS+1),m.max_nodes)
        weights[i,:q]=m.embedding;logits[i,:t]=m.expectations
        gates[i,:t]=np.asarray(m.mode_logits)[:,0]
        row=np.asarray(m.action_logits);motor[i,:t]=np.exp(row-row.max(axis=1,keepdims=True))
    to_i=lambda x:cp.asarray(x,dtype=cp.int32)
    plans=to_i(plans);weights=cp.asarray(weights);logits=cp.asarray(logits)
    gates=cp.asarray(gates);motor=cp.asarray(motor)
    def sigmoid(x):
        exp=cp.exp(-cp.abs(x))
        return cp.where(x>=0,1/(1+exp),exp/(1+exp))
    output=sigmoid(logits);gates=sigmoid(gates)
    grid=Grid2D()
    moves=to_i([grid.actions[k] for k in sorted(grid.actions)])
    rng=cp.asarray(np.tile(np.asarray(random.Random(seed).getstate()[1],
                                    dtype=np.uint32)[:,None],(1,n)))
    if covering is None:
        permutations=cp.tile(cp.arange(WIDTH,dtype=cp.int32),(n,1))
        evidence=cp.zeros((n,WIDTH*(WIDTH//REGIONS)),dtype=cp.float64)
        count=cp.zeros(n,dtype=cp.int32)
    else:
        permutations,evidence,count=(x.copy() for x in covering)
    stats=cp.zeros((n,13),dtype=cp.int32);updates=cp.zeros(n,dtype=cp.int32)
    run,prep=kernel(qmax)
    support=cp.empty((n,tmax,WIDTH,2),dtype=cp.float64)
    size=n*tmax*WIDTH
    prep(((size+255)//256,),(256,),(np.int32(size),logits,support))
    coords,scenes=field
    run((n,),(32,),(np.int32(n),coords,scenes,np.int32(len(coords)),rng,
        to_i([len(m.ids) for m in models]),to_i([REGIONS]*n),to_i([m.reduction_budget for m in models]),
        plans,weights,output,gates,motor,moves,np.int32(tmax),np.int32(ROUNDS),stats,logits,
        permutations,evidence,count,updates,np.float64(10000),np.int32(learning),support))
    result=cp.asnumpy(stats)
    return (result,(permutations,evidence,count)) if retain else result


def random_baseline(field):
    """Exact hit probability for a random motor wire at each of 12 moves."""
    coordinates,scenes=(cp.asnumpy(v) for v in field)
    grid=Grid2D()
    steps=np.array([[min(6,max(0,p//7+c%3-1))*7+min(6,max(0,p%7+c//3-1))
                     for c in grid.actions.values()] for p in range(49)])
    rates=[]
    for (start,target),scene in zip(coordinates,scenes):
        goal=np.all(scene==scene[target],axis=1)
        probability=goal.astype(float)
        for _ in range(12):
            probability=np.where(goal,1.,probability[steps].mean(axis=1))
        rates.append(probability[start])
    return float(np.mean(rates))


def run(directory, population, generations, episodes, seed, resume=False, terrain="food"):
    if min(population,generations,episodes)<1:
        raise ValueError('Training counts must be positive')
    config=TrainingConfig();rng=random.Random(seed)
    if resume:
        saved=read_z_artifact(directory/'checkpoint.json.gz')
        expected=dict(population=population,episodes=episodes,seed=seed,width=WIDTH,regions=REGIONS)
        if (saved['config'].get('terrain','food')!=terrain or
            any(saved['config'].get(k)!=v for k,v in expected.items())):
            raise ValueError('Resume settings do not match the checkpoint')
        history=saved['history']
        if generations<=len(history):raise ValueError('Target must exceed the last saved generation')
        members=[(AgentS.from_data(row['individual']),
                  [tuple(freeze(term) for term in pair) for pair in row['seeds']],
                  row['budgets'],row['stops']) for row in saved['population']]
        v,state,g=saved['rng'];rng.setstate((v,tuple(state),g))
        niches=Niches(population,saved['niches'])
    else:
        directory.mkdir(parents=True,exist_ok=False)
        history=[]
        members=[]
        for _ in range(population):
            seeds=[tuple(generate_term(rng,config.mutation.generator) for _ in range(2))
                   for _ in range(config.initial_pairs)]
            budgets=[config.chain_budget for _ in seeds]
            m,stops=build(seeds,budgets,rng,config,sensory_regions=REGIONS,sensory_width=WIDTH)
            members.append((m,seeds,budgets,stops))
        niches=Niches(population);niches.seed(m.structure for m,*_ in members)
    held=tasks(f'rgb332:{seed}:held',episodes,terrain)
    settings=dict(population=population,generations=generations,episodes=episodes,seed=seed,
                  backend='gpu',width=WIDTH,regions=REGIONS,chains_per_region=4,
                  terrain=terrain,scene=('smooth RGB332 ground' if terrain=='gradient' else 'static food layouts'),held_out_random=random_baseline(held))
    def status(state):
        write_json(directory/'status.json',dict(status=state,pid=os.getpid(),config=settings))
    status('running')
    try:
        for generation in range(len(history)+1,generations+1):
            if (directory/'STOP').exists():
                status('stopped');return
            started=time.monotonic()
            training=tasks(f'rgb332:{seed}:train:{generation}',episodes,terrain)
            replay=f'rgb332:{seed}:replay:{generation}'
            values,cover=scores([m for m,*_ in members],training,replay,retain=True)
            rank=sorted(range(population),key=lambda j:-values[j,0])
            best=rank[0];champion=members[best][0]
            learned=tuple(x[best:best+1] for x in cover)
            frozen=scores([champion],held,'rgb332:held:policy',learning=False)[0,0]
            adapted=scores([champion],held,'rgb332:held:policy',learning=False,covering=learned)[0,0]
            p=cp.asnumpy(learned[0][0]).tolist()
            evidence=np.zeros((WIDTH,WIDTH))
            compact=cp.asnumpy(learned[1][0])
            for i in range(WIDTH):
                evidence[i,i%REGIONS::REGIONS]=compact[i*50:(i+1)*50]
            save=AgentSPlus(champion,permutation=p,evidence=evidence.tolist(),
                           evidence_count=int(learned[2][0]),adaptation='global',
                           embedding=[[r[0]]+[r[i+1] for i in p] for r in champion.embedding],
                           expectations=[[r[i] for i in p] for r in champion.expectations])
            write_json(directory/'champion.json.gz',save.to_data())
            row=dict(generation=generation,mean=float(values[:,0].mean()/episodes),
                     best=float(values[best,0]/episodes),held_out_frozen=float(frozen/episodes),
                     held_out_after_lifetime=float(adapted/episodes),pairs=len(champion.ids),
                     seconds=time.monotonic()-started)
            history.append(row)
            write_json(directory/'history.json',history)
            print(row,flush=True)
            children=[];assignments=[]
            mutation=config.mutation
            for species,group in enumerate(niches.group(rank)):
                if not group:continue
                survivors=group[:max(1,len(group)//2)]
                for j in survivors:
                    children.append(members[j]);assignments.append(species)
                for _ in range(len(group)-len(survivors)):
                    parent,seeds,budgets,stops=members[rng.choice(survivors)]
                    probabilities={'subtree':mutation.subtree_probability,
                                   'term':mutation.term_probability,
                                   'insert':mutation.insertion_probability,
                                   'delete':mutation.deletion_probability}
                    new,budgets2,_=mutate_seed_pairs(seeds,budgets,config=mutation,
                        selected={k:rng.random()<v for k,v in probabilities.items()},
                        seeds={k:rng.getrandbits(64) for k in probabilities})
                    unchanged=(new==seeds and budgets2==budgets)
                    child,stops2=build(new,budgets2,rng,config,parent=parent,
                        inherited_structure=(parent.structure,stops) if unchanged else None,
                        mutate_weights=rng.random()<mutation.weight_probability)
                    children.append((child,new,budgets2,stops2))
                    assignments.append(niches.classify(child.structure,parent=(parent.structure,species)))
            members=children;niches.assignments=assignments
            write_json(directory/'checkpoint.json.gz',dict(config=settings,history=history,
                population=[dict(individual=m.to_data(),seeds=s,budgets=b,stops=t)
                            for m,s,b,t in members],rng=rng.getstate(),niches=niches.to_data()))
    except Exception:
        status('failed');raise
    status('completed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',required=True,type=Path)
    for key,default in [('population',32),('generations',100),('episodes',32),('seed',11)]:
        parser.add_argument('--'+key,type=int,default=default)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--terrain',choices=('food','gradient'),default='food')
    run(**vars(parser.parse_args()))
