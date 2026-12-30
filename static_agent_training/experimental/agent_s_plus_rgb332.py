"""S+ navigation pilot on static RGB332 food layouts, evaluated on CUDA."""
import argparse
from functools import lru_cache
from math import isqrt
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
from .universal_grid import FoodGrid, Scene, banded_gradient_terrain, gradient_terrain, rgb_gradient, rgb_measurement

VIEW_BITS = 200
WIDTH = 2 * VIEW_BITS
REGIONS = 4
SLOTS = 16
ROUNDS = 64
LOCAL_GOAL_RADIUS = 3


def geometry(terrain):
    if terrain in ('rgb444-gradient', 'rgb888-gradient'):
        return 10, 7
    return (10, 5) if terrain == 'local-gradient' else (7, 5)


def colour_width(terrain):
    return {'rgb444-gradient': 12, 'rgb888-gradient': 24}.get(terrain, 8)


def tasks(seed, count, terrain="food", axis="mixed"):
    if axis not in ("mixed", "horizontal", "vertical"):
        raise ValueError("Unknown goal axis")
    if axis not in ("mixed", "horizontal", "vertical"):
        raise ValueError("Unknown goal axis")
    chooser = random.Random(seed)
    size, field = geometry(terrain)
    colour_bits = colour_width(terrain)
    view_bits = field * field * colour_bits
    words = (view_bits + 31) // 32
    coordinates = []
    packed = []
    single_cell = terrain in ('local-gradient', 'rgb444-gradient', 'rgb888-gradient')

    def render(scene):
        views = [scene.measurement(p) for p in range(size*size)]
        bits = np.unpackbits(np.frombuffer(b''.join(views), dtype=np.uint8))
        bits = bits.reshape(size*size, view_bits)
        encoded = np.zeros((size*size, words), dtype=np.uint32)
        for j in range(view_bits):
            encoded[:,j//32] |= bits[:,j].astype(np.uint32) << (j%32)
        return encoded, views, scene.position_targets()

    if colour_bits > 8:
        channel_bits = colour_bits // 3
        colours = rgb_gradient(size,channel_bits)
        samples = np.asarray([rgb_measurement(colours,size,field,p,channel_bits)
                              for p in range(size*size)], dtype=np.uint32)
        bits = ((samples[:,:,None] >> np.arange(colour_bits-1,-1,-1)) & 1).reshape(size*size,view_bits)
        encoded = np.zeros((size*size,words),dtype=np.uint32)
        for j in range(view_bits):
            encoded[:,j//32] |= bits[:,j].astype(np.uint32) << (j%32)
        fixed = encoded, None, None
    elif terrain == 'food':
        fixed = None
    elif terrain in ('gradient', 'banded-gradient', 'local-gradient'):
        ground = banded_gradient_terrain() if terrain == 'banded-gradient' else gradient_terrain(size)
        fixed = render(Scene(ground=ground, size=size, field=field))
        colours = ground
    else:
        raise ValueError('Unknown training terrain')

    for _ in range(count):
        if fixed is None:
            world = FoodGrid(chooser.getrandbits(64))
            encoded, views, groups = render(world.scene)
            start = world.position
        else:
            encoded, views, groups = fixed
            start = chooser.randrange(size*size)
        if single_cell:
            x, y = start % size, start // size
            radius = field // 2 if colour_bits > 8 else LOCAL_GOAL_RADIUS
            nearby = [(a,b) for b in range(max(0,y-radius),min(size,y+radius+1))
                      for a in range(max(0,x-radius),min(size,x+radius+1))]
            if colour_bits > 8:
                target = chooser.choice([b*size+a for a,b in nearby if b*size+a != start and
                                         (axis == "mixed" or (b == y if axis == "horizontal" else a == x))])
            else:
                target = chooser.choice([b*size+a for a,b in nearby if b*size+a != start
                                         and (axis == "mixed" or (b == y if axis == "horizontal" else a == x))
                                         and colours.count(colours[b*size+a]) == 1])
        else:
            if axis != "mixed":
                raise ValueError("Axis filtering requires local goals")
            desired = chooser.choice([view for view in groups if view != views[start]])
            target = groups[desired][0]
        coordinates.append((start, target))
        packed.append(encoded)
    return cp.asarray(coordinates,dtype=cp.int32),cp.asarray(np.stack(packed))


@lru_cache(maxsize=64)
def kernel(qmax, width, size, view_bits, regions=REGIONS, eyes=False, move_cap=12, wired=False, split_cover=False):
    src = Path(__file__).resolve().parents[1] / 'native/agent_s_plus_rgb332.cu'
    defines = f'#define QMAX {qmax}\n#define REGMAX {regions*4}\n#define CHAINS_PER_REGION 4\n#define NREGIONS {regions}\n'
    code=defines+f'#define SIGNAL_WIDTH {width}\n#define GRID_SIZE {size}\n#define VIEW_WIDTH {view_bits}\n'+src.read_text()
    if wired and regions==1:code='#define BLOCK_COVER 1\n'+code
    if wired:code='#define SPLUS_EYES_WIRING 1\n'+code
    if eyes:code='#define SPLUS_EYES 1\n'+code
    if eyes and width in (864,6144,9600,10368):code=f'#define EYES_MOVE_LIMIT {move_cap}\n'+'#define SPLUS_DISTANCE 1\n'+code
    if eyes and width == 9600 and regions == 12:
        code='#define MAXWELL_SINGLE_TRANSLATION 1\n'+code
    if split_cover:
        code='#define MAXWELL_SPLIT_COVER 1\n'+code
    options=('--std=c++17','--fmad=false')
    return cp.RawKernel(code,'learning_population',options=options,enable_cooperative_groups=split_cover),cp.RawKernel(
        code,'prepare_support',options=options)


def scores(models, field, seed, *, batch_size=128, retain=False, covering=None, **options):
    models=list(models)
    if not models or batch_size<1:
        raise ValueError("Evaluation requires models and a positive batch size")
    if len(models)<=batch_size:
        return _score_batch(models,field,seed,retain=retain,covering=covering,**options)
    results=[]
    states=[]
    for start in range(0,len(models),batch_size):
        end=start+batch_size
        inputs=None if covering is None else tuple(value[start:end] for value in covering)
        batch_field=(field[0],field[1][start:end]) if options.get("eyes") and field[1].ndim==3 else field
        batch=_score_batch(models[start:end],batch_field,seed,retain=retain,covering=inputs,**options)
        if retain:
            values,state=batch
            states.append(tuple(cp.asnumpy(value) for value in state))
        else:
            values=batch
        results.append(values)
    values=np.concatenate(results)
    if retain:
        return values,tuple(cp.asarray(np.concatenate(parts)) for parts in zip(*states))
    return values


def _score_batch(models, field, seed, *, learning=True, covering=None, retain=False,
                 optimize_cover=True, parallel_cover=True, episode_chunk=64, on_chunk=None, eyes=False, move_cap=12):
    steps=_score_steps(models,field,seed,learning=learning,covering=covering,retain=retain,
                       optimize_cover=optimize_cover,parallel_cover=parallel_cover,
                       episode_chunk=episode_chunk,eyes=eyes,move_cap=move_cap)
    for end,result in steps:
        if result is not None:return result
        cp.cuda.get_current_stream().synchronize()
        if on_chunk is not None:on_chunk(end)


def _score_steps(models, field, seed, *, learning=True, covering=None, retain=False,
                 optimize_cover=True, parallel_cover=True, episode_chunk=64, eyes=False, move_cap=12):
    if episode_chunk<1:
        raise ValueError("Episode chunk size must be positive")
    models=list(models); n=len(models)
    width = models[0].width
    regions = models[0].regions
    if not 1<=regions<=(64 if eyes and width in (6144,9600,10368) else 10 if eyes and width==864 else 8) or (width%regions and not (eyes and width in (864,6144,9600,10368))):
        raise ValueError("Invalid region count for sensory width")
    size = isqrt(field[1].shape[1])
    qmax=max(len(m.ids) for m in models); tmax=max(len(m.term_ids) for m in models)
    plans=np.zeros((n,qmax,4),dtype=np.int32)
    weights=np.zeros((n,qmax,width+1))
    logits=np.zeros((n,tmax,width))
    gates=np.zeros((n,tmax))
    motor=np.zeros((n,tmax,6 if eyes else 9))
    for i,m in enumerate(models):
        if (m.width,m.regions)!=(width,regions):
            raise ValueError('All RGB332 candidates must use the same width and region count')
        q,t=len(m.ids),len(m.term_ids)
        plans[i,:q]=reduction_prefix(tuple(m.terms.values()),m.pair_terms,
            m.reduction_seed,m.ids,(regions*4)*m.reduction_budget*(ROUNDS+1),m.max_nodes)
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
    moves=to_i([0,1,2,5,8,10] if eyes else [grid.actions[k] for k in sorted(grid.actions)])
    rng=cp.asarray(np.tile(np.asarray(random.Random(seed).getstate()[1],
                                    dtype=np.uint32)[None,:],(n,1)))
    if covering is None:
        permutations=cp.tile(cp.arange(width,dtype=cp.int32),(n,1))
        evidence=cp.zeros((n,width*((width+regions-1)//regions)),dtype=cp.float64)
        count=cp.zeros(n,dtype=cp.int32)
    else:
        permutations,evidence,count=(cp.array(x,copy=True) for x in covering)
    stats=cp.zeros((n,13),dtype=cp.int32);updates=cp.zeros(n,dtype=cp.int32)
    split_cover = (eyes and width == 9600 and regions == 12 and n <= 12
                   and learning and optimize_cover and parallel_cover
                   and os.environ.get("MAXWELL_SPLIT_COVER") == "1")
    run,prep=kernel(qmax, width, size, {208: 200, 312: 300, 600: 588, 1200: 1176}.get(width, width//2),regions,eyes,move_cap,eyes and field[1].ndim==3,split_cover)
    support=cp.empty((n,tmax,width,2),dtype=cp.float64)
    size=n*tmax*width
    prep(((size+255)//256,),(256,),(np.int32(size),logits,support))
    cols = (width+regions-1)//regions
    warps = regions if learning and optimize_cover and parallel_cover else 1
    if width in (6144,9600,10368):
        warps=min(warps,16)
        costs=np.uint64(0)
    else:
        costs = cp.empty((n,warps,cols,cols),dtype=cp.float64) if learning and optimize_cover else np.uint64(0)
    coords,scenes=field
    pairs=to_i([len(m.ids) for m in models])
    region_counts=to_i([regions]*n)
    budgets=to_i([m.reduction_budget for m in models])
    if eyes and width != 9600 and qmax > cols+1:
        raise ValueError("Too many pairs for activation scratch")
    shared_bytes=regions*(16*(cols+1)+8) if eyes else 0
    if eyes and field[1].ndim==3 and regions==1:
        shared_bytes+=96
        if learning and optimize_cover:warps=8
    if width in (6144,9600,10368):
        # One workspace per region, stored after the cost matrices.
        scratch = n*regions*(2*(cols+1)+1)
        if split_cover:
            scratch += n*regions*12
        prediction_words = n*regions*4*(width//64)
        costs = cp.empty(n*warps*cols*cols+scratch+prediction_words,dtype=cp.float64)
        shared_bytes=0
    if eyes and shared_bytes:
        run.max_dynamic_shared_size_bytes=shared_bytes
    commands = cp.empty((n,2048), dtype=cp.uint8) if split_cover else None
    for start in range(0,len(coords),episode_chunk):
        end=min(start+episode_chunk,len(coords))
        if split_cover:
            commands.fill(0)
        run((n*(regions+1) if split_cover else n,),(128 if split_cover else 32*warps,),(np.int32(n),coords[start:end],scenes if eyes else scenes[start:end],np.int32(end-start),rng,
            pairs,region_counts,budgets,
            plans,weights,output,gates,motor,moves,np.int32(tmax),np.int32(ROUNDS),stats,logits,
            permutations,evidence,count,updates,np.float64(10000),np.int32(learning),support,costs)+((commands,) if split_cover else ()),shared_mem=shared_bytes)
        # Keep launches short so the desktop can service other GPU work.
        yield end,None
    result=cp.asnumpy(stats)
    yield len(coords),(result,(permutations,evidence,count)) if retain else result


def score_population(models, field, seed, batch_size, on_batch, *, on_progress=None, **options):
    """Keep only the generation winner's covering on device."""
    results=[]
    best=-1
    learned=None
    for start in range(0,len(models),batch_size):
        group=models[start:start+batch_size]
        def progress(end):
            if on_progress is not None:
                on_progress(start, start*len(field[0]) + end*len(group))
        batch_field=(field[0],field[1][start:start+len(group)]) if options.get("eyes") and field[1].ndim==3 else field
        values,cover=_score_batch(group,batch_field,seed,retain=True,on_chunk=progress,**options)
        results.append(values)
        winner=int(values[:,0].argmax())
        score=int(values[winner,0])
        if score>best:
            best=score
            learned=tuple(value[winner:winner+1].copy() for value in cover)
        del cover
        on_batch(start+len(group))
    return np.concatenate(results),learned


def random_baseline(field, *, goal_bits=0):
    """Exact hit probability for a random motor wire at each of 12 moves."""
    coordinates,scenes=(cp.asnumpy(v) for v in field)
    grid=Grid2D()
    size = isqrt(scenes.shape[1])
    steps=np.array([[min(size-1,max(0,p//size+c%3-1))*size+
                     min(size-1,max(0,p%size+c//3-1))
                     for c in grid.actions.values()] for p in range(size*size)])
    rates=[]
    for (start,target),scene in zip(coordinates,scenes):
        if goal_bits > 8:
            goal = np.arange(size*size) == target
        elif goal_bits:
            centre = goal_bits * (25//2)
            colours = (scene[:,centre//32] >> (centre%32)) & ((1 << goal_bits)-1)
            goal = colours == colours[target]
        else:
            goal=np.all(scene==scene[target],axis=1)
        probability=goal.astype(float)
        for _ in range(12):
            probability=np.where(goal,1.,probability[steps].mean(axis=1))
        rates.append(probability[start])
    return float(np.mean(rates))


def run(directory, population, generations, episodes, seed, resume=False, terrain="food",
        regions=REGIONS, batch_size=128, checkpoint_interval=1, axis="mixed"):
    if min(population,generations,episodes,batch_size,checkpoint_interval)<1:
        raise ValueError('Training counts must be positive')
    size, field = geometry(terrain)
    colour_bits = colour_width(terrain)
    goal_bits = colour_bits if terrain in ('local-gradient', 'rgb444-gradient', 'rgb888-gradient') else 0
    view_bits = field * field * colour_bits
    width = view_bits + (goal_bits or view_bits)
    goal_radius = field // 2 if goal_bits > 8 else LOCAL_GOAL_RADIUS
    if not 1<=regions<=8 or width%regions:
        raise ValueError('Invalid region count for sensory width')
    if axis not in ("mixed", "horizontal", "vertical"):
        raise ValueError("Unknown goal axis")
    config=TrainingConfig();rng=random.Random(seed)
    if resume:
        saved=read_z_artifact(directory/'checkpoint.json.gz')
        expected=dict(population=population,episodes=episodes,seed=seed,width=width,regions=regions)
        if goal_bits:
            expected['goal_radius'] = goal_radius
        if (saved['config'].get('terrain','food')!=terrain or
            any(saved['config'].get(k)!=v for k,v in expected.items())):
            raise ValueError('Resume settings do not match the checkpoint')
        if saved["config"].get("axis", "mixed") != axis:
            raise ValueError("Resume axis does not match checkpoint")
        history=saved['history']
        if saved['config'].get('axis', 'mixed') != axis:raise ValueError('Resume axis mismatch')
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
            m,stops=build(seeds,budgets,rng,config,sensory_regions=regions,sensory_width=width)
            members.append((m,seeds,budgets,stops))
        niches=Niches(population);niches.seed(m.structure for m,*_ in members)
    held=tasks(f'rgb332:{seed}:held',episodes,terrain,axis)
    settings=dict(population=population,generations=generations,episodes=episodes,seed=seed,
                  backend='gpu',width=width,regions=regions,chains_per_region=4,batch_size=batch_size,checkpoint_interval=checkpoint_interval,
                  terrain=terrain,axis=axis,grid_size=size,field_size=field,scene={'gradient': 'smooth RGB332 ground',
                      'banded-gradient': 'RGB332 ground with diagonal blue bands',
                      'food': 'static food layouts',
                      'local-gradient': 'smooth RGB332 ground with local goals',
                      'rgb444-gradient': 'smooth RGB444 ground with distance attenuation',
                      'rgb888-gradient': 'smooth RGB888 ground with distance attenuation'}[terrain],held_out_random=random_baseline(held,goal_bits=goal_bits))
    if goal_bits:
        settings['goal_radius'] = goal_radius
    def status(state, **progress):
        write_json(directory/'status.json',dict(status=state,pid=os.getpid(),config=settings,**progress))

    def checkpoint():
        records=(dict(individual=m.to_data(),seeds=s,budgets=b,stops=t) for m,s,b,t in members)
        write_json(directory/'checkpoint.json.gz',dict(config=settings,history=history,
            rng=rng.getstate(),niches=niches.to_data()),population=records,fast=True)
    saved_generation=len(history)
    status('running',checkpoint_generation=saved_generation)
    try:
        for generation in range(len(history)+1,generations+1):
            if (directory/'STOP').exists():
                if history and saved_generation!=len(history):checkpoint()
                status('stopped');return
            started=time.monotonic()
            training=tasks(f'rgb332:{seed}:train:{generation}',episodes,terrain,axis)
            replay=f'rgb332:{seed}:replay:{generation}'
            def progress(evaluated, completed):
                status('running', generation=generation, evaluated=evaluated,
                       episodes_completed=completed, elapsed_seconds=time.monotonic()-started,
                       checkpoint_generation=saved_generation)
            progress(0, 0)
            values,learned=score_population([m for m,*_ in members],training,replay,batch_size,
                lambda evaluated: progress(evaluated, evaluated*episodes), on_progress=progress)
            rank=sorted(range(population),key=lambda j:-values[j,0])
            best=rank[0];champion=members[best][0]
            frozen=scores([champion],held,'rgb332:held:policy',learning=False)[0,0]
            adapted=scores([champion],held,'rgb332:held:policy',learning=False,covering=learned)[0,0]
            p=cp.asnumpy(learned[0][0]).tolist()
            evidence=np.zeros((width,width))
            compact=cp.asnumpy(learned[1][0])
            for i in range(width):
                evidence[i,i%regions::regions]=compact[i*(width//regions):(i+1)*(width//regions)]
            save=AgentSPlus(champion,permutation=p,evidence=evidence.tolist(),
                           evidence_count=int(learned[2][0]),adaptation='global',
                           embedding=[[r[0]]+[r[i+1] for i in p] for r in champion.embedding],
                           expectations=[[r[i] for i in p] for r in champion.expectations])
            write_json(directory/'champion.json.gz',save.to_data(),fast=True)
            row=dict(generation=generation,mean=float(values[:,0].mean()/episodes),
                     best=float(values[best,0]/episodes),held_out_frozen=float(frozen/episodes),
                     held_out_after_lifetime=float(adapted/episodes),pairs=len(champion.ids),
                     seconds=time.monotonic()-started)
            history.append(row)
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
            row['seconds']=time.monotonic()-started
            if generation==1 or generation%checkpoint_interval==0 or generation==generations:
                checkpoint()
                saved_generation=generation
            row['seconds']=time.monotonic()-started
            write_json(directory/'history.json',history)
            print(row,flush=True)
    except Exception:
        status('failed');raise
    status('completed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',required=True,type=Path)
    for key,default in [('population',32),('generations',100),('episodes',32),('seed',11)]:
        parser.add_argument('--'+key,type=int,default=default)
    parser.add_argument('--regions',type=int,default=REGIONS)
    parser.add_argument('--axis',choices=('mixed','horizontal','vertical'),default='mixed')
    parser.add_argument('--batch-size',type=int,default=128)
    parser.add_argument('--checkpoint-interval',type=int,default=1)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--terrain',choices=('food','gradient','banded-gradient','local-gradient','rgb444-gradient','rgb888-gradient'),default='food')
    run(**vars(parser.parse_args()))
