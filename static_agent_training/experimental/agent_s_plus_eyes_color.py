"""S+ evolution on the offline S+ Eyes 3.1 world, with packed GPU coverings."""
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
from .agent_s_plus_rgb332 import score_population, scores, _score_steps
from .agent_z_experiment import read_z_artifact

DATA = Path(__file__).with_name('eye_geometry_432_rgb')
WIDTH = 10368
POINTS = 1_000_000
REGIONS = 50
MOVES = 15


def world(seed=11, random_grid=False, maxwell_views=None):
    if not random_grid:
        raise ValueError("Use --random-grid for Eyes")
    if maxwell_views is None:
        views = np.fromfile(DATA/'views.bin', np.uint8).reshape(648,1296)
        bits = ((views[:,:,None] >> np.arange(3,-1,-1)) & 1).reshape(648,5184)
        scene = cp.asarray(np.packbits(bits,axis=1,bitorder='little').view(np.uint32))
    else:
        views = np.load(maxwell_views, allow_pickle=False)
        if views.shape != (648,96) or views.dtype != np.dtype('<u4'):
            raise ValueError("Expected 648 Maxwell poses with 96 packed words each")
        scene = cp.asarray(views)
    if random_grid:
        # Uniform start and goal poses across the entire board. Hold out entire
        # goal cells, including their different viewing directions.
        cells = set(random.Random(f"eyes:{seed}:cells").sample(range(81),16))
        ids = [row.tobytes() for row in views]
        withheld = {ids[g] for g in range(648) if g%81 in cells}
        train,held = [],[]
        for g in range(648):
            if g%81 not in cells and ids[g] in withheld:
                continue
            group = held if g%81 in cells else train
            for start in range(648):
                dx = start%9-g%9
                dy = start%81//9-g%81//9
                if dx*dx+dy*dy>1:
                    group.append((start,g))
        return scene,views,train,np.asarray(held,dtype=np.int32)
    ids = [row.tobytes() for row in views]
    excluded = {ids[g] for _,g in held}
    # Match the APK's horizontal task geometry, withholding every target image
    # that appears in the game, including aliases at other poses.
    train = [(s,g) for s in range(648) for g in range(648)
             if (s%81)//9 == (g%81)//9 and 2 <= abs(s%9-g%9) <= 3
             and (s//81)%2 == (g//81)%2 and ids[g] not in excluded and ids[s]!=ids[g]]
    return scene,views,train,held


def baseline(views,tasks,move_cap=MOVES):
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
    poses=np.arange(648)
    squared=(goals[:,None]%9-poses%9)**2+(goals[:,None]%81//9-poses%81//9)**2
    # Exact random policy: integrate the probability of ever reaching each
    # distance threshold, including the initial position.
    score=np.zeros(len(tasks))
    previous=0.
    hits=None
    for radius in np.unique(squared):
        if radius<1:continue
        if radius>np.max(squared[idx,tasks[:,0]]):break
        inside=squared<=radius
        probability=inside.astype(float)
        for _ in range(move_cap):
            # Integrate free turns before the next translation (geometric series).
            step=probability[:,nxt[:,2:]].mean(axis=2)
            prev=step
            for _ in range(32):
                prev=(2*step+prev[:,nxt[:,0]]+prev[:,nxt[:,1]])/4
            probability=np.where(inside,1.,prev)
        reached=probability[idx,tasks[:,0]]
        if radius==1:hits=float(reached.mean())
        score+=(reached-previous)*round(POINTS/np.sqrt(radius))/POINTS
        previous=reached
    assert np.all(previous==1)
    return float(score.mean()),hits


def wire_scene(scene, wires):
    """Reorder sensor channels per individual before the lifetime covering."""
    bits = ((scene[:,:,None] >> cp.arange(32,dtype=cp.uint32)) & 1).reshape(648,-1).astype(cp.uint8)
    order = cp.asarray(wires,dtype=cp.int32)
    # The first and second half each gather from the corresponding physical
    # view. A bit's source side must travel with it when wiring is mutated.
    view_bits = scene.shape[1]*32
    indices = order % view_bits
    current = cp.take(bits, indices, axis=1).transpose(1,0,2)
    # A pose table holds both halves for each candidate. Each half is packed
    # independently, with the unused final 16 bits left clear.
    half = current.reshape(len(wires),648,2,view_bits)
    packed = cp.sum(half.reshape(len(wires),648,2,view_bits//8,8) << cp.arange(8,dtype=cp.uint8),axis=-1,dtype=cp.uint8)
    return packed.view(cp.uint32).reshape(len(wires),648,2*scene.shape[1])


def score_layouts(models,wires,field,seed,move_cap,progress):
    """Overlap homogeneous batches while retaining each candidate's RNG and covering."""
    values=np.empty((len(models),13),dtype=np.int32)
    groups=[]
    for regions in sorted({m.regions for m in models}):
        indices=[i for i,m in enumerate(models) if m.regions==regions]
        groups.extend(indices[i:i+4] for i in range(0,len(indices),4))
    best=None
    learned=None
    completed=0
    # Keep a bounded number of independent CUDA blocks in flight.
    cp.cuda.get_current_stream().synchronize()
    for start in range(0,len(groups),12):
        jobs=[]
        for indices in groups[start:start+12]:
            stream=cp.cuda.Stream(non_blocking=True)
            with stream:
                scene=wire_scene(field[1],[wires[i] for i in indices])
                steps=_score_steps([models[i] for i in indices],(field[0],scene),seed,
                                   retain=True,eyes=True,move_cap=move_cap,episode_chunk=1)
                jobs.append((indices,stream,steps))
        while jobs:
            active=[]
            for indices,stream,steps in jobs:
                with stream:
                    end,result=next(steps)
                    if result is None:
                        active.append((indices,stream,steps))
                        continue
                    batch,cover=result
                    values[indices]=batch
                    local=int(batch[:,0].argmax())
                    winner=indices[local]
                    if best is None or (-values[winner,0],winner)<(-values[best,0],best):
                        best=winner
                        learned=tuple(x[local:local+1].copy() for x in cover)
            for _,stream,_ in jobs:
                stream.synchronize()
            if active:
                completed+=sum(len(indices) for indices,_,_ in active)
                progress(0,completed)
            jobs=active
    return values,learned


def score_held_out(champion, field, seed, move_cap, cover):
    """Replay frozen and adapted versions together using identical random streams."""
    coords,scene=field
    perm,evidence,count=cover
    initial=cp.arange(champion.width,dtype=cp.int32)[None,:]
    pair=(cp.concatenate((initial,perm)),cp.concatenate((cp.zeros_like(evidence),evidence)),
          cp.concatenate((cp.zeros_like(count),count)))
    return scores([champion,champion],(coords,cp.repeat(scene,2,axis=0)),seed,
                  learning=False,eyes=True,move_cap=move_cap,covering=pair)


def run(directory, population=64, episodes=64, generations=1000, seed=11, resume=False, move_cap=MOVES, random_grid=False, evolve_regions=False, maxwell_views=None):
    if episodes>2000:raise ValueError("Episode count exceeds the fixed-point fitness accumulator")
    if not 1<=move_cap<=64:raise ValueError('Invalid move cap')
    directory=Path(directory)
    scene,views,train,held=world(seed,random_grid,maxwell_views)
    view_bits=scene.shape[1]*32
    width=2*view_bits
    test=np.array(random.Random(f's:{seed}:held').sample(held.tolist(),500),np.int32)
    held_field=(cp.asarray(test),scene)
    config=TrainingConfig()
    rng=random.Random(seed)
    settings=dict(environment='splus-eyes-maxwell' if maxwell_views else 'splus-eyes-rgb',goal_radius=1,fitness='1/max(1,closest_euclidean_distance)',backend='gpu',learning='global',
                  evidence_clock='local',feedback_half_life=10000,speciation=True,
                  population=population,episodes=episodes,held_episodes=len(test),
                  generations=generations,seed=seed,width=width,regions=REGIONS,
                  sensory_regions=REGIONS,chains_per_region=4,move_cap=move_cap,round_limit=64,
                  direction='mixed' if random_grid else 'horizontal',training_tasks=len(train),held_tasks=len(held),
                  views_sha256=hashlib.sha256(views.tobytes()).hexdigest())
    if not evolve_regions: raise ValueError("Use --evolve-regions for color eyes")
    if evolve_regions:
        settings.update(evolve_regions=True,region_min=50,region_limit=64,sensory_regions=64,free_turns=True)
    layout_rng=random.Random(f'eyes:{seed}:wiring')
    wiring=[]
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
        if evolve_regions:
            wiring=[r['wiring'] for r in saved['population']]
            v,state,g=saved['layout_rng']
            layout_rng.setstate((v,tuple(state),g))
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
                              sensory_width=width,action_count=6)
            if evolve_regions:
                model.regions=layout_rng.randint(50,64)
                wiring.append(layout_rng.sample(range(view_bits),view_bits)+layout_rng.sample(range(view_bits,width),view_bits))
            members.append((model,seeds,budgets,stops))
        niches.seed(m.structure for m,*_ in members)
    def status(state,**progress):
        write_json(directory/'status.json',dict(status=state,pid=os.getpid(),config=settings,**progress))
    def checkpoint():
        rows=(dict(individual=m.to_data(),seeds=s,budgets=b,stops=t,
                   **({'wiring':wiring[i]} if evolve_regions else {})) for i,(m,s,b,t) in enumerate(members))
        state=dict(settings=settings,history=history,rng=rng.getstate(),niches=niches.to_data())
        if evolve_regions:state['layout_rng']=layout_rng.getstate()
        write_json(directory/'checkpoint.json.gz',state,population=rows,fast=True)
    baseline_file=directory/'random-baseline.json'
    if baseline_file.exists():
        cached=json.loads(baseline_file.read_text())
        chance,random_hits=cached['score'],cached['success']
    else:
        chance,random_hits=baseline(views,test,move_cap)
    write_json(directory/'random-baseline.json',dict(score=chance,success=random_hits,episodes=len(test),action_budget=move_cap))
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
            replay_seed=f's:{seed}:replay:{generation-1}'
            if evolve_regions:
                values,cover=score_layouts([m for m,*_ in members],wiring,field,replay_seed,move_cap,progress)
            else:
                values,cover=score_population([m for m,*_ in members],field,replay_seed,population,
                     lambda _:None,on_progress=progress,eyes=True,move_cap=move_cap,episode_chunk=1)
            rank=sorted(range(population),key=lambda i:-values[i,0])
            winner=rank[0]
            champ=members[winner][0]
            replay=f's:{seed}:held:replay'
            if evolve_regions:
                held_field=(cp.asarray(test),wire_scene(scene,[wiring[winner]]))
            frozen,adapted=score_held_out(champ,held_field,replay,move_cap,cover)
            row=dict(generation=generation,move_cap=move_cap,mean=float(values[:,0].mean()/(episodes*POINTS)),
                     best=float(values[winner,0]/(episodes*POINTS)),
                     held_out_frozen=float(frozen[0]/(len(test)*POINTS)),
                     frozen_goal_hits=float(frozen[12]/len(test)),adapted_goal_hits=float(adapted[12]/len(test)),
                     population_goal_hits=float(values[:,12].mean()/episodes),
                     champion_goal_hits=float(values[winner,12]/episodes),
                     held_out_after_lifetime=float(adapted[0]/(len(test)*POINTS)),repertoire=len(champ.ids),
                     mean_repertoire=float(np.mean([len(m.ids) for m,*_ in members])),
                     species_count=len(set(niches.assignments)),champion_tested_predictions=int(values[winner,4]),
                     predictions=int(values[:,4].sum()),seconds=time.monotonic()-start)
            # Keep the actual adapted state in compact form, without dense JSON.
            if evolve_regions:
                row.update(champion_regions=champ.regions,
                    region_counts=[sum(m.regions==n for m,*_ in members) for n in range(50,65)])
                write_json(directory/'champion-wiring.json',wiring[winner])
            write_json(directory/'champion.json.gz',champ.to_data(),fast=True)
            with (directory/'cover.tmp').open('wb') as file:
                np.savez_compressed(file,permutation=cover[0].get(),evidence=cover[1].get(),count=cover[2].get())
            (directory/'cover.tmp').replace(directory/'champion-cover.npz')
            children=[]
            new_wiring=[]
            assignments=[]
            mut=config.mutation
            for species,group in enumerate(niches.group(rank)):
                if not group:continue
                survivors=group[:max(1,len(group)//2)]
                for j in survivors:
                    children.append(members[j])
                    if evolve_regions:new_wiring.append(wiring[j])
                    assignments.append(species)
                for _ in range(len(group)-len(survivors)):
                    parent_id=rng.choice(survivors)
                    parent,seeds,budgets,stops=members[parent_id]
                    rates=dict(subtree=mut.subtree_probability,term=mut.term_probability,
                               insert=mut.insertion_probability,delete=mut.deletion_probability)
                    new,budgets2,_=mutate_seed_pairs(seeds,budgets,config=mut,
                        selected={k:rng.random()<v for k,v in rates.items()},
                        seeds={k:rng.getrandbits(64) for k in rates})
                    unchanged=(new==seeds and budgets2==budgets)
                    child,stops2=build(new,budgets2,rng,config,parent=parent,
                        inherited_structure=(parent.structure,stops) if unchanged else None,
                        mutate_weights=rng.random()<mut.weight_probability)
                    if evolve_regions:
                        wire=wiring[parent_id][:]
                        if layout_rng.random()<.15:
                            child.regions=layout_rng.choice([n for n in (parent.regions-1,parent.regions+1) if 50<=n<=64])
                        if layout_rng.random()<.25:
                            start=layout_rng.choice((0,view_bits))
                            i,j=layout_rng.sample(range(start,start+view_bits),2)
                            wire[i],wire[j]=wire[j],wire[i]
                        new_wiring.append(wire)
                    children.append((child,new,budgets2,stops2))
                    assignments.append(niches.classify(child.structure,parent=(parent.structure,species)))
            members=children
            if evolve_regions:wiring=new_wiring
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
    for name,default in [('population',64),('episodes',64),('generations',1000),('seed',11)]:
        parser.add_argument('--'+name,type=int,default=default)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--random-grid',action='store_true')
    parser.add_argument('--evolve-regions',action='store_true')
    parser.add_argument('--move-cap',type=int,default=MOVES)
    parser.add_argument('--maxwell-views',type=Path)
    run(**vars(parser.parse_args()))
