"""9600-bit Maxwell S+ specialist evolution. See research/maxwell/optimization."""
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
from .agent_s_plus_eyes_peer import Peer, fingerprint

POINTS = 1_000_000
REGIONS = 50
MOVES = 15


def world(seed=11, random_grid=False, maxwell_views=None):
    if not random_grid or maxwell_views is None:
        raise ValueError("Maxwell requires --random-grid and --maxwell-views")
    views = np.load(maxwell_views, allow_pickle=False)
    if views.shape != (648,150) or views.dtype != np.dtype('<u4'):
        raise ValueError("Expected 648 Maxwell poses with 150 packed words each")
    scene = cp.asarray(views)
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
                prev=(4*step+prev[:,nxt[:,0]]+prev[:,nxt[:,1]])/6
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


def _fast_frozen(models,wires,field,seed,move_cap,permutations=None):
    if os.environ.get("MAXWELL_FAST_FROZEN") != "1":
        return None
    if not models or not all((m.width,m.regions)==(9600,12) and len(m.ids)<=256 for m in models):
        return None
    from .agent_s_plus_eyes_fast import fast
    try:
        return fast(models,wires,field,seed,move_cap,permutations)
    except cp.cuda.memory.OutOfMemoryError:
        return None


def score_layouts(models,wires,field,seed,move_cap,progress,learning=True):
    """Overlap homogeneous batches while retaining each candidate's RNG and covering."""
    if not learning:
        fast_values=_fast_frozen(models,wires,field,seed,move_cap)
        if fast_values is not None:
            progress(0,len(models)*len(field[0]))
            # No updates during frozen selection. Return only the winner's starting covering.
            cover=(cp.arange(9600,dtype=cp.int32)[None,:],cp.zeros((1,9600*800),dtype=cp.float64),
                   cp.zeros(1,dtype=cp.int32))
            return fast_values,cover
    values=np.empty((len(models),13),dtype=np.int32)
    groups=[]
    for regions in sorted({m.regions for m in models}):
        indices=[i for i,m in enumerate(models) if m.regions==regions]
        batch = 12 if (regions == 12 and models[0].width == 9600
                       and os.environ.get("MAXWELL_SPLIT_COVER") == "1") else 4
        groups.extend(indices[i:i+batch] for i in range(0,len(indices),batch))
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
                                   retain=True,eyes=True,move_cap=move_cap,learning=learning,episode_chunk=1 if learning else 16)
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
                completed+=sum(len(indices) for indices,_,_ in active)*(1 if learning else 16)
                progress(0,completed)
            jobs=active
    return values,learned


def score_held_out(champion, field, seed, move_cap, cover):
    """Replay frozen and adapted versions together using identical random streams."""
    coords,scene=field
    perm,evidence,count=cover
    initial=cp.arange(champion.width,dtype=cp.int32)[None,:]
    fast_values=_fast_frozen([champion,champion],None,(coords,cp.repeat(scene,2,axis=0)),seed,move_cap,
                             cp.concatenate((initial,perm)))
    if fast_values is not None:
        return fast_values
    pair=(cp.concatenate((initial,perm)),cp.concatenate((cp.zeros_like(evidence),evidence)),
          cp.concatenate((cp.zeros_like(count),count)))
    return scores([champion,champion],(coords,cp.repeat(scene,2,axis=0)),seed,
                  learning=False,eyes=True,move_cap=move_cap,covering=pair)


def output_count(champ):
    """Distinct normal result terms reachable in one step at the initial budget.

    Pooling may permit additional reductions later. This counts structural
    possibilities, not how many terms an episode actually visits.
    """
    from .agent_s_frozen_resident import reduction_prefix
    plans=reduction_prefix(tuple(champ.terms.values()),champ.pair_terms,
        champ.reduction_seed,champ.ids,champ.regions*4*champ.reduction_budget*65,champ.max_nodes)
    return len({int(term) for term,_,status,cost in plans
                if status==0 and cost<=champ.reduction_budget})


def run(directory, population=64, episodes=64, generations=1000, seed=11, resume=False, move_cap=MOVES, random_grid=False, evolve_regions=False, maxwell_views=None, axis=None, wiring_mode='scrambled', held_episodes=500, insertion_probability=None, expand_population=False, peer_command=None, peer_replica=False, local_candidates=24, peer_check=False, fast_host=False, replay_batches=0, global_competition=False, adapt_selection=0, head_mutation=0.):
    if episodes>2000:raise ValueError("Episode count exceeds the fixed-point fitness accumulator")
    if not 1<=move_cap<=64:raise ValueError('Invalid move cap')
    directory=Path(directory)
    make_agent = build
    model_cls = AgentS
    if fast_host:
        from functools import partial
        from . import maxwell_host
        model_cls = maxwell_host.DenseAgentS
        make_agent = partial(build, agent_type=model_cls, draw_weights=maxwell_host.draw_weights)
    elif (directory/'checkpoint.zip').exists():
        raise ValueError('Dense checkpoint found. Use --fast-host or export before resuming.')
    dual=bool(peer_command or peer_replica)
    if dual and (not resume or not axis or not evolve_regions or expand_population):
        raise ValueError('Dual-host evaluation requires a matching specialist checkpoint on both hosts')
    if dual and (bool(peer_command)==peer_replica or not 0<local_candidates<population):
        raise ValueError('Invalid GPU peer configuration')
    scene,views,train,held=world(seed,random_grid,maxwell_views)
    view_bits=scene.shape[1]*32
    width=2*view_bits
    if axis and axis != "full":
        if not evolve_regions or width != 9600:
            raise ValueError('Specialist pilot requires 9600-bit Eyes')
        def allowed(task):
            start, goal = task
            if start//81 != goal//81:
                return False
            return start%81//9 == goal%81//9 if axis == 'horizontal' else start%9 == goal%9
        train = [task for task in train if allowed(task)]
        held = np.asarray([task for task in held if allowed(task)], dtype=np.int32)
    test=np.array(random.Random(f's:{seed}:held').sample(held.tolist(),held_episodes),np.int32)
    held_field=(cp.asarray(test),scene)
    from dataclasses import replace
    config=TrainingConfig()
    mutation=replace(config.mutation, subtree_probability=.45, term_probability=.30,
                     insertion_probability=.40, deletion_probability=.05)
    if not axis:
        config=replace(config,mutation=mutation)
    else:
        mutation=config.mutation
    if insertion_probability is not None:
        mutation=replace(config.mutation,insertion_probability=insertion_probability)
        config=replace(config,mutation=mutation)
    rng=random.Random(seed)
    settings=dict(environment='splus-eyes-maxwell' if maxwell_views else 'splus-eyes-rgb',goal_radius=1,fitness='1/max(1,closest_euclidean_distance)',backend='gpu',learning='global',
                  evidence_clock='local',feedback_half_life=10000,speciation=True,
                  population=population,episodes=episodes,held_episodes=len(test),
                  generations=generations,seed=seed,width=width,regions=REGIONS,
                  sensory_regions=REGIONS,chains_per_region=4,move_cap=move_cap,round_limit=64,
                  direction='mixed' if random_grid else 'horizontal',training_tasks=len(train),held_tasks=len(held),
                  views_sha256=hashlib.sha256(views.tobytes()).hexdigest())
    settings["mutation_rates"] = dict(subtree=mutation.subtree_probability,term=mutation.term_probability,
                                    insert=mutation.insertion_probability,delete=mutation.deletion_probability)
    if axis:
        settings.update(direction=axis, same_heading=axis != "full", wiring_mode=wiring_mode,
                        translations_per_round=1, regions=12)
    if not evolve_regions: raise ValueError("Use --evolve-regions for color eyes")
    if evolve_regions:
        settings.update(evolve_regions=not bool(axis), region_min=12 if axis else 50,
                        region_limit=12 if axis else 64, sensory_regions=12 if axis else 64,
                        free_turns=True)
    layout_rng=random.Random(f'eyes:{seed}:wiring')
    if axis and wiring_mode == 'paired':
        tiles = [[] for _ in range(12)]
        for eye in range(2):
            for y in range(20):
                for x in range(30):
                    tile = eye * 6 + (y//10)*3 + x//10
                    bit = (eye*600+y*30+x)*4
                    tiles[tile].extend(range(bit,bit+4))
        one_view = [bit for bits in zip(*tiles) for bit in bits]
        assert sorted(one_view) == list(range(view_bits))
        paired = one_view + [bit+view_bits for bit in one_view]
    settings.update(evolution_learning="frozen",champion_adaptation_episodes=16)
    wiring=[]
    history=[]
    members=[]
    niches=Niches(population)
    if replay_batches and (dual or not axis or wiring_mode!='paired' or not 1<=replay_batches*episodes<=2000):
        raise ValueError("Episodic replay requires a single paired Maxwell specialist and 1..2000 tasks")
    if adapt_selection and (not replay_batches or not global_competition or not 2<=adapt_selection<=population):
        raise ValueError("Adapted selection requires global competition, episodic replay and two or more finalists")
    if not 0<=head_mutation<=1:
        raise ValueError('Invalid probability of local motor-head mutation')
    options={}
    if replay_batches:
        options.update(replay_batches=replay_batches,selection_episodes=episodes*replay_batches,
                       replay_rng='episode-splitmix64-v1')
    if global_competition:
        options.update(selection='global-quarter-diverse-v2')
    if head_mutation:
        options.update(head_mutation=head_mutation)
    if adapt_selection:
        options.update(adapt_selection=adapt_selection,evolution_learning='periodic-shortlist',
                       selection_grounding_episodes=1)
    settings.update(options)
    if resume:
        saved=maxwell_host.load(directory) if fast_host else read_z_artifact(directory/'checkpoint.json.gz')
        expected={**settings,'generations':saved['settings']['generations']}
        if insertion_probability is not None:
            expected['mutation_rates']={**settings['mutation_rates'],
                'insert':saved['settings']['mutation_rates']['insert']}
        previous_population=saved['settings']['population']
        if expand_population:
            if population<previous_population or not axis:
                raise ValueError('Expansion requires a specialist and cannot shrink its population')
            expected['population']=previous_population
        if options and not set(('selection','replay_batches','head_mutation','adapt_selection')).intersection(saved['settings']):
            for key in options:expected.pop(key)
            expected['evolution_learning']='frozen'
        if saved['settings']!=expected:
            raise ValueError('Resume settings changed')
        history=saved['history']
        if history and (directory/'history.json').exists():
            previous=json.loads((directory/'history.json').read_text())
            if len(previous)==len(history) and previous[-1].get('generation')==history[-1]['generation']:
                for key in ('wall_seconds','checkpoint_seconds'):
                    if key in previous[-1]:history[-1][key]=previous[-1][key]
        if saved['settings']['mutation_rates']['insert'] != settings['mutation_rates']['insert']:
            write_json(directory/('insertion-change-%d.json' % (len(history)+1)),
                dict(generation=len(history)+1, before=saved['settings']['mutation_rates']['insert'],
                     after=settings['mutation_rates']['insert']))
        members=[(model_cls.from_data(r['individual']),[tuple(freeze(t) for t in pair) for pair in r['seeds']],
                  r['budgets'],r['stops']) for r in saved['population']]
        if evolve_regions:
            wiring=[r['wiring'] for r in saved['population']]
            v,state,g=saved['layout_rng']
            layout_rng.setstate((v,tuple(state),g))
        v,state,g=saved['rng']
        rng.setstate((v,tuple(state),g))
        niches=Niches(population,saved['niches'])
        del saved
        if population>previous_population:
            if len(members)!=previous_population or len(wiring)!=previous_population:
                raise ValueError('Incomplete parent checkpoint')
            extra_rng=random.Random(f'eyes:{seed}:expand:{len(history)}:{population}')
            for _ in range(population-previous_population):
                seeds=[tuple(generate_term(extra_rng,config.mutation.generator) for _ in range(2))
                       for _ in range(config.initial_pairs)]
                budgets=[config.chain_budget]*len(seeds)
                model,stops=make_agent(seeds,budgets,extra_rng,config,sensory_regions=12,
                                  sensory_width=width,action_count=6)
                members.append((model,seeds,budgets,stops))
                scrambled=extra_rng.sample(range(view_bits),view_bits)+extra_rng.sample(range(view_bits,width),view_bits)
                wiring.append(paired[:] if wiring_mode=='paired' else scrambled)
                niches.assignments.append(niches.classify(model.structure))
            write_json(directory/('expansion-%d.json' % (len(history)+1)),
                       dict(generation=len(history)+1,retained=previous_population,fresh=population-previous_population))

        (directory/'STOP').unlink(missing_ok=True)
    else:
        directory.mkdir(parents=True,exist_ok=False)
        for _ in range(population):
            seeds=[tuple(generate_term(rng,config.mutation.generator) for _ in range(2))
                   for _ in range(config.initial_pairs)]
            budgets=[config.chain_budget]*len(seeds)
            model,stops=make_agent(seeds,budgets,rng,config,sensory_regions=12 if axis else REGIONS,
                              sensory_width=width,action_count=6)
            if evolve_regions:
                model.regions=12 if axis else layout_rng.randint(50,64)
                scrambled=layout_rng.sample(range(view_bits),view_bits)+layout_rng.sample(range(view_bits,width),view_bits)
                wiring.append(paired[:] if axis and wiring_mode=='paired' else scrambled)
            members.append((model,seeds,budgets,stops))
        niches.seed(m.structure for m,*_ in members)
    def status(state,**progress):
        write_json(directory/'status.json',dict(status=state,pid=os.getpid(),config=settings,
                   gpu_mode=("dual GPU" if dual else "local fallback" if peer_failure else "single GPU"),
                   gpu_peer_failure=peer_failure,**progress))
    def checkpoint():
        rows=(dict(individual=m.to_data(),seeds=s,budgets=b,stops=t,
                   **({'wiring':wiring[i]} if evolve_regions else {})) for i,(m,s,b,t) in enumerate(members))
        state=dict(settings=settings,history=history,rng=rng.getstate(),niches=niches.to_data())
        if evolve_regions:state['layout_rng']=layout_rng.getstate()
        if fast_host:
            maxwell_host.save(directory,state,members,wiring if evolve_regions else None)
        else:
            write_json(directory/'checkpoint.json.gz',state,population=rows,fast=True)
    baseline_file=directory/'random-baseline.json'
    chance_key=hashlib.sha256(test.astype('<i4').tobytes()).hexdigest()
    if (baseline_file.exists() and
        json.loads(baseline_file.read_text()).get('tasks_sha256')==chance_key and
        json.loads(baseline_file.read_text()).get('action_budget')==move_cap and
        json.loads(baseline_file.read_text()).get('policy')=='uniform-six-v1'):
        cached=json.loads(baseline_file.read_text())
        chance,random_hits=cached['score'],cached['success']
    else:
        chance,random_hits=baseline(views,test,move_cap)
    write_json(directory/'random-baseline.json',dict(score=chance,success=random_hits,episodes=len(test),action_budget=move_cap,policy="uniform-six-v1",tasks_sha256=chance_key))
    write_json(directory/'held-tasks.json',test.tolist())
    if not resume:checkpoint()
    peer_failure=None
    peer=None
    if dual:
        try:
            peer=Peer(peer_command,peer_replica)
        except OSError as error:
            if peer_replica or peer_check:
                raise
            peer_failure=str(error)
            dual=False
    status('running',generation=len(history)+1)
    last_champ=None
    try:
        for generation in range(len(history)+1,generations+1):
            if (directory/'STOP').exists():
                status('stopped',generation=len(history))
                return
            start=time.monotonic()
            task_rng=random.Random(f's:{seed}:train:{generation-1}')
            evaluation_count=episodes*(replay_batches or 1)
            field=(cp.asarray(task_rng.choices(train,k=evaluation_count),dtype=cp.int32),scene)
            period_file=directory/'adapt-every'
            adapt_every=int(period_file.read_text()) if period_file.exists() else 1
            if adapt_every<1:raise ValueError('Invalid adaptation period')
            measure_adaptation=generation%adapt_every==0
            screen={}
            def progress(_,completed):
                status('running',generation=generation,episodes_completed=completed,
                       episodes_total=evaluation_count*population,elapsed_seconds=time.monotonic()-start)
            replay_seed=f's:{seed}:replay:{generation-1}'
            try:
                if dual:
                    started=time.monotonic()
                    digest=fingerprint(members,wiring,settings,field[0].get(),replay_seed,generation,niches.assignments)
                    if peer_replica:
                        request=peer.receive()
                        if request.get("op")=="stop":
                            status("stopped",generation=len(history))
                            return
                        if request != dict(op="evaluate",generation=generation,digest=digest,split=local_candidates):
                            raise ValueError("Diverged candidate, task or generation state across GPUs")
                        worker_start=time.monotonic()
                        remote,_=score_layouts([m for m,*_ in members[local_candidates:]],wiring[local_candidates:],
                                               field,replay_seed,move_cap,lambda *_:None,learning=False)
                        peer.send(dict(op="scores",generation=generation,digest=digest,values=remote.tolist(),
                                       seconds=time.monotonic()-worker_start))
                        result=peer.receive()
                        if result.get("op")!="merged" or result.get("generation")!=generation:
                            raise ValueError("Unexpected merged GPU scores")
                        values=np.asarray(result["values"],dtype=np.int32)
                        if values.shape!=(population,13) or not np.array_equal(values[local_candidates:],remote):
                            raise ValueError("Coordinator did not preserve remote GPU scores")
                    else:
                        peer.send(dict(op="evaluate",generation=generation,digest=digest,split=local_candidates))
                        local_start=time.monotonic()
                        local,_=score_layouts([m for m,*_ in members[:local_candidates]],wiring[:local_candidates],
                                              field,replay_seed,move_cap,progress,learning=False)
                        local_seconds=time.monotonic()-local_start
                        result=peer.receive()
                        if result.get("op")!="scores" or result.get("generation")!=generation or result.get("digest")!=digest:
                            raise ValueError("Remote GPU evaluated a different generation or input")
                        remote=np.asarray(result["values"],dtype=np.int32)
                        if remote.shape!=(population-local_candidates,13):
                            raise ValueError("Wrong number of results from the remote GPU")
                        values=np.concatenate((local,remote),axis=0)
                        peer_seconds=time.monotonic()-started
                        remote_seconds=float(result["seconds"])
                        if peer_check:
                            reference_start=time.monotonic()
                            reference,_=score_layouts([m for m,*_ in members],wiring,field,replay_seed,move_cap,
                                                      lambda *_:None,learning=False)
                            if not np.array_equal(reference,values):
                                raise ValueError("Dual-GPU score parity failed")
                            print(dict(parity_generation=generation,candidates=population,local=local_candidates,
                                       remote=population-local_candidates,dual_seconds=peer_seconds,
                                       local_shard_seconds=local_seconds,remote_shard_seconds=result["seconds"],
                                       local_only_seconds=time.monotonic()-reference_start),flush=True)
                        peer.send(dict(op="merged",generation=generation,values=values.tolist()))
                        progress(0,population*episodes)
            except (OSError,RuntimeError,ValueError) as error:
                if peer_replica or peer_check:
                    raise
                peer_failure=str(error)
                print(f"GPU peer rejected: {peer_failure}. Re-evaluating this generation locally.",flush=True)
                if peer:
                    peer.close()
                peer=None
                dual=False
            if replay_batches:
                from .maxwell_replay import replay as paired_replay
                values=paired_replay([m for m,*_ in members],wiring,field,replay_seed,move_cap)
                progress(0,evaluation_count*population)
                screen.update(evaluation_seconds=time.monotonic()-start,selection_episodes=evaluation_count,
                              selection_adapted=False)
                cover=(cp.arange(width,dtype=cp.int32)[None,:],cp.zeros((1,width*(width//12)),dtype=cp.float64),
                       cp.zeros(1,dtype=cp.int32))
            elif not dual and evolve_regions:
                values,cover=score_layouts([m for m,*_ in members],wiring,field,replay_seed,move_cap,progress,learning=False)
            elif not dual:
                values,cover=score_population([m for m,*_ in members],field,replay_seed,population,
                     lambda _:None,on_progress=progress,eyes=True,move_cap=move_cap,episode_chunk=1)
            rank=sorted(range(population),key=lambda i:-values[i,0])
            if global_competition:
                from .maxwell_selection import unique_first
                rank,unique_count=unique_first(rank,values)
                screen.update(distinct_replays=unique_count)
            if adapt_selection and measure_adaptation:
                from .maxwell_replay import adapt_rank
                shortlist=rank[:min(unique_count,adapt_selection)]
                used=set(map(tuple,field[0].get().tolist()))
                grounding=random.Random(f's:{seed}:ground:{generation}').choice([t for t in train if t not in used])
                status('running',generation=generation,phase='shortlist adaptation',
                       episodes_completed=evaluation_count*population,episodes_total=evaluation_count*population)
                reordered,detail=adapt_rank(shortlist,members,wiring,field,replay_seed,move_cap,
                                            grounding,values)
                rank[:len(shortlist)]=reordered
                screen.update(detail)
            winner=rank[0]
            champ=members[winner][0]
            if peer_replica:
                row=dict(generation=generation)
            else:
                if dual:
                    cover=(cp.arange(champ.width,dtype=cp.int32)[None,:],
                           cp.zeros((1,champ.width*((champ.width+champ.regions-1)//champ.regions)),dtype=cp.float64),
                           cp.zeros(1,dtype=cp.int32))
                if measure_adaptation:
                    assessment_started=time.monotonic()
                    status('running',generation=generation,phase='champion adaptation',
                           episodes_completed=evaluation_count*population,episodes_total=evaluation_count*population)
                    adapt_rng = random.Random(f"s:{seed}:adapt:{generation-1}")
                    used = set(map(tuple, field[0].get().tolist()))
                    adapt_tasks = cp.asarray(adapt_rng.sample([task for task in train if task not in used], 16), dtype=cp.int32)
                    adapt_scene = wire_scene(scene, [wiring[winner]])
                    _, cover = scores([champ], (adapt_tasks, adapt_scene), f"s:{seed}:adapt:replay",
                                      learning=True, retain=True, eyes=True, move_cap=move_cap, episode_chunk=1,
                                      on_chunk=lambda n: status("running",generation=generation,
                                          phase="champion adaptation",adaptation_completed=n,
                                          adaptation_total=16,elapsed_seconds=time.monotonic()-start))
                    screen["adaptation_seconds"]=time.monotonic()-assessment_started
                replay=f's:{seed}:held:replay'
                if evolve_regions:
                    held_field=(cp.asarray(test),wire_scene(scene,[wiring[winner]]))
                if replay_batches:
                    count=2 if measure_adaptation else 1
                    perms=cp.concatenate((cp.arange(width,dtype=cp.int32)[None,:],cover[0])) if measure_adaptation else None
                    compared=paired_replay([champ]*count,[wiring[winner]]*count,(cp.asarray(test),scene),
                                           replay,move_cap,perms)
                    frozen=compared[0]
                    adapted=compared[1] if measure_adaptation else None
                elif measure_adaptation:
                    frozen,adapted=score_held_out(champ,held_field,replay,move_cap,cover)
                else:
                    result=_fast_frozen([champ],None,held_field,replay,move_cap)
                    if result is None:
                        result=scores([champ],held_field,replay,learning=False,eyes=True,move_cap=move_cap)
                    frozen=result[0]
                    adapted=None
                row=dict(generation=generation,move_cap=move_cap,mean=float(values[:,0].mean()/(evaluation_count*POINTS)),
                         best=float(values[winner,0]/(evaluation_count*POINTS)),
                         held_out_frozen=float(frozen[0]/(len(test)*POINTS)),
                         frozen_goal_hits=float(frozen[12]/len(test)),adapted_goal_hits=float(adapted[12]/len(test)) if adapted is not None else None,
                         population_goal_hits=float(values[:,12].mean()/evaluation_count),
                         champion_goal_hits=float(values[winner,12]/evaluation_count),
                         held_out_after_lifetime=float(adapted[0]/(len(test)*POINTS)) if adapted is not None else None,
                         adaptation_interval=adapt_every,repertoire=len(champ.ids),
                         mean_repertoire=float(np.mean([len(m.ids) for m,*_ in members])),
                         species_count=len(set(niches.assignments)),champion_tested_predictions=int(values[winner,4]),
                         predictions=int(values[:,4].sum()),seconds=time.monotonic()-start)
                row.update(screen)
                row['champion_initial_output_terms']=output_count(champ)
                if screen.get('selection_adapted'):
                    row['best']=float(values[:,0].max()/(evaluation_count*POINTS))
                    row['selected_frozen_train']=float(values[winner,0]/(evaluation_count*POINTS))
                # Keep the actual adapted state in compact form, without dense JSON.
                if evolve_regions:
                    row.update(champion_regions=champ.regions,
                        region_counts=[sum(m.regions==n for m,*_ in members) for n in (range(12,13) if axis else range(50,65))])
                    write_json(directory/'champion-wiring.json',wiring[winner])
                if not fast_host or champ is not last_champ:
                    write_json(directory/'champion.json.gz',champ.to_data(),fast=True,
                               compresslevel=1 if fast_host else None)
                    last_champ=champ
                with (directory/'cover.tmp').open('wb') as file:
                    np.savez_compressed(file,permutation=cover[0].get(),evidence=cover[1].get(),count=cover[2].get())
                (directory/'cover.tmp').replace(directory/'champion-cover.npz')
            breeding_start=time.monotonic()
            inserted=developed=retained=0
            children=[]
            new_wiring=[]
            assignments=[]
            mut=config.mutation
            def reproduction_order():
                if global_competition:
                    from .maxwell_selection import competition_plan
                    keep, parents=competition_plan(rank,niches.assignments)
                    if screen.get('selection_adapted'):
                        from .maxwell_selection import adapt_offspring
                        parents=adapt_offspring(parents,rank,len(shortlist))
                    for j in keep:
                        yield j,niches.assignments[j],False
                    for j in parents:
                        yield j,niches.assignments[j],True
                    return
                for species,group in enumerate(niches.group(rank)):
                    if not group:continue
                    survivors=group[:max(1,len(group)//2)]
                    for j in survivors:
                        yield j,species,False
                    for _ in range(len(group)-len(survivors)):
                        yield rng.choice(survivors),species,True
            offspring=0
            for parent_id,species,breed in reproduction_order():
                if not breed:
                    children.append(members[parent_id])
                    if evolve_regions:new_wiring.append(wiring[parent_id])
                    assignments.append(species)
                else:
                    offspring+=1
                    parent,seeds,budgets,stops=members[parent_id]
                    rates=dict(subtree=mut.subtree_probability,term=mut.term_probability,
                               insert=mut.insertion_probability,delete=mut.deletion_probability)
                    new,budgets2,_=mutate_seed_pairs(seeds,budgets,config=mut,
                        selected={k:rng.random()<v for k,v in rates.items()},
                        seeds={k:rng.getrandbits(64) for k in rates})
                    unchanged=(new==seeds and budgets2==budgets)
                    local_head=head_mutation and rng.random()<head_mutation
                    child,stops2=make_agent(new,budgets2,rng,config,parent=parent,
                        inherited_structure=(parent.structure,stops) if unchanged else None,
                        mutate_weights=not local_head and rng.random()<mut.weight_probability)
                    if local_head:
                        # Preserve the inherited sensory associations for this mutation.
                        # A sparse, zero-mean perturbation. No environmental labels.
                        index=rng.randrange(len(child.term_ids))
                        for k in range(child.action_count):
                            child.action_logits[index][k]+=rng.gauss(0,1)
                        child.mode_logits[index][0]+=rng.gauss(0,1)
                    added=set(child.ids)-set(parent.ids)
                    developed+=len(added)
                    retained+=len(set(child.ids)&set(parent.ids))
                    inserted+=int(len(new)>len(seeds))
                    if evolve_regions:
                        wire=wiring[parent_id][:]
                        if not axis and layout_rng.random()<.15:
                            child.regions=layout_rng.choice([n for n in (parent.regions-1,parent.regions+1) if 50<=n<=64])
                        if not axis and layout_rng.random()<.25:
                            start=layout_rng.choice((0,view_bits))
                            i,j=layout_rng.sample(range(start,start+view_bits),2)
                            wire[i],wire[j]=wire[j],wire[i]
                        new_wiring.append(wire)
                    children.append((child,new,budgets2,stops2))
                    assignments.append(niches.classify(child.structure,parent=(parent.structure,species)))
            row.update(net_seed_insertions=inserted,new_developed_pairs=developed,
                       retained_parent_pairs=retained,offspring=offspring,
                       distinct_selected_pairs=len({q for m,_,_,_ in children for q in m.ids}))
            members=children
            if evolve_regions:wiring=new_wiring
            niches.assignments=assignments
            history.append(row)
            if not peer_replica:
                if dual:
                    row.update(gpu_local_candidates=local_candidates,gpu_remote_candidates=population-local_candidates,
                               evaluation_seconds=peer_seconds,gpu_local_seconds=local_seconds,
                               gpu_remote_seconds=remote_seconds)
                checkpoint_start=time.monotonic()
                row['breeding_seconds']=checkpoint_start-breeding_start
                checkpoint()
                row['checkpoint_seconds']=time.monotonic()-checkpoint_start
                row['wall_seconds']=time.monotonic()-start
                write_json(directory/'history.json',history,fast=True)

                print(dict(row,checkpoint_and_history_seconds=time.monotonic()-checkpoint_start,
                           wall_seconds=time.monotonic()-start),flush=True)
    except BaseException:
        status('failed',generation=len(history))
        raise
    finally:
        if peer:
            peer.close()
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
    parser.add_argument('--axis', choices=('horizontal','vertical','full'))
    parser.add_argument('--wiring-mode', choices=('paired','scrambled'), default='scrambled')
    parser.add_argument('--held-episodes', type=int,default=500)
    parser.add_argument('--insertion-probability',type=float)
    parser.add_argument('--expand-population',action='store_true')
    parser.add_argument('--peer-command',type=Path)
    parser.add_argument('--peer-replica',action='store_true')
    parser.add_argument('--local-candidates',type=int,default=24)
    parser.add_argument('--peer-check',action='store_true')
    parser.add_argument('--fast-host',action='store_true',
                        help='Use dense float64 rows, native Gaussian draws and atomic checkpoint.zip')
    parser.add_argument('--global-competition',action='store_true')
    parser.add_argument('--replay-batches',type=int,default=0)
    parser.add_argument('--adapt-selection',type=int,default=0)
    parser.add_argument('--head-mutation',type=float,default=0.)
    run(**vars(parser.parse_args()))
