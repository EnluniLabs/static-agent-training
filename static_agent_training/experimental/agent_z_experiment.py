"""Reproducible Agent Z evolution and held-out assessment."""
import argparse
from dataclasses import asdict
from functools import partial
from pathlib import Path
import random
from time import perf_counter

from .. import serialization
from ..evolution import partitions
from ..experiment import write_json
from ..initialize import generate_term, pair_id
from ..mutation import mutate_seed_pairs
from ..structure_profiles import apply_structure_arguments
from ..evolution import TrainingConfig
from .agent_z import AgentZ, Structure
from .agent_z_plus import AgentZPlus
from ..repertoire import freeze
import gzip
from math import ceil
from .agent_z_environment import LightsOut, NumberLine, NeighborNumberLine, BalancedNeighborNumberLine
from .agent_z_kernels import NativeKernels, PythonKernels


def read_z_artifact(path):
    path = Path(path)
    with (gzip.open(path, 'rt', encoding='utf-8') if path.suffix == '.gz'
          else path.open(encoding='utf-8')) as handle:
        return serialization.load(handle)


def read_checkpoint(directory, family, *, metadata_only=False):
    if family == 'agent-neo':
        from .agent_neo_checkpoint import FILENAME, read
        path = directory / FILENAME
        if path.is_file():
            return read(path, metadata_only=metadata_only)
    return read_z_artifact(directory / 'checkpoint.json.gz')


def build(seeds, budgets, rng, kernels, regions, config, *, parent=None,
          inherited_structure=None, mutate_weights=True, family="agent-z", exploration=.05, width=8, categorical_actions=False, evolved_mode=False, balanced_interface=False):
    structure, stops = inherited_structure or Structure.develop(
        seeds, budget=budgets, seed=rng.getrandbits(64),
        max_nodes=config.development.max_nodes,
        max_transitions=config.development.max_transitions)

    def weights(key, name, size):
        if parent is not None and key in parent.index:
            row = (getattr(parent, name)[parent.index[key]] if name != 'expectations' else
                   [v for action in parent.expectations[parent.index[key]] for v in action])
            return ([value + rng.gauss(0, config.mutation.weight_stddev) for value in row]
                    if mutate_weights else row)
        return [rng.gauss(0, 0.5) for _ in range(size)]

    if family == 'agent-q':
        from .agent_q import AgentQ
        rows = [weights(key, 'expectations', 72) for key in structure.pairs]
        agent = AgentQ(structure, [weights(key, 'embedding', 9) for key in structure.pairs],
                       [[row[i:i+8] for i in range(0,72,8)] for row in rows],
                       regions=regions, exploration=exploration, kernels=kernels)
        return agent, stops
    if family == 'agent-neo':
        from .agent_neo import ALPHABET, SPATIAL_ALPHABET, AgentNEO
        spatial = parent.spatial if parent is not None else width == 8
        alphabet = parent.alphabet if parent is not None else (SPATIAL_ALPHABET if spatial else ALPHABET)
        adaptive = parent.adaptive_emission if parent is not None else spatial
        continuations = []
        for key in structure.pairs:
            if parent is not None and key in parent.index:
                row = weights(key, 'continuation', len(alphabet) + int(adaptive))
            else:
                row = weights(key, 'continuation', len(alphabet))
                if adaptive:
                    row.append(0.)
            continuations.append(row)
        return AgentNEO(
            structure, [weights(key, 'embedding', 33 if spatial else len(alphabet) * regions)
                        for key in structure.pairs], continuations,
            regions=regions, alphabet=alphabet, spatial=spatial,
            adaptive_emission=adaptive), stops
    agent_type = AgentZPlus if family == 'agent-z-plus' else AgentZ
    agent = agent_type(structure, [weights(key, 'embedding', width + 1) for key in structure.pairs],
                   [weights(key, 'continuation', width) for key in structure.pairs],
                   regions=regions, kernels=kernels,
                   **({'action_logits': [weights(key, 'action_logits', 9) for key in structure.pairs]}
                      if family == 'agent-z-plus' and (parent.action_logits is not None if parent is not None else categorical_actions) else {}),
                   **({'mode_logits': [weights(key, 'mode_logits', 1) for key in structure.pairs]}
                      if family == 'agent-z-plus' and (parent.mode_logits is not None if parent is not None else evolved_mode) else {}),
                   **({'balanced_input': parent.balanced_input if parent is not None else balanced_interface}
                      if family == 'agent-z-plus' else {}))
    return agent, stops


def evaluate(agent, tasks, *, seed, round_limit=64, learning='both', trace=False, return_weights=False, action_policy="batch", environment="original", efficiency_bonus=0.):
    if action_policy != "batch" and not (action_policy == "vote" and isinstance(agent, AgentZPlus)):
        raise ValueError("Voting is available for Agent Z+")
    puzzle = environment in ("lights-out", "lights-out-2x2")
    if environment != "original" and not (puzzle and isinstance(agent, AgentZPlus) and action_policy == "batch"):
        raise ValueError("Unsupported Agent Z evaluation environment or policy")
    neighbors = isinstance(agent, AgentZPlus) and not puzzle and agent.width == 24
    if agent.width != (16 if puzzle else 24 if neighbors else 8):
        raise ValueError("Agent Z signal width does not match the environment")
    rates = dict(empirical_rate=0.05 if learning in ('both', 'empirical') else 0,
                 structural_rate=0.05 if learning in ('both', 'structural') else 0)
    if isinstance(agent.kernels, NativeKernels):
        result = agent.kernels.evaluate(agent, tasks, random.Random(seed), round_limit=round_limit,
                                      trace=trace, return_weights=return_weights, action_policy=action_policy,
                                      environment=environment, metrics=bool(efficiency_bonus), **rates)
        if efficiency_bonus:
            result['fitness'] = result['successes'] + efficiency_bonus * (
                result['successes'] - result['successful_actions']/12)
        return result
    # A lifetime can learn across episodes. The inherited genome is untouched.
    agent = type(agent)(agent.structure, agent.embedding, agent.continuation,
                   regions=agent.regions, kernels=agent.kernels,
                   **({'action_logits': agent.action_logits, 'mode_logits': agent.mode_logits, 'balanced_input': agent.balanced_input} if isinstance(agent, AgentZPlus) else {}))
    rng, world = random.Random(seed), (LightsOut(action_policy=action_policy, environment=environment) if puzzle
         else (BalancedNeighborNumberLine if isinstance(agent, AgentZPlus) and agent.balanced_input
               else NeighborNumberLine if neighbors else NumberLine)(action_policy=action_policy))
    successes = rounds = successful_actions = 0
    records = []
    for task in tasks:
        chains = agent.activate(world.reset(task), rng)
        for _ in range(round_limit):
            if not chains or world.done:
                break
            chains, feedback, emissions = agent.step(chains, world, rng, **rates)
            rounds += 1
            if trace:
                records.append([asdict(emission) | {
                    'signal': emission.signal.hex(),
                    'observation': (None if emission.observation is None else
                                    emission.observation.hex())} for emission in emissions])
            if feedback.done:
                break
        if world.position == world.goal:
            successful_actions += world.action_limit-world.remaining
        successes += world.position == world.goal
    return dict(successes=successes, episodes=len(tasks), rounds=rounds,
                **({'fitness': successes + efficiency_bonus*(successes-successful_actions/12)}
                   if efficiency_bonus else {}),
                **({'trace': records} if trace else {}),
                **({'embedding': agent.embedding, 'continuation': agent.continuation}
                   if return_weights else {}))


def sample_tasks(seed, count, goals, *, right_only=False, min_right_distance=1, left_only=False):
    rng = random.Random(seed)
    tasks = []
    if left_only and (right_only or not any(goal < 20 for goal in goals)):
        raise ValueError('Left-only tasks require a goal below +20 and no right-only restriction')
    if right_only and not any(goal + 20 >= min_right_distance for goal in goals):
        raise ValueError("No goals can satisfy the minimum rightward distance")
    while len(tasks) < count:
        goal = rng.choice(goals)
        start = rng.choice([value for value in range(-20, 21) if value != goal])
        if (not right_only or goal - start >= min_right_distance) and (not left_only or goal < start):
            tasks.append((start, goal))
    return tasks


def sample_mirrored_tasks(seed, count, goals, *, right_only=False, min_right_distance=1, left_only=False):
    if left_only:
        tasks = sample_tasks(seed, count, [-g for g in goals], right_only=True,
                             min_right_distance=min_right_distance)
        return [(-start, -goal) for start, goal in tasks]
    return sample_tasks(seed, count, goals, right_only=right_only,
                        min_right_distance=min_right_distance)


def run(*, seed=7, backend='native', generations=3, population=8, episodes=30,
        regions=2, learning='both', candidate=None, structure_preset='baseline', progress=None, directory=None, resume=False, initial_population=None, speciation=False, family='agent-z', exploration=.05, right_only=False, min_right_distance=1, action_policy="batch", environment="original", left_only=False, merge_rate=0., merge_top_percent=25, neighbors=False, categorical_actions=False, evolved_mode=False, efficiency_bonus=0., balanced_interface=False):
    if not 0 <= efficiency_bonus <= 1 or (efficiency_bonus and family != "agent-z-plus"):
        raise ValueError("Efficiency bonus requires Z+ and a value between zero and one")
    if not 0 <= merge_rate <= 1 or (merge_rate and family not in ("agent-neo", "agent-z-plus")):
        raise ValueError("Merge probability must be 0–1 and is available for NEO and Z+")
    if type(merge_top_percent) is not int or not 1 <= merge_top_percent <= 100:
        raise ValueError("Merge parent pool must be 1–100 percent")
    if left_only and (family not in ("agent-neo", "agent-z-plus") or environment != "original" or right_only):
        raise ValueError("Left-only tasks require NEO on the original number line")
    puzzle = environment in ("lights-out", "lights-out-2x2")
    if environment != "original" and not (puzzle and family in ("agent-z-plus", "agent-neo") and not right_only
            and (family == "agent-neo" or action_policy == "batch")):
        raise ValueError("Lights Out requires NEO or batch Z+, with no direction restrictions")
    if balanced_interface:
        neighbors = evolved_mode = True
    if evolved_mode:
        categorical_actions = True
    if categorical_actions and (family != "agent-z-plus" or puzzle):
        raise ValueError("Categorical actions require a Z+ number-line run")
    if neighbors and (family != "agent-z-plus" or puzzle):
        raise ValueError("Neighbor input requires Z+ on the number line")
    width = 16 if puzzle else 24 if neighbors else 8
    if action_policy != "batch" and not (action_policy == "vote" and family in ("agent-z-plus", "agent-neo")):
        raise ValueError("Voting is available for Agent Z+ and NEO")
    if min_right_distance != 1 and not (right_only and 1 <= min_right_distance <= 40):
        raise ValueError("Minimum rightward distance must be 1–40 and requires right-only training")
    if right_only and family != 'agent-z-plus':
        raise ValueError('Rightward-only training is available for Agent Z+')
    if family == 'agent-q' and not 0 <= exploration <= 1:
        raise ValueError('Agent Q exploration must be between zero and one')
    if min(generations, population, episodes) < 1 or not 1 <= regions <= 8:
        raise ValueError('positive generations, population and episodes required; regions must be 1–8')
    agent_type, run_lifetime = AgentZ, evaluate
    kernels = (NativeKernels() if backend == 'native' else PythonKernels()) if family != 'agent-neo' else None
    if family == 'agent-q':
        from .agent_q import AgentQ, evaluate as evaluate_q
        from .agent_q_accelerated import NativeQ
        agent_type = AgentQ
        kernels = NativeQ() if backend == 'native' else None
        run_lifetime = kernels.evaluate if kernels is not None else evaluate_q
    elif family == 'agent-z-plus':
        agent_type = AgentZPlus
        run_lifetime = partial(evaluate, action_policy=action_policy, environment=environment, efficiency_bonus=efficiency_bonus)
    elif family == 'agent-neo':
        from .agent_neo import AgentNEO
        if backend == 'native':
            from .agent_neo_accelerated import evaluate as evaluate_neo
        else:
            from .agent_neo import evaluate as evaluate_neo
        agent_type = AgentNEO
        run_lifetime = partial(evaluate_neo, environment=environment, action_policy=action_policy)
    elif family != 'agent-z':
        raise ValueError('unknown training agent family')
    settings = dict(seed=seed, generations=generations, population=population,
                    episodes=episodes, regions=regions, learning=learning, structure_preset=structure_preset)
    if balanced_interface:
        settings['balanced_interface'] = True
    if efficiency_bonus:
        settings['efficiency_bonus'] = efficiency_bonus
    if evolved_mode:
        settings['evolved_mode'] = True
    if categorical_actions:
        settings['categorical_actions'] = True
    if neighbors:
        settings['neighbors'] = True
    if puzzle:
        settings['environment'] = environment
    if right_only:
        settings['right_only'] = True
    if left_only:
        settings['left_only'] = True
    if min_right_distance != 1:
        settings['min_right_distance'] = min_right_distance
    if action_policy != 'batch':
        settings['action_policy'] = action_policy
    if merge_rate:
        settings.update(merge_rate=merge_rate, merge_top_percent=merge_top_percent)
    if family == 'agent-q':
        settings['exploration'] = exploration
    if speciation:
        settings['speciation'] = True
    if initial_population is not None:
        settings['initial_population'] = str(initial_population)
    rng = random.Random(seed)
    config = apply_structure_arguments(TrainingConfig(), {'structure_preset': structure_preset})
    mutation = config.mutation
    init = mutation.generator
    split = partitions(seed, include_zero=True, environment=environment)
    train_goals, test_goals = split['training'], split['assessment']
    if balanced_interface and left_only:
        train_goals, test_goals = [-x for x in train_goals], [-x for x in test_goals]

    def pair():
        return generate_term(rng, init), generate_term(rng, init)

    start = perf_counter()
    if puzzle:
        from ..lights_out import sample_tasks as sample_boards
        task_sampler = partial(sample_boards, environment=environment)
    else:
        task_sampler = sample_mirrored_tasks if balanced_interface else sample_tasks
    held_out = task_sampler(f'{seed}:test', episodes, test_goals,
                            **({} if puzzle else dict(left_only=left_only, right_only=right_only, min_right_distance=min_right_distance)))
    if candidate is not None:
        agent = agent_type.from_data(candidate, kernels=kernels)
        assessment = run_lifetime(agent, held_out, seed=f'{seed}:assessment', learning=learning)
        return dict(settings=settings, assessment=assessment, seconds=perf_counter() - start)

    if directory is not None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

    niches = None
    neo = family == 'agent-neo'

    def checkpoint(ranks=None, scores=None):
        if directory is None:
            return
        if neo:
            from .agent_neo_checkpoint import FILENAME, write
            write(directory / FILENAME, dict(
                schema_version='crt-agent-neo-checkpoint-v1', settings=settings, history=history,
                **({'niches': niches.to_data()} if niches is not None else {}),
                rng=rng.getstate(), ranks=ranks, scores=scores,
                **({"merge_births": merge_births} if merge_rate else {})), agents)
            return
        if directory is not None:
            write_json(directory / 'checkpoint.json.gz', dict(
                schema_version=f'crt-{family}-checkpoint-v1', settings=settings, history=history,
                **({'niches': niches.to_data()} if niches is not None else {}),
                rng=rng.getstate(), **({'merge_births': merge_births} if merge_rate else {}), population=[
                    dict(individual=agent.to_data(), seeds=seeds, budgets=budgets, stops=stops)
                    for agent, seeds, budgets, stops in agents]))

    merged_offspring = 0
    merge_births = []

    def reproduce(ranks):
        nonlocal agents, merged_offspring, merge_births
        merged_offspring = 0
        pool_size = max(2, ceil(population * merge_top_percent / 100))
        merge_pool = [agents[i] for i in ranks[:pool_size]] if merge_rate else []

        def random_merge():
            nonlocal merged_offspring
            if not merge_rate or population < 2 or rng.random() >= merge_rate:
                return None
            if family == 'agent-z-plus':
                from .agent_z_plus_merge import merge_agents as merge
            else:
                from .agent_neo import merge
            first, second = rng.sample(merge_pool, 2)
            try:
                agent = merge(first[0], second[0])
                if family == "agent-z-plus":
                    agent.kernels = kernels
            except ValueError:
                return None
            seeds = {}
            for _, pairs, budgets, _ in (first, second):
                for pair, budget in zip(pairs, budgets, strict=True):
                    key = pair_id(*pair)
                    if key not in seeds or budget > seeds[key][1]:
                        seeds[key] = (pair, budget)
            merged_offspring += 1
            pairs, budgets = zip(*seeds.values())
            return agent, list(pairs), list(budgets), tuple(dict.fromkeys((*first[3], *second[3])))

        def offspring(parent_record):
            parent, inherited_seeds, inherited_budgets, stops = parent_record
            operators = {'subtree': mutation.subtree_probability, 'term': mutation.term_probability,
                         'insert': mutation.insertion_probability, 'delete': mutation.deletion_probability}
            selected = {name: rng.random() < probability for name, probability in operators.items()}
            seeds, budgets, _ = mutate_seed_pairs(
                inherited_seeds, inherited_budgets, config=mutation, selected=selected,
                seeds={name: rng.getrandbits(64) for name in operators})
            unchanged = seeds == inherited_seeds and budgets == inherited_budgets
            agent, stops = build(seeds, budgets, rng, kernels, regions, config, parent=parent,
                                 inherited_structure=(parent.structure, stops) if unchanged else None,
                                 mutate_weights=rng.random() < mutation.weight_probability,
                                 family=family, exploration=exploration, width=width, categorical_actions=categorical_actions, evolved_mode=evolved_mode, balanced_interface=balanced_interface)
            return agent, seeds, budgets, stops

        if niches is None:
            parents = [agents[i] for i in ranks[:max(1, population // 4)]]
            next_agents = [parents[0]]
            next_births = [merge_births[ranks[0]]] if merge_rate else []
            for _ in range(population - 1):
                child = random_merge()
                next_agents.append(child or offspring(rng.choice(parents)))
                if merge_rate:
                    next_births.append(len(history) + 1 if child is not None else 0)
            agents, merge_births = next_agents, next_births
        else:
            next_agents, assignments, next_births = [], [], []
            for species, members in enumerate(niches.group(ranks)):
                if not members:
                    continue
                survivors = members[:max(1, len(members) // 2)]
                next_agents.extend(agents[i] for i in survivors)
                if merge_rate:
                    next_births.extend(merge_births[i] for i in survivors)
                assignments.extend([species] * len(survivors))
                for _ in range(len(members) - len(survivors)):
                    child = random_merge()
                    if child is not None:
                        next_agents.append(child)
                        next_births.append(len(history) + 1)
                        assignments.append(niches.classify(child[0].structure))
                        continue
                    parent = agents[rng.choice(survivors)]
                    child = offspring(parent)
                    next_agents.append(child)
                    if merge_rate:
                        next_births.append(0)
                    assignments.append(species if child[0].structure is parent[0].structure else
                                       niches.classify(child[0].structure, parent=(parent[0].structure, species)))
            agents, niches.assignments, merge_births = next_agents, assignments, next_births

    history, agents = [], []
    if speciation:
        from ..agent_z_speciation import Niches
    if resume:
        saved = read_checkpoint(directory, family)
        if saved.get('schema_version') != f'crt-{family}-checkpoint-v1':
            raise ValueError(f'Expected a {family} training checkpoint')
        if settings | {'generations': saved['settings']['generations']} != saved['settings']:
            raise ValueError('Resume must retain the saved training settings')
        if speciation:
            niches = Niches(population, saved['niches'])
        history = saved['history']
        version, state, gaussian = saved['rng']
        rng.setstate((version, tuple(state), gaussian))
        agents = [(agent_type.from_data(row['individual'], kernels=kernels),
                   [tuple(map(freeze, pair)) for pair in row['seeds']], row['budgets'], row['stops'])
                  for row in saved['population']]
        if merge_rate:
            merge_births = saved.get('merge_births', [None] * len(agents))
            if len(merge_births) != len(agents):
                raise ValueError('Checkpoint merge flags do not match population')
        if neo and saved.get('ranks') and len(history) < generations:
            reproduce(saved['ranks'])
        del saved
    else:
        if initial_population is not None:
            saved = read_z_artifact(initial_population)
            if saved.get('schema_version') != f'crt-{family}-population-v1':
                raise ValueError(f'Choose a saved {family} population')
            for member in saved['members'][:population]:
                if 'seeds' not in member or 'budgets' not in member:
                    raise ValueError('This legacy Agent Z champion can be assessed but has no development seeds')
                seeds = [tuple(map(freeze, pair)) for pair in member['seeds']]
                budgets = member['budgets']
                individual = member['individual']
                if puzzle and family == 'agent-z-plus' and len(individual['continuation'][0]) == 8:
                    individual = dict(individual,
                        embedding=[[row[0], *([0.] * 8), *row[1:]] for row in individual['embedding']],
                        continuation=[[0.] * 8 + row for row in individual['continuation']])
                if puzzle and family == 'agent-z-plus' and len(individual['continuation'][0]) == 24:
                    # Puzzle observations use 16 bits; retain the final 16 inherited features.
                    individual = dict(individual,
                        embedding=[[row[0], *row[-16:]] for row in individual['embedding']],
                        continuation=[row[-16:] for row in individual['continuation']])
                agent = agent_type.from_data(individual, kernels=kernels)
                if family in ('agent-z', 'agent-z-plus') and agent.width != width:
                    raise ValueError('Candidate signal width does not match the environment')
                if family == 'agent-q':
                    agent.exploration = exploration
                if agent.regions != regions:
                    raise ValueError('Agent Z population must use the requested number of regions')
                if any(len(term) < 2 for pair in seeds for term in pair):
                    raise ValueError('Saved Agent Z seed term is malformed')
                agents.append((agent, seeds, budgets, member.get('stops', ())))
        for _ in range(len(agents), population):
            seeds = [pair() for _ in range(config.initial_pairs)]
            budgets = [config.chain_budget] * len(seeds)
            agent, stops = build(seeds, budgets, rng, kernels, regions, config, family=family,
                                 exploration=exploration, width=width, categorical_actions=categorical_actions, evolved_mode=evolved_mode, balanced_interface=balanced_interface)
            agents.append((agent, seeds, budgets, stops))
        if speciation:
            niches = Niches(population)
            niches.seed(agent.structure for agent, *_ in agents)
        if merge_rate:
            merge_births = [0] * len(agents)
        checkpoint()
    if len(history) >= generations:
        raise ValueError('Choose a target greater than the saved generation count')
    for generation in range(len(history), generations):
        train_options = {} if puzzle else dict(right_only=right_only, min_right_distance=min_right_distance, left_only=left_only)
        tasks = task_sampler(f'{seed}:train:{generation}', episodes, train_goals, **train_options)
        results = [run_lifetime(agent, tasks, seed=f'{seed}:learn:{generation}', learning=learning)
                   for agent, _, _, _ in agents]
        ranks = sorted(range(population), key=lambda index: -results[index].get('fitness', results[index]['successes']))
        champion, _, _, stops = agents[ranks[0]]
        assessment = run_lifetime(champion, held_out, seed=f'{seed}:assessment', learning=learning)
        frozen = assessment if learning == 'off' else run_lifetime(
            champion, held_out, seed=f'{seed}:assessment', learning='off')
        history.append(dict(generation=generation + 1,
                            mean=sum(r['successes'] for r in results) / (episodes * population),
                            best=results[ranks[0]]['successes'] / episodes,
                            held_out=assessment['successes'] / episodes,
                            held_out_frozen=frozen['successes'] / episodes,
                            development_stops=stops, repertoire=len(champion.ids)))
        if efficiency_bonus:
            history[-1].update(mean_fitness=sum(r['fitness'] for r in results)/(episodes*population),
                               champion_fitness=results[ranks[0]]['fitness']/episodes,
                               held_out_fitness=assessment['fitness']/episodes)
        if niches is not None:
            groups = niches.group(ranks)
            history[-1]['species_count'] = sum(bool(group) for group in groups)
            history[-1]['species_sizes'] = [len(group) for group in groups if group]
        if merge_rate:
            birth = merge_births[ranks[0]]
            history[-1].update(merged_offspring=merged_offspring,
                               champion_merged=None if birth is None else birth > 0,
                               champion_new_merge=None if birth is None else birth == generation + 1)
        if neo:
            checkpoint(ranks, [result['successes'] / episodes for result in results])
        if progress is not None:
            progress(history[-1])
        if directory is not None:
            write_json(directory / 'snapshots' / f'{generation + 1:05d}.json.gz', champion.to_data())
            write_json(directory / 'summaries' / f'{generation + 1:05d}.json', history[-1])
            if not neo:
                write_json(directory / 'best-population.json.gz', dict(
                    schema_version=f'crt-{family}-population-v1', name=directory.name,
                    config=dict(model=family, environment=environment, sensory_partitions=regions,
                                **({'sensory_interface': 'combined-spatial' if champion.spatial else 'opaque-symbol'} if family == 'agent-neo' else {}),
                                **({'action_policy': action_policy} if family == 'agent-z-plus' else {})),
                    source_type='generation', members=[
                        dict(individual=agents[i][0].to_data(), generation=generation,
                             training_success=results[i]['successes'] / episodes,
                             **({'training_fitness': results[i]['fitness']/episodes} if efficiency_bonus else {}),
                             seeds=agents[i][1], budgets=agents[i][2], stops=agents[i][3])
                        for i in ranks]))
        if generation + 1 == generations and (directory is None or neo):
            break
        reproduce(ranks)
        if not neo:
            checkpoint()
    return dict(settings=settings, history=history, champion=champion.to_data(),
                seconds=perf_counter() - start)


def main(family='agent-z'):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('python', 'native'), default='native')
    parser.add_argument('--learning', choices=('both', 'off', 'empirical', 'structural'), default='both')
    parser.add_argument('--structure-preset', choices=('baseline', 'exploratory'), default='baseline')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--generations', type=int)
    parser.add_argument('--population', type=int, default=8)
    parser.add_argument('--episodes', type=int, default=30)
    parser.add_argument('--regions', type=int, default=4 if family == 'agent-neo' else 2)
    parser.add_argument('--speciation', action='store_true', help='Cull and reproduce within structural species')
    parser.add_argument('--initial-population', type=Path)
    parser.add_argument('--candidate', type=Path, help='assess a saved Agent Z champion')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--workspace-directory', type=Path)
    mode.add_argument('--resume', type=Path)
    parser.add_argument('--output', type=Path, help='save the result and champion')
    if family == 'agent-q':
        parser.add_argument('--exploration', type=float, default=.05)
    if family == 'agent-z-plus':
        parser.add_argument('--categorical-actions', action='store_true')
        parser.add_argument('--evolved-mode', action='store_true')
        parser.add_argument('--balanced-interface', action='store_true')
        parser.add_argument('--efficiency-bonus', type=float, default=0.)
        parser.add_argument('--legacy-sensory', dest='neighbors', action='store_false', default=True)
        parser.add_argument('--candidate-index', type=int, help='One-based member index in a candidate set')
        parser.add_argument('--right-only', action='store_true', help='Train only on rightward goals')
        parser.add_argument('--left-only', action='store_true', help='Train and evaluate only on leftward goals')
        parser.add_argument('--min-right-distance', type=int, default=1)
        parser.add_argument('--environment', choices=('original', 'lights-out', 'lights-out-2x2'), default='original')
        parser.add_argument('--action-policy', choices=('batch', 'vote'), default='batch')
    if family in ('agent-neo', 'agent-z-plus'):
        parser.add_argument('--merge-rate', type=float, default=0.0, help='Probability of random two-parent merge per offspring slot')
        parser.add_argument('--merge-top-percent', type=int, default=25, help='Top training-score percentage eligible for random merges')
    if family == 'agent-neo':
        parser.add_argument('--left-only', action='store_true', help='Limit training and held out to leftward goals')
        parser.add_argument('--environment', choices=('original', 'lights-out', 'lights-out-2x2'), default='original')
        parser.add_argument('--action-policy', choices=('batch', 'vote'), default='batch')
    args = parser.parse_args()
    directory = args.workspace_directory or args.resume
    if args.resume:
        saved = read_checkpoint(directory, family, metadata_only=True)
        if family == 'agent-z-plus':
            args.neighbors = saved['settings'].get('neighbors', False)
        if saved.get('schema_version') != f'crt-{family}-checkpoint-v1':
            parser.error(f'Expected a {family} training checkpoint')
        target = args.generations
        for key, value in saved['settings'].items():
            setattr(args, key, value)
        args.generations = target if target is not None else args.generations
        if family != 'agent-neo':
            args.backend = 'native'
    if args.generations is None:
        args.generations = 3
    candidate = None
    candidate_index = getattr(args, 'candidate_index', None)
    if candidate_index is not None and args.candidate is None:
        parser.error('--candidate-index requires --candidate')
    if args.candidate is not None:
        candidate = read_z_artifact(args.candidate)
        if candidate_index is not None:
            members = candidate.get('members', [])
            if not 1 <= candidate_index <= len(members):
                parser.error('--candidate-index is outside the candidate set')
            candidate = members[candidate_index - 1]['individual']
        candidate = candidate.get('champion', candidate)
    label = {'agent-z-plus': 'Z+', 'agent-neo': 'NEO'}.get(family, family[-1].upper())
    environment = getattr(args, 'environment', 'original')
    world = {'lights-out': '3×3 Lights Out', 'lights-out-2x2': '2×2 Lights Out'}.get(
        environment, 'number line -20 to 20')
    print(f'Agent {label}: {world}, {args.structure_preset}, '
          f'{args.population} agents, {args.generations} generations, '
          f'{args.episodes} learning episodes per agent per generation', flush=True)

    def progress(row):
        print(f"Generation {row['generation']}/{args.generations} | "
              f"mean {row['mean']:.1%} | best {row['best']:.1%} | "
              f"held-out {row['held_out']:.1%}" +
              (f" | species {row['species_count']}" if 'species_count' in row else ''), flush=True)

    keys = ('seed', 'backend', 'generations', 'population', 'episodes', 'regions', 'learning', 'structure_preset', 'initial_population', 'speciation')
    settings = {key: getattr(args, key) for key in keys}
    if getattr(args, 'right_only', False):
        settings['right_only'] = True
    if getattr(args, 'left_only', False):
        settings['left_only'] = True
    if getattr(args, 'min_right_distance', 1) != 1:
        settings['min_right_distance'] = args.min_right_distance
    if family == 'agent-z-plus':
        if args.efficiency_bonus:
            settings['efficiency_bonus'] = args.efficiency_bonus
        if args.balanced_interface:
            settings['balanced_interface'] = True
        if args.evolved_mode:
            settings['evolved_mode'] = True
        if args.categorical_actions or args.evolved_mode:
            settings['categorical_actions'] = True
        if args.neighbors and environment == 'original':
            settings['neighbors'] = True
        if args.merge_rate:
            settings.update(merge_rate=args.merge_rate, merge_top_percent=args.merge_top_percent)
        settings['action_policy'] = args.action_policy
        settings['environment'] = environment
    if family == 'agent-neo':
        settings['environment'] = environment
        settings['action_policy'] = args.action_policy
        if args.left_only:
            settings['left_only'] = True
        if args.merge_rate:
            settings.update(merge_rate=args.merge_rate, merge_top_percent=args.merge_top_percent)
    if family == 'agent-q':
        settings['exploration'] = args.exploration

    def session_report(status):
        if directory is not None:
            import os
            write_json(directory / 'report.json', dict(schema_version=f'crt-{family}-run-v1',
                       status=status, pid=os.getpid(), config=settings | {'environment': environment, 'initial_population':
                                  str(args.initial_population) if args.initial_population is not None else None}))

    session_report('running')
    try:
        result = run(**settings, family=family, candidate=candidate, progress=progress,
                     directory=directory, resume=bool(args.resume))
    except KeyboardInterrupt:
        session_report('stopped')
        raise SystemExit(130)
    except Exception:
        session_report('failed')
        raise
    if directory is not None:
        write_json(directory / 'result.json.gz', result)
    session_report('completed')
    if args.output is not None:
        write_json(args.output, result)
    print(serialization.dumps({k: v for k, v in result.items() if k != 'champion'}, indent=2))


if __name__ == '__main__':
    main()
