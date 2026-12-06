"""Agent Z artifacts and native playback for the workspace."""
from functools import lru_cache
from pathlib import Path
import random
import re
from .experimental.agent_z import AgentZ, Chain
from .experimental.agent_z_plus import AgentZPlus
from .catalog import read_json
from .experimental.agent_z_experiment import read_z_artifact
from .experimental.agent_z_kernels import NativeKernels, sigmoid

@lru_cache(maxsize=8)
def completed_result(path, stamp):
    return read_z_artifact(path)

def legacy_result(directory):
    path = directory / 'result.json.gz'
    if not directory.name.startswith('agent-z-') or not path.is_file():
        return {}
    data = completed_result(path, path.stat().st_mtime_ns)
    return data if data.get('champion', {}).get('schema_version') == AgentZ.schema else {}

def legacy_log(directory):
    path = directory / 'training.log'
    if not directory.name.startswith('agent-z-') or not path.is_file():
        return {}
    text = path.read_text(errors='replace')
    rows = [dict(generation=int(g), mean=float(mean) / 100, best=float(best) / 100, held_out=float(held) / 100) for g, _, mean, best, held in re.findall('Generation (\\d+)/(\\d+) \\| mean ([\\d.]+)% \\| best ([\\d.]+)% \\| held-out ([\\d.]+)%', text)]
    targets = re.findall('Generation \\d+/(\\d+)', text)
    if not rows or not targets:
        return {}
    return dict(settings=dict(generations=int(targets[-1]), environment='original'), history=rows)

def snapshots(directory, root, family='agent-z'):
    report = read_json(directory / 'report.json')
    recorded = report.get('schema_version')
    if recorded != f'crt-{family}-run-v1' and (not (family == 'agent-z' and (not recorded) and legacy_result(directory))):
        return []
    paths = sorted((directory / 'snapshots').glob('*.json.gz'), reverse=True)
    options = []
    if not paths and (data := legacy_result(directory)):
        paths = [directory / 'result.json.gz']
    for path in paths:
        if path.name == 'result.json.gz':
            settings = data['settings']
            row = data['history'][-1]
            generation = row['generation']
        else:
            settings = report.get('config', {})
            generation = int(path.name.split('.')[0])
            row = read_json(directory / 'summaries' / f'{generation:05d}.json')
        options.append(dict(id={'agent-s-bridge': 'sbridge', 'agent-s': 's', 'agent-s-plus':'splus','agent-j':'j','agent-j-bridge':'jbridge', 'agent-z-plus': 'plus'}.get(family, family[-1]) + '-snapshot:' + path.relative_to(root / 'runs').as_posix(), model=family, label=f'Generation {generation} · training champion', stage='trained', sensory_interface='universal-byte', sensory_partitions=settings.get('regions', 2), environment=settings.get('environment', 'original'), boundary_mode='clamp', varying_goals=settings.get('environment', 'original') == 'original', training_success=row.get('best'), assessment_success=row.get('held_out')))
    return options

def load(identifier, root):
    runs = (root / 'runs').resolve()
    prefix, relative = identifier.split(':', 1)
    from .experimental.agent_j import AgentJ
    from .experimental.agent_j_bridge import AgentJBridge
    from .experimental.agent_s_plus import AgentSPlus
    family, cls = {'j-snapshot':('agent-j',AgentJ),'jbridge-snapshot':('agent-j-bridge',AgentJBridge),'splus-snapshot':('agent-s-plus',AgentSPlus),'sbridge-snapshot': ('agent-s-bridge', __import__('static_agent_training.experimental.agent_s_bridge', fromlist=['AgentSBridge']).AgentSBridge), 's-snapshot': ('agent-s', __import__('static_agent_training.experimental.agent_s', fromlist=['AgentS']).AgentS), 'z-snapshot': ('agent-z', AgentZ), 'plus-snapshot': ('agent-z-plus', AgentZPlus)}[prefix]
    path = (runs / relative).resolve()
    if not path.is_relative_to(runs) or not path.is_file():
        raise ValueError('Unknown Agent Z snapshot')
    if path.name == 'result.json.gz':
        data = legacy_result(path.parent).get('champion')
    elif path.parent.name == 'snapshots' and path.name.removesuffix('.json.gz').isdigit():
        data = read_z_artifact(path)
    else:
        raise ValueError('Choose an Agent Z snapshot')
    if not isinstance(data, dict) or data.get('schema_version') != cls.schema:
        raise ValueError('Unsupported Agent Z snapshot')
    if family in ('agent-z-plus','agent-s','agent-s-plus','agent-s-bridge','agent-j','agent-j-bridge'):
        config = read_json(path.parent.parent / 'report.json').get('config', {})
        data = dict(data, playback_world={key: config[key] for key in ('environment', 'action_policy') if key in config})
    return (family, data, None)

def graph(model, *, action_policy=None):
    if model.schema in ('crt-agent-j-free-links-v1','crt-agent-j-bridge-v1','crt-agent-s-plus-global-cover-v2'):
        from .workspace_agent_j import graph as j_graph
        return j_graph(model)
    if model.schema == 'crt-agent-s-bridge-v1':
        from .workspace_agent_s_bridge import graph
        return graph(model)
    if model.schema == 'crt-agent-s-result-term-v1':
        from .workspace_agent_s import graph as s_graph
        return s_graph(model)
    if model.schema in ():
        return dgraph(model)
    if getattr(model, 'schema', '') in ('crt-agent-internal-bridge-local-v4', 'crt-agent-internal-bridge-multi-v5'):
        return bridge_graph(model)
    nodes, edges = ([], [])
    q = False
    for bit in range(model.width):
        nodes.extend([dict(id=f'input:{bit}', label=f'Input bit {bit}', kind='input', region=bit % model.regions)])
        if not q:
            nodes.append(dict(id=f'output:{bit}', label=f'Output bit {bit}', kind='output'))
        inputs = sorted(range(len(model.ids)), key=lambda i: -abs(model.embedding[i][bit + 1]))[:4]
        for i in inputs:
            edges.append(dict(source=f'input:{bit}', target=model.ids[i], kind='embedding', value=model.embedding[i][bit + 1], measure='weight'))
    for i, pair in enumerate(model.ids):
        nodes.append(dict(id=pair, label=f'State {i + 1}', kind='state', pair_id=pair, bias=model.embedding[i][0]))
        outputs = [sigmoid(value) for value in model.continuation[i]]
        for bit, value in enumerate(outputs):
            edges.append(dict(source=pair, target=f'output:{bit}', kind='output', value=value, measure='probability'))
    for pair, target in model.structure.successors.items():
        edges.append(dict(source=pair, target=target, value=1, kind='successor', measure='structural'))
    return dict(nodes=nodes, edges=edges, connection_limit=8, sensory_partitions=model.regions, action_policy=action_policy or 'external signal interpretation')

def attempt(model, start, goal, seed, learning, mode='both', *, environment='original', action_policy='batch'):
    if model.schema in ('crt-agent-j-free-links-v1','crt-agent-j-bridge-v1','crt-agent-s-plus-global-cover-v2'):
        from .workspace_agent_j import attempt as j_attempt
        return j_attempt(model,start,goal,seed,learning,mode,environment=environment,action_policy=action_policy)
    if model.schema == 'crt-agent-s-bridge-v1':
        from .workspace_agent_s_bridge import attempt
        return attempt(model, start, goal, seed, learning, mode, environment=environment, action_policy=action_policy)
    if model.schema == 'crt-agent-s-result-term-v1':
        from .workspace_agent_s import attempt as s_attempt
        return s_attempt(model, start, goal, seed, learning, mode, environment=environment, action_policy=action_policy)
    if model.schema in ():
        return dattempt(model, start, goal, seed, learning, mode, environment=environment)
    if getattr(model, 'schema', '') in ('crt-agent-internal-bridge-local-v4', 'crt-agent-internal-bridge-multi-v5'):
        return bridge_attempt(model, start, goal, seed, learning, mode, environment=environment)
    q = False
    result = model.kernels.evaluate(model, [(start, goal)], random.Random(seed), round_limit=64, empirical_rate=0.05 if learning and mode in ('empirical', 'both') else 0, structural_rate=0.05 if learning and mode in ('structural', 'both') else 0, playback=True, return_weights=learning, environment=environment, action_policy=action_policy)
    if learning:
        model.embedding = result['embedding']
        model.continuation = result['continuation']
    frames = [dict(position=start, actions=0, label='Initial observation', done=False, tested=0, correct=0)]
    empirical = structural = 0
    for events, world in zip(result['trace'], result['world_frames']):
        measured = [event for event in events if event['observation'] is not None]
        if learning:
            empirical += len(measured) if mode in ('empirical', 'both') else 0
            if mode in ('structural', 'both'):
                structural += sum((e['compatibility'] is not None and e['compatibility'] < 0.1 for e in measured))
        frames.append(dict(world, label=f'Round {len(frames)} · ' + ', '.join((e['signal'] for e in events)), emissions=events, active_pairs=[e['chain'] for e in events], current_pairs=[dict(region=e['chain']['region'], pair=e['successor']) for e in events if e['successor'] is not None], tested=len(measured), correct=sum((e['mismatched_bits'] == 0 for e in measured)), done=False))
    frames[-1].update(done=True, success=bool(result['successes']), reason='target' if result['successes'] else 'action_limit' if frames[-1]['actions'] >= 12 else 'round_limit' if result['rounds'] >= 64 else 'chains_ended')
    return (frames, empirical, structural)

def build(snapshot):
    if snapshot.get('schema_version') in ('crt-agent-j-free-links-v1','crt-agent-j-bridge-v1','crt-agent-s-plus-global-cover-v2'):
        from .workspace_agent_j import build as j_build
        return j_build(snapshot)
    if snapshot.get('schema_version') == 'crt-agent-s-bridge-v1':
        from .workspace_agent_s_bridge import build
        return build(snapshot)
    if snapshot.get('schema_version') == 'crt-agent-s-result-term-v1':
        from .workspace_agent_s import build as s_build
        return s_build(snapshot)
    if snapshot.get('schema_version') in ():
        return dbuild(snapshot)
    if snapshot.get('schema_version') in ('crt-agent-internal-bridge-local-v4', 'crt-agent-internal-bridge-multi-v5'):
        return build_bridge(snapshot)
    cls = AgentZPlus if snapshot.get('schema_version') == AgentZPlus.schema else AgentZ
    return cls.from_data(snapshot, kernels=NativeKernels())

def save_population(directory, output, *, count, name):
    from .experiment import write_json
    if type(count) is not int or not 1 <= count <= 4096:
        raise ValueError('Candidate count must be between 1 and 4096')
    if not isinstance(name, str) or not name.strip() or len(name) > 80:
        raise ValueError('Candidate set name must contain at most 80 characters')
    data = None
    source = directory / 'best-population.json.gz'
    if data is None and source.is_file():
        data = read_z_artifact(source)
    elif data is None and (result := legacy_result(directory)):
        data = dict(schema_version='crt-agent-z-population-v1', config=dict(model='agent-z', environment='original', sensory_partitions=result['settings'].get('regions', 2)), source_type='champion', members=[dict(individual=result['champion'], generation=result['history'][-1]['generation'] - 1)])
    if data is None:
        raise ValueError('Complete at least one generation before saving candidates')
    if data['schema_version'] == 'crt-agent-z-plus-population-v1':
        data['config']['action_policy'] = read_json(directory / 'report.json').get('config', {}).get('action_policy', 'batch')
    data.update(name=name.strip(), source=str(directory), members=data['members'][:count])
    write_json(output, data)
    return dict(name=data['name'], count=len(data['members']), id='populations/' + output.name)

def preview(model, payload, *, limit, seed, window_bytes, origin):
    if window_bytes not in (None, 1):
        raise ValueError('Agent Z stream preview uses one byte per input frame')
    window = payload[:limit]
    result = model.kernels.evaluate(model, [(0, 0)] * len(window), random.Random(seed), round_limit=1, empirical_rate=0, structural_rate=0, trace=True, stream=window)
    frames = [dict(sensory=f'{byte:02x}', input_window_size=1, active_pairs=[event['chain'] for event in events], current_pairs=[dict(region=e['chain']['region'], pair=e['successor']) for e in events], actions=[], predictions=[], emissions=events) for byte, events in zip(window, result['trace'])]
    return dict(frames=frames, source='Frozen stream copy', origin=origin, graph=graph(model), sensory_partitions=model.regions, action_policy='passive preview', geometry_policy='One input byte per frame; emitted signals are recorded', metadata=dict(bytes=len(payload), bytes_consumed=len(window), window_bytes=1, windows=len(window), embedded_frames=len(window), seed=seed, stop_reason='frame_limit' if len(window) < len(payload) else 'end_of_stream'))
