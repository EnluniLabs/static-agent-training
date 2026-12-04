"""Workspace loading, native replay and relational brain scans for Agent Bridge."""
from pathlib import Path

from .experimental.agent_bridge import AgentBridge, evaluate
from .experimental.agent_bridge_accelerated import NativeBridge
from .experimental.agent_z_experiment import read_z_artifact


def build(snapshot):
    if snapshot.get('schema_version') in ('crt-agent-internal-bridge-local-v4','crt-agent-internal-bridge-multi-v5'):
        from .experimental.agent_internal_bridge import AgentInternalBridge
        from .experimental.agent_internal_bridge_accelerated import NativeInternalBridge
        return AgentInternalBridge.from_data(snapshot,kernels=NativeInternalBridge())
    return AgentBridge.from_data(snapshot, kernels=NativeBridge())


def load(identifier, root):
    prefix, relative = identifier.split(':', 1)
    runs = (Path(root) / 'runs').resolve()
    path = (runs / relative).resolve()
    if prefix != 'bridge-snapshot' or not path.is_relative_to(runs) or not path.is_file():
        raise ValueError('Unknown Agent Bridge snapshot')
    if path.parent.name != 'snapshots' or not path.name.removesuffix('.json.gz').isdigit():
        raise ValueError('Choose a saved Agent Bridge generation snapshot')
    data = read_z_artifact(path)
    build(data)  # Validate embedded parent identities and interface before exposing it.
    return 'agent-bridge', data, None


def evaluate_frozen(model, tasks, *, seed):
    if model.schema in ('crt-agent-internal-bridge-local-v4','crt-agent-internal-bridge-multi-v5'):
        from .experimental.agent_internal_bridge import evaluate as internal_evaluate
        return internal_evaluate(model,tasks,seed=seed,learning='off')
    return evaluate(model, tasks, seed=seed, learning='off')


def graph(model):
    if model.schema in ('crt-agent-internal-bridge-local-v4','crt-agent-internal-bridge-multi-v5'):
        nodes=[dict(id=f'{p}:{q}',label=f'Frozen {chr(65+p)} {i+1}',kind='state') for p,parent in enumerate(model.parents) for i,q in enumerate(parent.ids)]
        edges=[dict(source=f'{p}:{a}',target=f'{p}:{b}',kind='successor',value=1) for p,parent in enumerate(model.parents) for a,b in parent.structure.successors.items()]
        for i,q in enumerate(model.ids):
            nodes.append(dict(id=f'{len(model.parents)}:{q}',label=f'Internal bridge {i+1}',kind='state'))
            from .experimental.agent_bridge import softmax
            probabilities=softmax(model.predictions[i][0])
            for t in sorted(range(len(probabilities)),key=probabilities.__getitem__,reverse=True)[:4]:
                p,target=model.targets[t];edges.append(dict(source=f'{len(model.parents)}:{q}',target=f'{p}:{target}',kind='output',value=probabilities[t]))
        edges.extend(dict(source=f'{len(model.parents)}:{a}',target=f'{len(model.parents)}:{b}',kind='successor',value=1) for a,b in model.structure.successors.items())
        return dict(nodes=nodes,edges=edges,sensory_partitions=1,action_policy='internal activations only',parent_ids=list(model.parent_ids))
    nodes, edges = [], []
    for parent_index, parent in enumerate(model.parents):
        for i, pair in enumerate(parent.ids):
            nodes.append(dict(id=f'parent:{parent_index}:{pair}', label=f'{"AB"[parent_index]} anchor {i+1}',
                              kind='input', pair_id=pair, parent=parent_index))
        edges.extend(dict(source=f'parent:{parent_index}:{a}', target=f'parent:{parent_index}:{b}',
                          kind='successor', value=1, measure='frozen parent structure')
                     for a,b in parent.structure.successors.items())
    for r, pair in enumerate(model.ids):
        nodes.append(dict(id=pair, label=f'Bridge anchor {r+1}', kind='state', pair_id=pair,
                          bias=model.embedding[r][0]))
        offset = 0
        for parent_index, parent in enumerate(model.parents):
            selected = sorted(range(len(parent.ids)),key=lambda i:-abs(model.embedding[r][offset+i+1]))[:4]
            edges.extend(dict(source=f'parent:{parent_index}:{parent.ids[i]}',target=pair,kind='embedding',
                              value=model.embedding[r][offset+i+1],measure='relational weight') for i in selected)
            offset += len(parent.ids)
        for a in range(10):
            for parent_index, probabilities in enumerate(model.prediction(pair,a)):
                parent = model.parents[parent_index]
                for i in sorted(range(len(probabilities)),key=probabilities.__getitem__,reverse=True)[:2]:
                    edges.append(dict(source=pair,target=f'parent:{parent_index}:{parent.ids[i]}',kind='prediction',
                                      value=probabilities[i],measure='conditional relational probability',
                                      emission='measure' if a==9 else sorted(model.world().actions)[a].hex()))
    edges.extend(dict(source=a,target=b,kind='successor',value=1,measure='fixed bridge structure')
                 for a,b in model.structure.successors.items())
    return dict(nodes=nodes,edges=edges,connection_limit=4,sensory_partitions=1,
                action_policy='derived from relational predictions',parent_ids=list(model.parent_ids))


def attempt(model, start, goal, seed, learning, mode='both', *, environment='original'):
    if model.schema in ('crt-agent-internal-bridge-local-v4','crt-agent-internal-bridge-multi-v5'):
        if learning:raise ValueError('Internal bridges train through evolution only')
        from .experimental.agent_internal_bridge import evaluate as run_internal
        r=run_internal(model,[(start,goal)],seed=seed,trace=True)
        frames=[dict(position=start,actions=0,label='Shared brain sensory activation',done=False)]
        for events,world in zip(r['trace'],r['world_frames']):frames.append(dict(world,label='Internal bridge / frozen emission',emissions=events,done=False))
        frames[-1].update(done=True,success=bool(r['successes']),reason='target' if r['successes'] else 'budget')
        return frames,0,0
    if environment != 'original':
        raise ValueError('Agent Bridge currently supports its saved number-line interface')
    result = evaluate(model,[(start,goal)],seed=seed,learning=mode if learning else 'off',
                      trace=True,return_weights=learning)
    if learning:
        model.embedding,model.predictions=result['embedding'],result['predictions']
    frames=[dict(position=start,actions=0,label='Initial parent representations',done=False,tested=0,correct=0)]
    for events,world in zip(result['trace'],result['world_frames']):
        e=events[0]
        label=f'Relation {len(frames)} · parent {"AB"[e["origin"]["parent"]]} · '+(
            f'emission {e["action"]}' if e['action'] is not None else 'measurement')
        frames.append(dict(world,label=label,done=False,emissions=events,active_pairs=[e['chain']],
                           current_pairs=[dict(region=0,pair=e['successor'])] if e['successor'] else [],
                           tested=1,correct=int(e['modal_representation_match']),
                           prediction_metric='modal representation agreement',
                           empirical_error=e['empirical_error'],structural_error=e['structural_error']))
    frames[-1].update(done=True,success=bool(result['successes']),
                     reason='target' if result['successes'] else 'action_limit' if frames[-1]['actions']>=12 else 'round_limit')
    empirical = result['tested'] if learning and mode in ('empirical','both') else 0
    structural = result['structural_checks'] if learning and mode in ('structural','both') else 0
    return frames,empirical,structural
