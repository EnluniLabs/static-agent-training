"""D control workspace snapshots, frozen evaluation, playback and graph inspection."""
from pathlib import Path
from .experimental.agent_d_control import AgentDControl,AgentDControlBridge,evaluate
from .experimental.agent_d_control_accelerated import NativeDControl
from .experimental.agent_internal_bridge_accelerated import NativeInternalBridge
from .experimental.agent_z_experiment import read_z_artifact
from .experimental.agent_bridge import softmax

def model_class(data):
    if data.get('schema_version')==AgentDControl.schema:return AgentDControl
    if data.get('schema_version')==AgentDControlBridge.schema:return AgentDControlBridge
    raise ValueError('Unsupported D control artifact')
def build(data):
    cls=model_class(data);return cls.from_data(data,kernels=NativeInternalBridge() if cls is AgentDControlBridge else NativeDControl())
def load(identifier,root):
    prefix,relative=identifier.split(':',1);runs=(Path(root)/'runs').resolve();path=(runs/relative).resolve()
    if prefix!='dcontrol-snapshot' or not path.is_relative_to(runs) or not path.is_file() or path.parent.name!='snapshots':raise ValueError('Unknown D control snapshot')
    data=read_z_artifact(path);build(data);return 'agent-d-control',data,None

def evaluate_frozen(model,tasks,*,seed):return evaluate(model,tasks,seed=seed,learning='off')

def graph(model):
    nodes=[dict(id=q,label=f'Anonymous state {i+1}',kind='state') for i,q in enumerate(model.ids)];edges=[]
    for i,q in enumerate(model.ids):
        probabilities=softmax(model.transitions[i])
        for j in sorted(range(len(model.ids)),key=probabilities.__getitem__,reverse=True)[:4]:edges.append(dict(source=q,target=model.ids[j],kind='successor',value=probabilities[j],measure='stochastic transition'))
        if isinstance(model,AgentDControlBridge):
            p=softmax(model.predictions[i][0])
            for j in sorted(range(len(p)),key=p.__getitem__,reverse=True)[:4]:
                target=model.targets[j];key=f'{target[0]}:{target[1]}';nodes.append(dict(id=key,label=f'Internal address {target[0]}',kind='input'));edges.append(dict(source=q,target=key,kind='output',value=p[j]))
    return dict(nodes=nodes,edges=edges,sensory_partitions=model.regions,action_policy='internal activations only' if isinstance(model,AgentDControlBridge) else 'frozen emission distributions',connection_limit=4)

def attempt(model,start,goal,seed,learning,mode='off',*,environment='original'):
    if learning:raise ValueError('D control uses evolutionary training only')
    if environment!='original':raise ValueError('D control currently supports the original number line')
    result=evaluate(model,[(start,goal)],seed=seed,trace=True);frames=[dict(position=start,actions=0,label='Initial anonymous sensory activation',done=False)]
    for events,world in zip(result['trace'],result['world_frames']):frames.append(dict(world,label='Stochastic internal transition',emissions=events,done=False))
    frames[-1].update(done=True,success=bool(result['successes']),reason='target' if result['successes'] else 'budget')
    return frames,0,0
