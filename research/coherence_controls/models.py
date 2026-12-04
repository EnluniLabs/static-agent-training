"""Common anonymous runtime for every arm; deterministic transition buffers are frozen."""
import random,copy
from static_agent_training.experimental.agent_d_control import AnonymousStates,AgentDControl,AgentDControlBridge,evaluate
from static_agent_training.experimental.agent_d_control_accelerated import NativeDControl
from static_agent_training.experimental.agent_internal_bridge_accelerated import NativeInternalBridge
from .graphs import fixed_logits

SPECIALIST=NativeDControl();BRIDGE=NativeInternalBridge()

def ids(n):return tuple('d:'+f'{i:08d}' for i in range(n))
def initialize(graph,seed,parents=()):
    rng=random.Random(seed);n=graph['nodes'];states=AnonymousStates(ids(n));rows=lambda width:[[rng.gauss(0,.5) for _ in range(width)] for _ in range(n)]
    embedding=rows(25)
    if parents:
        targets=sum(len(p.ids) for p in parents)+n
        return AgentDControlBridge(parents,states,embedding,[[r] for r in rows(targets)],fixed_logits(graph),kernels=BRIDGE)
    return AgentDControl(states,embedding,rows(24),fixed_logits(graph),action_logits=rows(9),mode_logits=rows(1),regions=2,balanced_input=True,kernels=SPECIALIST)

def fields(model):return ('embedding','predictions') if isinstance(model,AgentDControlBridge) else ('embedding','continuation','action_logits','mode_logits')
def trainable_count(model):
    def size(value):return sum(size(x) for x in value) if isinstance(value,list) else 1
    return sum(size(getattr(model,name)) for name in fields(model))
def mutate(model,rng,std=.1):
    child=model.copy()
    def noise(value):return [noise(x) for x in value] if isinstance(value,list) else value+rng.gauss(0,std)
    for field in fields(child):setattr(child,field,noise(getattr(child,field)))
    assert child.transitions==model.transitions
    return child

def load(data):
    cls=AgentDControlBridge if data['schema_version']==AgentDControlBridge.schema else AgentDControl
    return cls.from_data(data,kernels=BRIDGE if cls is AgentDControlBridge else SPECIALIST)

def evaluate_frozen(model,tasks,seed,efficiency=0):return evaluate(model,tasks,seed=seed,learning='off',efficiency_bonus=efficiency)
