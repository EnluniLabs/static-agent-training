"""Anonymous stochastic-state D control; no lambda terms or fixed successors."""
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType
import hashlib,math,random
from .agent_z_plus import AgentZPlus
from .agent_z import Chain,bits
from .agent_z_kernels import PythonKernels
from .agent_bridge import softmax,identity

@dataclass(frozen=True)
class AnonymousStates:
    nodes: tuple
    def __post_init__(self):
        nodes=tuple(self.nodes)
        if not nodes or tuple(sorted(set(nodes)))!=nodes or any(not isinstance(n,str) or not n.startswith('d:') for n in nodes):raise ValueError('Expected sorted unique anonymous node IDs')
        object.__setattr__(self,'nodes',nodes)
    @property
    def successors(self):return MappingProxyType({})
    @cached_property
    def fingerprint(self):
        from ..speciation import Structure as Descriptor
        digest=hashlib.sha256(('d-control-nodes:'+','.join(self.nodes)).encode()).digest()
        return digest,Descriptor(frozenset(),frozenset(self.nodes),frozenset())
    @classmethod
    def generate(cls,count,rng):
        if type(count)is not int or count<1:raise ValueError('Positive node count required')
        return cls(tuple(sorted('d:'+f'{rng.getrandbits(128):032x}' for _ in range(count))))

def next_state(model,node,rng):
    row=model.transitions[model.index[node]]
    i=rng.choices(range(len(model.ids)+1),weights=softmax(row))[0]
    return model.ids[i] if i<len(model.ids) else None

def validate_rows(rows,count,width):
    if len(rows)!=count or any(len(r)!=width or not all(map(math.isfinite,r)) for r in rows):raise ValueError('Invalid D control parameter dimensions/values')

class AgentDControl(AgentZPlus):
    schema='crt-agent-d-control-stochastic-v1'
    def __init__(self,states,embedding,continuation,transitions,*,action_logits,mode_logits,regions=2,balanced_input=True,kernels=None):
        self.structure=states;self.ids=states.nodes;self.index={q:i for i,q in enumerate(self.ids)}
        self.embedding=[list(r) for r in embedding];self.continuation=[list(r) for r in continuation]
        self.transitions=[list(r) for r in transitions];self.action_logits=[list(r) for r in action_logits];self.mode_logits=[list(r) for r in mode_logits]
        self.width=len(self.continuation[0]) if self.continuation else 0
        self.regions=regions;self.balanced_input=balanced_input;self.kernels=kernels or PythonKernels();self._emission_modes=[]
        if self.width not in (8,24) or type(regions)is not int or not 1<=regions<=min(8,self.width) or (balanced_input and self.width!=24):raise ValueError('Unsupported D control interface/regions')
        for rows,width in [(self.embedding,self.width+1),(self.continuation,self.width),(self.transitions,len(self.ids)+1),(self.action_logits,9),(self.mode_logits,1)]:validate_rows(rows,len(self.ids),width)
    def to_data(self):
        return dict(schema_version=self.schema,nodes=list(self.ids),embedding=self.embedding,continuation=self.continuation,transitions=self.transitions,action_logits=self.action_logits,mode_logits=self.mode_logits,regions=self.regions,balanced_input=self.balanced_input)
    @classmethod
    def from_data(cls,data,*,kernels=None):
        if data.get('schema_version')!=cls.schema or 'pairs' in data or 'successors' in data:raise ValueError('Expected anonymous stochastic D control data')
        return cls(AnonymousStates(tuple(data['nodes'])),data['embedding'],data['continuation'],data['transitions'],action_logits=data['action_logits'],mode_logits=data['mode_logits'],regions=data['regions'],balanced_input=data['balanced_input'],kernels=kernels)
    def world(self):
        from .agent_z_environment import NumberLine,NeighborNumberLine,BalancedNeighborNumberLine
        return (BalancedNeighborNumberLine if self.balanced_input else NeighborNumberLine if self.width==24 else NumberLine)()
    def copy(self):return self.from_data(self.to_data(),kernels=self.kernels)

from .agent_internal_bridge import AgentInternalBridge
class AgentDControlBridge(AgentInternalBridge):
    schema='crt-agent-d-control-bridge-v1'
    def __init__(self,parents,states,embedding,predictions,transitions,*,kernels=None,vacant_only=False):
        if not all(isinstance(p,AgentDControl) for p in parents):raise ValueError('D control bridge requires D control specialists')
        super().__init__(parents,states,embedding,predictions,kernels=kernels,vacant_only=vacant_only)
        self.transitions=[list(r) for r in transitions];validate_rows(self.transitions,len(self.ids),len(self.ids)+1)
    def to_data(self):
        return dict(schema_version=self.schema,nodes=list(self.ids),transitions=self.transitions,embedding=self.embedding,predictions=self.predictions,parents=[p.to_data() for p in self.parents],parent_ids=list(self.parent_ids),regions=1,vacant_only=self.vacant_only)
    @classmethod
    def from_data(cls,data,*,kernels=None):
        if data.get('schema_version')!=cls.schema or 'pairs' in data or 'successors' in data:raise ValueError('Expected stochastic D bridge artifact')
        m=cls([AgentDControl.from_data(p) for p in data['parents']],AnonymousStates(tuple(data['nodes'])),data['embedding'],data['predictions'],data['transitions'],kernels=kernels,vacant_only=data.get('vacant_only',False))
        if list(m.parent_ids)!=data['parent_ids']:raise ValueError('Frozen D parent identity mismatch')
        return m

def evaluate(agent,tasks,*,seed,learning='off',round_limit=64,trace=False,return_weights=False,efficiency_bonus=0.,**kwargs):
    if not math.isfinite(efficiency_bonus) or not 0<=efficiency_bonus<=1:raise ValueError('Invalid efficiency bonus')
    if isinstance(agent,AgentDControlBridge):
        from .agent_internal_bridge import evaluate as evaluate_bridge
        return evaluate_bridge(agent,tasks,seed=seed,learning=learning,round_limit=round_limit,trace=trace,return_weights=return_weights)
    if learning!='off':raise ValueError('Evolution-only D control; no coherent structural target or lifetime updates')
    tasks=tuple(tasks)
    if type(round_limit)is not int or round_limit<1 or any(len(t)!=2 or any(type(v)is not int or not -20<=v<=20 for v in t) for t in tasks):raise ValueError('Invalid tasks/budgets')
    from .agent_d_control_accelerated import NativeDControl
    if isinstance(agent.kernels,NativeDControl):
        result=agent.kernels.evaluate(agent,tasks,seed=seed,round_limit=round_limit,trace=trace,return_weights=return_weights)
        if efficiency_bonus:result['fitness']=result['successes']+efficiency_bonus*(result['successes']-result['successful_actions']/12)
        return result
    rng=random.Random(seed);world=agent.world();records=[];frames=[];wins=rounds=actions=successful_actions=0
    for episode,task in enumerate(tasks):
        active=list(agent.activate(world.reset(task),rng))
        for _ in range(round_limit):
            if world.done or not active:break
            signals=[];modes=[];events=[];following=[];agent._emission_modes=[]
            for chain in sorted(active,key=lambda c:c.region):
                q=chain.pair;signal=agent._sample_signal(PythonKernels.probabilities(agent.continuation[agent.index[q]]),rng,world,agent.index[q]);action=agent._emission_modes[-1]
                nxt=next_state(agent,q,rng)
                if nxt is not None:following.append(Chain(chain.region,nxt))
                signals.append(signal);modes.append(action)
                events.append(dict(episode=episode,region=chain.region,node=q,successor=nxt,signal=signal.hex(),action=world._action_wire(signal).hex() if action else None))
            feedback=world.interpret(signals,action_mask=modes);active=following
            if feedback.observation is not None and not world.done:
                occupied={c.region:c for c in active};v=bits(feedback.observation,agent.width)
                for region in range(agent.regions):
                    if region not in occupied:occupied[region]=Chain(region,rng.choices(agent.ids,weights=agent._embedding(v,region))[0])
                active=[occupied[r] for r in sorted(occupied)]
            rounds+=1
            if trace:records.append(events);frames.append(dict(position=world.position,actions=12-world.remaining))
        wins+=world.position==world.goal;actions+=12-world.remaining
        if world.position==world.goal:successful_actions+=12-world.remaining
    result=dict(successes=wins,episodes=len(tasks),rounds=rounds,actions=actions,successful_actions=successful_actions)
    if efficiency_bonus:result["fitness"]=wins+efficiency_bonus*(wins-successful_actions/12)
    if trace:result.update(trace=records,world_frames=frames)
    if return_weights:result.update(embedding=agent.embedding,continuation=agent.continuation,transitions=agent.transitions,action_logits=agent.action_logits,mode_logits=agent.mode_logits)
    return result
