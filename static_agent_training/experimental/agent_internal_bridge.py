"""Shared frozen repertoires with evolution-only internal bridge continuations."""
import math
import random
from .agent_z import Structure, Chain, bits
from .agent_z_plus import AgentZPlus
from .agent_z_kernels import PythonKernels
from .agent_bridge import identity, softmax

def clone_specialist(parent):
    if parent.schema=='crt-agent-d-control-stochastic-v1':
        from .agent_d_control import AgentDControl
        return AgentDControl.from_data(parent.to_data())
    return AgentZPlus.from_data(parent.to_data(),kernels=PythonKernels())

def next_internal(model,node,rng):
    if hasattr(model,'transitions'):
        from .agent_d_control import next_state
        return next_state(model,node,rng)
    return model.structure.successors.get(node)

class AgentInternalBridge:
    schema='crt-agent-internal-bridge-local-v4'
    multi_schema='crt-agent-internal-bridge-multi-v5'
    regions=1
    def __init__(self,parents,structure,embedding,predictions,*,exploration=0.,kernels=None,vacant_only=False):
        self.parents=tuple(clone_specialist(p) for p in parents)
        if not 2 <= len(self.parents) <= 4: raise ValueError('Two to four frozen repertoires required')
        if len(self.parents) != 2: self.schema=self.multi_schema
        a=self.parents[0]
        if a.width not in (8,24) or any((p.width,p.balanced_input)!=(a.width,a.balanced_input) for p in self.parents):raise ValueError('Matching number-line interfaces required')
        if sum(p.regions for p in self.parents)>8:raise ValueError('At most eight combined inherited regions supported')
        self.width=a.width;self.structure=structure;self.ids=tuple(structure.nodes if hasattr(structure,"nodes") else structure.pairs);self.index={q:i for i,q in enumerate(self.ids)}
        self.parent_ids=tuple(identity(p.to_data()) for p in self.parents)
        # Source-qualified mapping identities preserve both frozen mappings when
        # the same mathematical pair occurs in both inherited repertoires.
        self.targets=tuple((p,q) for p,parent in enumerate(self.parents) for q in parent.ids)+tuple((len(self.parents),q) for q in self.ids)
        self.embedding=[list(r) for r in embedding];self.predictions=[[list(r) for r in p] for p in predictions]
        self.kernels=kernels;self.exploration=0.
        if type(vacant_only) is not bool:raise ValueError("vacant_only must be boolean")
        self.vacant_only=vacant_only
        if len(self.embedding)!=len(self.ids) or any(len(r)!=self.width+1 or not all(map(math.isfinite,r)) for r in self.embedding):raise ValueError('Invalid bridge embedding')
        if len(self.predictions)!=len(self.ids) or any(len(p)!=1 or len(p[0])!=len(self.targets) or not all(map(math.isfinite,p[0])) for p in self.predictions):raise ValueError('Internal continuations must target repertoire anchors only')
    def world(self):
        from .agent_z_environment import NumberLine,NeighborNumberLine,BalancedNeighborNumberLine
        a=self.parents[0];return (BalancedNeighborNumberLine if a.balanced_input else NeighborNumberLine if self.width==24 else NumberLine)()
    def to_data(self):
        return dict(schema_version=self.schema,parents=[p.to_data() for p in self.parents],parent_ids=list(self.parent_ids),pairs=dict(self.structure.pairs),successors=dict(self.structure.successors),regions=1,embedding=self.embedding,predictions=self.predictions,exploration=0.,vacant_only=self.vacant_only)
    @classmethod
    def from_data(cls,data,*,kernels=None):
        if data.get('schema_version') not in (cls.schema,cls.multi_schema):raise ValueError('Expected internal-only bridge; proposal selectors cannot be imported')
        if (data['schema_version']==cls.schema and len(data['parents'])!=2) or (data['schema_version']==cls.multi_schema and not 3<=len(data['parents'])<=4):raise ValueError('Bridge schema and specialist count disagree')
        m=cls([AgentZPlus.from_data(p) for p in data['parents']],Structure(data['pairs'],data['successors']),data['embedding'],data['predictions'],kernels=kernels,vacant_only=data.get('vacant_only',False))
        if list(m.parent_ids)!=data['parent_ids']:raise ValueError('Frozen parent identity mismatch')
        return m
    def copy(self):return self.from_data(self.to_data(),kernels=self.kernels)
    def embed(self,observation):
        return PythonKernels.embedding(self.embedding,range(len(self.ids)),bits(observation,self.width),0,1)


def evaluate(agent,tasks,*,seed,learning='off',round_limit=64,trace=False,return_weights=False,**kwargs):
    if learning!='off':raise ValueError('Internal bridge is evolution-only; lifetime updates are disabled')
    tasks=tuple(tasks)
    if type(round_limit)!=int or round_limit<1 or any(len(t)!=2 or any(type(v)!=int or not -20<=v<=20 for v in t) for t in tasks):raise ValueError('Invalid evaluation budget/tasks')
    if agent.kernels is not None:return agent.kernels.evaluate(agent,tasks,seed=seed,learning=learning,round_limit=round_limit,trace=trace,return_weights=return_weights)
    rng=random.Random(seed);world=agent.world();records=[];frames=[];rounds=actions=successes=0
    def activate_bridge(obs):return rng.choices(agent.ids,weights=agent.embed(obs))[0]
    for episode,task in enumerate(tasks):
        obs=world.reset(task)
        active=[[] for _ in agent.parents]
        controller=activate_bridge(obs)
        for iteration in range(round_limit):
            if world.done:break
            events=[];pending=None
            if controller is not None:
                q=controller;t=rng.choices(agent.targets,weights=softmax(agent.predictions[agent.index[q]][0]))[0]
                controller=next_internal(agent,q,rng)
                if t[0]==len(agent.parents):pending=t[1]
                else:
                    # Internal activation addresses region zero in that parent;
                    # other regions retain their own original chains.
                    if not agent.vacant_only or not any(c.region==0 for c in active[t[0]]):
                        active[t[0]]=[c for c in active[t[0]] if c.region!=0]+[Chain(0,t[1])]
                events.append(dict(kind='internal',source=q,target=list(t),action=None))
            signals=[];modes=[];origins=[];following=[[] for _ in agent.parents]
            for p,parent in enumerate(agent.parents):
                parent._emission_modes=[]
                for chain in sorted(active[p],key=lambda c:c.region):
                    q=chain.pair
                    signal=parent._sample_signal(parent.kernels.probabilities(parent.continuation[parent.index[q]]),rng,world,parent.index[q])
                    action=parent._emission_modes[-1] if parent.mode_logits is not None else world._action_wire(signal) in world.actions
                    signals.append(signal);modes.append(action);origins.append((p,chain.region,q))
                    nextpair=next_internal(parent,q,rng)
                    if nextpair is not None:following[p].append(Chain(chain.region,nextpair))
                    events.append(dict(kind='inherited',parent=p,region=chain.region,source=q,signal=signal.hex(),action=world._action_wire(signal).hex() if action else None))
            feedback=world.interpret(tuple(signals),action_mask=tuple(modes)) if signals else None
            active=following
            if feedback is not None and feedback.observation is not None and not world.done:
                obs=feedback.observation
                # Only a parent's own tested expectation grants local feedback.
                recipients={origins[i][0] for i in feedback.recipients}
                values=bits(obs,agent.width)
                for p in sorted(recipients):
                    parent=agent.parents[p];occupied={c.region:c for c in active[p]}
                    for region in range(parent.regions):
                        if region not in occupied:occupied[region]=Chain(region,rng.choices(parent.ids,weights=parent._embedding(values,region))[0])
                    active[p]=[occupied[r] for r in sorted(occupied)]
                if controller is None:controller=activate_bridge(obs)
            if pending is not None:controller=pending
            if controller is None and not any(active) and not world.done:
                obs=world.measurement();active=[[] for _ in agent.parents];controller=activate_bridge(obs)
            rounds+=1
            if trace:records.append([dict(e,episode=episode) for e in events]);frames.append(dict(position=world.position,actions=12-world.remaining))
        successes+=world.position==world.goal;actions+=12-world.remaining
    result=dict(successes=successes,episodes=len(tasks),rounds=rounds,actions=actions,tested=0,correct=0,modal_representation_agreement=0,structural_checks=0,mean_empirical_error=0.,mean_structural_error=0.,mean_compatibility=0.)
    if trace:result.update(trace=records,world_frames=frames)
    if return_weights:result.update(embedding=agent.embedding,predictions=agent.predictions)
    return result
