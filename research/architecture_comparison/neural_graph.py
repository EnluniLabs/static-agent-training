"""Oracle graph control: fixed one-hot recurrence plus Z+ affine output heads.

This is NOT an independently trained GRU and NOT a substitute for a discovery
comparison. It receives the developed graph explicitly. Existing native CPU
kernels execute its compiled sparse recurrence and all lifetime updates.
"""
from dataclasses import dataclass
from types import MappingProxyType
from static_agent_training.experimental.agent_z_plus import AgentZPlus
from static_agent_training.experimental.agent_z_kernels import NativeKernels

@dataclass(frozen=True)
class IndexedGraph:
    labels: tuple
    targets: tuple
    def __post_init__(self):
        if not self.labels or len(self.labels)!=len(self.targets) or len(set(self.labels))!=len(self.labels):raise ValueError('Invalid index graph')
        if any(type(t)is not int or not -1<=t<len(self.labels) for t in self.targets):raise ValueError('Invalid target')
    @property
    def pairs(self):return MappingProxyType(dict.fromkeys(self.labels))
    @property
    def successors(self):return MappingProxyType({q:self.labels[t] for q,t in zip(self.labels,self.targets) if t>=0})
    def matrix(self):
        n=len(self.labels)
        return [[int(self.targets[j]==i) for j in range(n)] for i in range(n)]
    @classmethod
    def from_matrix(cls,matrix):
        n=len(matrix)
        if n<1 or any(len(row)!=n or any(type(v)is not int or v not in (0,1) for v in row) for row in matrix):raise ValueError('Expected square 0/1 matrix')
        targets=[]
        for j in range(n):
            active=[i for i in range(n) if matrix[i][j]]
            if len(active)>1:raise ValueError('Expected at most one active target per column')
            targets.append(active[0] if active else -1)
        return cls(tuple(f'neural:{i:08d}' for i in range(n)),tuple(targets))

class NeuralGraphControl(AgentZPlus):
    control_schema='research-fixed-graph-neural-zplus-v1'
    def __init__(self,structure,embedding,continuation,*,regions=2,kernels=None,action_logits=None,mode_logits=None,balanced_input=True):
        if not isinstance(structure,IndexedGraph):raise ValueError('Expected index-only graph')
        super().__init__(structure,embedding,continuation,regions=regions,kernels=kernels,
            action_logits=action_logits,mode_logits=mode_logits,balanced_input=balanced_input)
        self.schema=self.control_schema
    def to_data(self):
        return dict(schema_version=self.control_schema,targets=list(self.structure.targets),
            embedding=[r[:] for r in self.embedding],continuation=[r[:] for r in self.continuation],
            action_logits=[r[:] for r in self.action_logits],mode_logits=[r[:] for r in self.mode_logits],
            regions=self.regions,balanced_input=self.balanced_input)
    @classmethod
    def from_data(cls,data,*,kernels=None):
        if data.get('schema_version')!=cls.control_schema:raise ValueError('Expected research neural graph control')
        n=len(data['targets']);graph=IndexedGraph(tuple(f'neural:{i:08d}' for i in range(n)),tuple(data['targets']))
        return cls(graph,data['embedding'],data['continuation'],action_logits=data['action_logits'],mode_logits=data['mode_logits'],regions=data['regions'],balanced_input=data['balanced_input'],kernels=kernels or NativeKernels())

def compile_control(agent):
    if agent.action_logits is None or agent.mode_logits is None:raise ValueError('This oracle requires evolved-mode Z+')
    n=len(agent.ids);targets=tuple(agent.index.get(agent.structure.successors.get(q),-1) for q in agent.ids)
    graph=IndexedGraph(tuple(f'neural:{i:08d}' for i in range(n)),targets)
    return NeuralGraphControl(graph,agent.embedding,agent.continuation,regions=agent.regions,
        kernels=agent.kernels,action_logits=agent.action_logits,mode_logits=agent.mode_logits,
        balanced_input=agent.balanced_input)
