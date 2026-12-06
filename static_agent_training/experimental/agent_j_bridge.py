"""Internal-only J bridge over independently frozen J specialists."""
import ctypes as c
from .agent_j import AgentJ,JStructure
from .agent_s_bridge import AgentSBridge,identity
from .agent_s import AgentS,validate_evaluation
from .agent_s_plus import AgentSPlus
from .agent_s_bridge_kernels import evaluate_native

class AgentJBridge(AgentSBridge):
 schema='crt-agent-j-bridge-v1'
 def __init__(self,parents,controller,target_logits):
  if not isinstance(controller,AgentJ) or any(not isinstance(p,AgentJ) for p in parents):raise ValueError('J bridge requires J banks and a J controller')
  controller=AgentJ.from_data(controller.to_data());controller.regions=1;controller.base.regions=1
  controller.expectations=[[0.]*controller.width for _ in controller.term_ids];controller.base.expectations=[r[:] for r in controller.expectations];controller.base.action_logits=[[0.]*9 for _ in controller.term_ids];controller.base.mode_logits=[[0.] for _ in controller.term_ids]
  def materialize(p):return AgentS.from_data(p.base.to_data()|dict(embedding=p.embedding,expectations=p.expectations))
  super().__init__([materialize(p) for p in parents],controller.pairs,controller.terms,controller.embedding,target_logits,reduction_budget=controller.reduction_budget,max_nodes=controller.max_nodes,reduction_seed=controller.reduction_seed)
  self.parents=tuple(AgentJ.from_data(p.to_data()) for p in parents);self.core=AgentJ.from_data(controller.to_data());self.embedding=self.core.embedding;self.parent_ids=tuple(identity(p) for p in self.parents)
 @property
 def structure(self):return self.core.structure
 def to_data(self):
  core=self.core.base.to_data()
  for key in ['schema_version','expectations','action_logits','mode_logits']:core.pop(key)
  core.update(embedding=[r[:] for r in self.core.embedding],successors=dict(self.core.successors),schema_version='crt-agent-j-internal-v1')
  return dict(schema_version=self.schema,parents=[p.to_data() for p in self.parents],parent_ids=list(self.parent_ids),controller=core,target_logits=[r[:] for r in self.target_logits])
 @classmethod
 def from_data(cls,data,*,kernels=None):
  if data.get('schema_version')!=cls.schema:raise ValueError('Expected Agent J bridge')
  core=dict(data['controller'])
  if core.pop('schema_version',None)!='crt-agent-j-internal-v1' or any(k in core for k in ('expectations','action_logits','mode_logits')):raise ValueError('Expected internal-only J controller')
  links=core.pop('successors');n=len(core['terms']);w=core['width'];source=AgentS(**core,expectations=[[0.]*w for _ in range(n)],action_logits=[[0.]*9 for _ in range(n)],mode_logits=[[0.] for _ in range(n)])
  model=cls([AgentJ.from_data(p) for p in data['parents']],AgentJ(source,links),data['target_logits'])
  if list(model.parent_ids)!=data['parent_ids']:raise ValueError('Frozen J bank identity mismatch')
  return model

def evaluate(model,tasks,*,seed=0,learning='off',rate=.05,round_limit=64,trace=False,return_weights=False,environment='original'):
 if learning not in ('off','input-evidence','input','empirical'):raise ValueError('Unsupported J bridge learning')
 from .agent_s_plus_environment import RewiredNumberLine
 spec=RewiredNumberLine.create() if environment=='rewired-number-line' else environment if isinstance(environment,RewiredNumberLine) else None
 mapping=None
 if spec is not None:
  if model.width!=24 or not model.balanced_input:raise ValueError('Rewired interface requires balanced 24-bit sensors')
  mapping=spec.permutation;environment='original'
 tasks=tuple(tasks)
 if environment=='grid-2d':
  from .grid_2d_environment import decode
  for t in tasks:
   if len(t)!=2:raise ValueError('Invalid grid task')
   decode(t[0]);decode(t[1])
  checked=[(0,0)]*len(tasks)
 elif environment=='original':checked=tasks
 else:raise ValueError('Unsupported J bridge environment')
 validate_evaluation(model.core.base,checked,learning,rate,round_limit)
 from .agent_j_kernels import library
 lib=library();lib.j_clear_links()
 try:return evaluate_native(model,tasks,seed=seed,learning=learning,rate=rate,round_limit=round_limit,trace=trace,return_weights=return_weights,environment=environment,observation_map=mapping,native_library=lib)
 finally:lib.j_clear_links()

def build(seeds,budgets,rng,config,*,parents,parent=None,kernels=None,mutate_weights=True,inherited_structure=None,reduction_budget=64,max_nodes=256,reduction_seed=None,link_mutation_rate=.05):
 from .agent_j import build as build_core
 core,stops=build_core(seeds,budgets,rng,config,parent=parent.core if parent else None,mutate_weights=mutate_weights,reduction_budget=reduction_budget,max_nodes=max_nodes,reduction_seed=reduction_seed,link_mutation_rate=link_mutation_rate,internal_only=True)
 # The controller has the same J recurrence freedom, but its outputs are internal routes only.
 targets=tuple((p,q) for p,bank in enumerate(parents) for q in bank.ids)+tuple((len(parents),q) for q in core.ids);rows=[]
 for t in core.term_ids:
  old=dict(zip(parent.targets,parent.target_logits[parent.output_index[t]])) if parent is not None and t in parent.output_index else {}
  rows.append([old[x]+rng.gauss(0,config.mutation.weight_stddev) if x in old and mutate_weights else old[x] if x in old else rng.gauss(0,.5) for x in targets])
 return AgentJBridge(parents,core,rows),stops
