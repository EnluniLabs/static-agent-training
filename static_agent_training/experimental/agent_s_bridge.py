"""Native-only, reduction-derived internal bridge over frozen Agent S banks."""
import hashlib,json,math
from .agent_s import AgentS,validate_evaluation
from .agent_s_kernels import NativeS

def identity(model):return hashlib.sha256(json.dumps(model.to_data(),sort_keys=True,separators=(',',':')).encode()).hexdigest()

class AgentSBridge:
 schema='crt-agent-s-bridge-v1'
 def __init__(self,parents,pairs,terms,embedding,target_logits,*,reduction_budget=64,max_nodes=256,reduction_seed=0,regions=1):
  self.parents=tuple(AgentS.from_data(p.to_data()) for p in parents)
  if not 2<=len(self.parents)<=4:raise ValueError('Two to four frozen S specialists required')
  first=self.parents[0]
  if any((p.width,p.balanced_input)!=(first.width,first.balanced_input) for p in self.parents) or sum(p.regions for p in self.parents)>(12 if first.action_count==12 else 8):raise ValueError('Matching sensory interfaces and at most eight bank regions required')
  if any(p.action_count!=first.action_count for p in self.parents):raise ValueError('Matching physical action alphabets required')
  self.width=first.width;self.balanced_input=first.balanced_input;self.regions=regions;self.action_count=first.action_count
  self.core=AgentS(pairs,embedding,[[0.]*self.width for _ in terms],[[0.]*self.action_count for _ in terms],[[0.] for _ in terms],terms=terms,regions=regions,width=self.width,balanced_input=self.balanced_input,reduction_budget=reduction_budget,max_nodes=max_nodes,reduction_seed=reduction_seed,action_count=self.action_count)
  self.ids=self.core.ids;self.index=self.core.index;self.term_ids=self.core.term_ids;self.output_index=self.core.output_index;self.embedding=self.core.embedding
  self.targets=tuple((p,q) for p,bank in enumerate(self.parents) for q in bank.ids)+tuple((len(self.parents),q) for q in self.ids)
  self.target_logits=[list(r) for r in target_logits]
  if len(self.target_logits)!=len(self.term_ids) or any(len(r)!=len(self.targets) or not all(map(math.isfinite,r)) for r in self.target_logits):raise ValueError('Invalid internal-only target head')
  self.parent_ids=tuple(identity(p) for p in self.parents)
 @property
 def reduction_budget(self):return self.core.reduction_budget
 @property
 def max_nodes(self):return self.core.max_nodes
 @property
 def structure(self):return self.core.structure
 def world(self):return self.parents[0].world()
 def to_data(self):
  core=self.core.to_data()
  for key in ['schema_version','expectations','action_logits','mode_logits']:core.pop(key)
  return dict(schema_version=self.schema,regions=self.regions,width=self.width,parents=[p.to_data() for p in self.parents],parent_ids=list(self.parent_ids),controller=core,target_logits=[r[:] for r in self.target_logits])
 @classmethod
 def from_data(cls,data,*,kernels=None):
  if data.get('schema_version')!=cls.schema:raise ValueError('Expected Agent S bridge')
  core=dict(data['controller']);
  if core['regions']!=data['regions']:raise ValueError('Bridge region metadata mismatch')
  core.pop('width');core.pop('balanced_input');core.pop('action_count',None)
  model=cls([AgentS.from_data(p) for p in data['parents']],target_logits=data['target_logits'],**core)
  if list(model.parent_ids)!=data['parent_ids']:raise ValueError('Frozen S specialist identity mismatch')
  return model

def evaluate(model,tasks,*,seed=0,learning='off',rate=.05,round_limit=64,trace=False,return_weights=False,environment='original',**kwargs):
 from .agent_s_plus_environment import RewiredNumberLine
 spec=RewiredNumberLine.create() if environment=='rewired-number-line' else environment if isinstance(environment,RewiredNumberLine) else None
 mapping=None
 if spec is not None:
  if model.width!=24 or not model.balanced_input or any(p.regions!=2 for p in model.parents):raise ValueError('Bridge banks must match the rewired 24-bit two-region sensor')
  mapping=spec.permutation;environment='original'
 if environment not in ('original','lights-out-2x2','grid-2d'):raise ValueError('Unsupported S bridge environment')
 tasks=tuple(tasks)
 if environment=='grid-2d':
  from .grid_2d_environment import decode
  if model.width!=24:raise ValueError('Grid requires the 24-bit sensory interface')
  for task in tasks:
   if len(task)!=2:raise ValueError('Grid tasks require start and goal cells')
   decode(task[0]);decode(task[1])
  checked=[(0,0)]*len(tasks)
 else:checked=tasks
 validate_evaluation(model.core,checked,learning,rate,round_limit)
 for p in model.parents:validate_evaluation(p,checked,learning,rate,round_limit)
 if environment=='lights-out-2x2' and any(not 1<=start<=15 or goal!=0 for start,goal in tasks):raise ValueError('Expected nonzero 2x2 board and zero goal')
 from .agent_s_bridge_kernels import evaluate_native
 return evaluate_native(model,tasks,seed=seed,learning=learning,rate=rate,round_limit=round_limit,trace=trace,return_weights=return_weights,environment=environment,observation_map=mapping)

def retain_lifetime(model,result):
 """Return an adapted copy; original candidate and provenance remain untouched."""
 data=model.to_data();data['controller']['embedding']=result['embedding']
 for i,parent in enumerate(data['parents']):parent['embedding']=result['bank_embeddings'][i];parent['expectations']=result['bank_expectations'][i]
 data['parent_ids']=[identity(AgentS.from_data(p)) for p in data['parents']]
 return AgentSBridge.from_data(data)
