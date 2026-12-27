"""Agent S+: native global re-representation with a recoverable frozen S covering."""
from math import isfinite
from .agent_s import AgentS,validate_evaluation

def validate_permutation(permutation,width,regions=None):
 p=list(permutation)
 if len(p)!=width or any(type(i)is not int for i in p) or sorted(p)!=list(range(width)):raise ValueError('Covering must be a coordinate bijection')
 if regions is not None and any(i%regions!=j%regions for j,i in enumerate(p)):raise ValueError('Covering must preserve sensory regions')
 return p

def represent(signal,permutation,width):
 return sum(((signal>>(width-i-1))&1)<<(width-j-1) for j,i in enumerate(permutation))

class AgentSPlus:
 schema='crt-agent-s-plus-global-cover-v2'
 legacy_schema='crt-agent-s-plus-global-cover-v1'
 def __init__(self,source,*,permutation=None,evidence=None,evidence_count=0,embedding=None,expectations=None,adaptation='none',cover_objective='positive-support',cross_region_cover=False,sensory_wiring=None,protected_pairs=None):
  self.base=AgentS.from_data(source.to_data());self.width=self.base.width;self.regions=self.base.regions
  self.cross_region_cover=bool(cross_region_cover)
  self.protected_pairs=tuple(protected_pairs or ())
  if self.protected_pairs:
   from ..initialize import term_id
   self.protected_terms={term_id(t) for q in self.protected_pairs for t in self.base.pairs[q]}
  self.sensory_wiring=None if sensory_wiring is None else validate_permutation(sensory_wiring,self.width)
  self.permutation=validate_permutation(list(range(self.width)) if permutation is None else permutation,self.width,None if self.cross_region_cover else self.regions)
  self.evidence=[[0.]*self.width for _ in range(self.width)] if evidence is None else [list(r) for r in evidence]
  if len(self.evidence)!=self.width or any(len(r)!=self.width or any(not isfinite(v) or v<0 for v in r) for r in self.evidence):raise ValueError('Invalid covering evidence')
  if type(evidence_count)is not int or not 0<=evidence_count<2**31:raise ValueError('Invalid evidence count')
  if adaptation not in ('none','local','local-legacy','global'):raise ValueError('Invalid adaptation kind')
  if cover_objective not in ('positive-support','nll'):raise ValueError('Invalid covering objective')
  self.evidence_count=evidence_count;self.adaptation=adaptation;self.cover_objective=cover_objective
  self.embedding=[r[:] for r in (self.base.embedding if embedding is None else embedding)]
  self.expectations=[r[:] for r in (self.base.expectations if expectations is None else expectations)]
  # Reuse established matrix-shape/numerical validation without changing the source.
  data=self.base.to_data();data.update(embedding=self.embedding,expectations=self.expectations);AgentS.from_data(data)
 @property
 def reduction_budget(self):return self.base.reduction_budget
 @property
 def reduction_seed(self):return self.base.reduction_seed
 @property
 def max_nodes(self):return self.base.max_nodes
 @property
 def balanced_input(self):return self.base.balanced_input
 @property
 def index(self):return self.base.index
 @property
 def output_index(self):return self.base.output_index
 @property
 def mode_logits(self):return self.base.mode_logits
 @property
 def action_logits(self):return self.base.action_logits
 @property
 def ids(self):return self.base.ids
 @property
 def term_ids(self):return self.base.term_ids
 @property
 def structure(self):return self.base.structure
 def to_data(self):return dict(schema_version=self.schema,source=self.base.to_data(),permutation=self.permutation[:],evidence=[r[:] for r in self.evidence],evidence_count=self.evidence_count,embedding=[r[:] for r in self.embedding],expectations=[r[:] for r in self.expectations],adaptation=self.adaptation,cover_objective=self.cover_objective,**({"protected_pairs":list(self.protected_pairs)} if self.protected_pairs else {}),**({'sensory_wiring':self.sensory_wiring[:]} if self.sensory_wiring is not None else {}),**({'cross_region_cover':True} if self.cross_region_cover else {}))
 @classmethod
 def from_data(cls,data,*,kernels=None):
  version=data.get('schema_version')
  if version not in (cls.schema,cls.legacy_schema):raise ValueError('Expected Agent S+ global-cover candidate')
  values={k:data[k] for k in ['permutation','evidence','evidence_count','embedding','expectations','adaptation']}
  values['protected_pairs']=data.get('protected_pairs')
  if 'sensory_wiring' in data:values['sensory_wiring']=data['sensory_wiring']
  if version==cls.legacy_schema:
   values['cover_objective']='nll'
   if values['adaptation']=='local':values['adaptation']='local-legacy'
  else:values['cover_objective']=data['cover_objective']
  values['cross_region_cover']=data.get('cross_region_cover',False)
  return cls(AgentS.from_data(data['source']),**values)
 def reset_covering(self):return AgentSPlus(self.base)

def evaluate(model,tasks,*,seed=0,learning='off',rate=.05,round_limit=64,trace=False,return_state=False,environment_permutation=None,environment='original',chains_per_region=1,sensory_regions=None):
 if sensory_regions is not None and (type(sensory_regions) is not int or not 1<=sensory_regions<=min(8,model.width)):
  raise ValueError('Invalid sensory region count')
 if sensory_regions is not None and sensory_regions!=model.regions:
  if model.adaptation!='none' or model.evidence_count or list(model.permutation)!=list(range(model.width)):
   raise ValueError('Changing sensory partitions requires an unadapted source')
  data=model.base.to_data()
  data['regions']=sensory_regions
  model=AgentSPlus(AgentS.from_data(data))
 from .agent_s_plus_environment import RewiredNumberLine
 spec=RewiredNumberLine.create() if environment=='rewired-number-line' else environment if isinstance(environment,RewiredNumberLine) else None
 if spec is not None:
  if environment_permutation is not None:raise ValueError('Specify the rewired environment or a raw mapping, not both')
  if (model.width,model.regions,model.balanced_input)!=(24,2,True):raise ValueError('Candidate does not match the rewired sensory interface')
  environment_permutation=spec.permutation;environment='original'
 if environment not in ('original','lights-out-2x2','lights-out','lights-out-3x3','grid-2d'):raise ValueError('Unsupported S+ environment')
 if environment=='lights-out-3x3':environment='lights-out'
 if learning not in ('off','local','global','local-legacy','global-legacy'):raise ValueError('Choose off, local baseline, or global covering learning')
 kind='global' if learning=='global-legacy' else learning
 if learning!='off' and model.adaptation not in ('none',kind):raise ValueError('Use independent copies for different learning rules')
 if learning in ('global','global-legacy'):
  wanted='nll' if learning=='global-legacy' else 'positive-support'
  if model.evidence_count and model.cover_objective!=wanted:raise ValueError('Reset the covering before changing its evidence objective')
 tasks=tuple(tasks)
 if environment=='grid-2d':
  from .grid_2d_environment import decode
  if model.width!=24:raise ValueError('Grid requires 24-bit sensory interface')
  for t in tasks:
   if len(t)!=2:raise ValueError('Grid tasks require start and goal')
   decode(t[0]);decode(t[1])
  validate_evaluation(model.base,[(0,0)]*len(tasks),'off',rate,round_limit)
 elif environment.startswith('lights-out'):
  from ..lights_out import solutions
  if model.width!=24 or any(len(t)!=2 or type(t[0])is not int or type(t[1])is not int or t[0]==0 or t[0] not in solutions(environment) or t[1]!=0 for t in tasks):raise ValueError('Expected 24-bit S+ and nonzero solvable puzzle boards targeting zero')
  validate_evaluation(model.base,[(0,0)]*len(tasks),'off',rate,round_limit)
 else:tasks=validate_evaluation(model.base,tasks,'empirical' if learning=='local-legacy' else 'input-evidence' if learning=='local' else 'off',rate,round_limit)
 if model.evidence_count+len(tasks)*round_limit*model.regions>=2**31:raise ValueError('Covering evidence count would overflow')
 env=validate_permutation(list(range(model.width)) if environment_permutation is None else environment_permutation,model.width)
 from .agent_s_plus_kernels import evaluate_native
 result=evaluate_native(model,tasks,seed=seed,learning=learning,rate=rate,round_limit=round_limit,trace=trace,environment_permutation=env,environment=environment,chains_per_region=chains_per_region)
 if not return_state:result.pop('state')
 return result

def retained(result):return AgentSPlus.from_data(result['state'])
