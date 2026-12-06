"""Agent J: lambda computations with independently evolvable successor links."""
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType
import hashlib,json,math
from .agent_s import AgentS,validate_evaluation
from .agent_s_plus import AgentSPlus,validate_permutation
from ..initialize import pair_id,term_id
from ..repertoire import freeze

@dataclass(frozen=True)
class JStructure:
 pairs:object
 successors:object
 @cached_property
 def fingerprint(self):
  from ..speciation import Structure
  raw=json.dumps([sorted(self.pairs),sorted(self.successors.items())],separators=(',',':')).encode()
  return hashlib.sha256(b'agent-j-links-v1'+raw).digest(),Structure(frozenset(),frozenset(self.pairs),frozenset(self.successors.items()))

class AgentJ(AgentSPlus):
 schema='crt-agent-j-free-links-v1'
 def __init__(self,source,successors,**kwargs):
  super().__init__(source,**kwargs)
  if set(successors)!=set(self.ids):raise ValueError('J requires one explicit successor choice per pair')
  if any(v is not None and v not in self.index for v in successors.values()):raise ValueError('J successor outside pair registry')
  self.successors=MappingProxyType(dict(successors))
 def __getattr__(self,name):return getattr(self.base,name)
 @property
 def successor_indices(self):return tuple(-1 if self.successors[q] is None else self.index[self.successors[q]] for q in self.ids)
 @cached_property
 def plan(self):
  plan={k:list(v) for k,v in self.base.plan.items()}
  plan['next']=[j if plan['status'][i]==0 else -1 for i,j in enumerate(self.successor_indices)];return plan
 @cached_property
 def structure(self):return JStructure(self.base.pairs,MappingProxyType({q:v for q,v in self.successors.items() if v is not None}))
 def to_data(self):return super().to_data()|dict(successors=dict(self.successors))
 @classmethod
 def from_data(cls,data,*,kernels=None):
  if data.get('schema_version')!=cls.schema:raise ValueError('Expected explicit Agent J schema')
  return cls(AgentS.from_data(data['source']),data['successors'],**{k:data[k] for k in ['permutation','evidence','evidence_count','embedding','expectations','adaptation','cover_objective']})

def evaluate(model,tasks,*,seed=0,learning='off',rate=.05,round_limit=64,trace=False,return_state=False,environment='original',environment_permutation=None):
 if not isinstance(model,AgentJ):raise ValueError('Expected Agent J')
 if learning not in ('off','global','local','input-evidence','empirical','local-legacy','global-legacy'):raise ValueError('Unknown J learning mode')
 learning={'input-evidence':'local','empirical':'local-legacy'}.get(learning,learning);tasks=tuple(tasks)
 if environment=='grid-2d':
  from .grid_2d_environment import decode
  for task in tasks:
   if len(task)!=2:raise ValueError('Grid tasks require start and goal')
   decode(task[0]);decode(task[1])
  checked=[(0,0)]*len(tasks)
 elif environment=='original':checked=tasks
 else:raise ValueError('J currently supports original and grid-2d')
 validate_evaluation(model.base,checked,'off',rate,round_limit)
 kind='global' if learning=='global-legacy' else learning
 if learning!='off' and model.adaptation not in ('none',kind):raise ValueError('Use independent copies for different learning modes')
 wanted='nll' if learning=='global-legacy' else 'positive-support'
 if learning.startswith('global') and model.evidence_count and model.cover_objective!=wanted:raise ValueError('Cannot mix covering objectives')
 if model.evidence_count+len(tasks)*round_limit*model.regions>=2**31:raise ValueError('Evidence count overflow')
 mapping=validate_permutation(list(range(model.width)) if environment_permutation is None else environment_permutation,model.width)
 from .agent_j_kernels import evaluate_native
 result=evaluate_native(model,tasks,seed=seed,learning=learning,rate=rate,round_limit=round_limit,trace=trace,environment_permutation=mapping,environment=environment)
 if not return_state:result.pop('state')
 return result

def build(seeds,budgets,rng,config,*,parent=None,kernels=None,mutate_weights=True,inherited_structure=None,reduction_budget=64,max_nodes=256,reduction_seed=None,link_mutation_rate=.05,internal_only=False):
 if not 0<=link_mutation_rate<=1:raise ValueError('Invalid successor mutation rate')
 # Pair insertion/deletion and term mutation act directly on this registry.
 # No coherent development is used to create additional pairs.
 pairs=dict(sorted({pair_id(*p):tuple(freeze(t) for t in p) for p in seeds}.items()));terms=dict(sorted({term_id(t):t for p in pairs.values() for t in p}.items()));width=parent.width if parent else 24;regions=parent.regions if parent else 2;balanced=parent.balanced_input if parent else True;rs=parent.reduction_seed if parent else reduction_seed if reduction_seed is not None else rng.getrandbits(64)
 probe=AgentS(pairs,[[0.]*(width+1) for _ in pairs],[[0.]*width for _ in terms],[[0.]*9 for _ in terms],[[0.] for _ in terms],terms=terms,width=width,regions=regions,balanced_input=balanced,reduction_budget=reduction_budget,max_nodes=max_nodes,reduction_seed=rs)
 from .agent_j_kernels import normal_forms
 forms,status=normal_forms(probe)
 for term in forms:
  if term is not None:terms[term_id(term)]=term
 terms=dict(sorted(terms.items()))
 def row(key,name,n,input_row=False):
  index=(parent.index if input_row else parent.output_index) if parent is not None else {}
  if key in index:
   old=getattr(parent,name)[index[key]];return [v+rng.gauss(0,config.mutation.weight_stddev) for v in old] if mutate_weights else old[:]
  return [rng.gauss(0,.5) for _ in range(n)]
 base=AgentS(pairs,[row(q,'embedding',width+1,True) for q in pairs],([[0.]*width for t in terms] if internal_only else [row(t,'expectations',width) for t in terms]),([[0.]*9 for t in terms] if internal_only else [row(t,'action_logits',9) for t in terms]),([[0.] for t in terms] if internal_only else [row(t,'mode_logits',1) for t in terms]),terms=terms,width=width,regions=regions,balanced_input=balanced,reduction_budget=reduction_budget,max_nodes=max_nodes,reduction_seed=rs)
 choices=list(pairs)+[None];links={}
 for q in pairs:
  old=parent.successors.get(q) if parent is not None else None
  inherited=parent is not None and q in parent.successors and (old is None or old in pairs)
  links[q]=old if inherited and rng.random()>=link_mutation_rate else rng.choice(choices)
 return AgentJ(base,links),tuple(('NORMAL','BUDGET','SIZE','UNMAPPED')[s] for s in status)

def coherence(model,trace=None):
 coherent={q for i,q in enumerate(model.ids) if model.base.plan['status'][i]==0 and model.base.plan['next'][i]>=0 and model.successor_indices[i]==model.base.plan['next'][i]};normal=[q for i,q in enumerate(model.ids) if model.base.plan['status'][i]==0];available=[q for i,q in enumerate(model.ids) if model.base.plan['status'][i]==0 and model.base.plan['next'][i]>=0]
 result=dict(nonself_coherent_links=sum(model.successors[q]!=q for q in coherent),coherent_links=len(coherent),normal_pairs=len(normal),coherent_target_available=len(available),fraction=len(coherent)/len(normal) if normal else None,uniform_link_chance=(len(available)/len(normal)/(len(model.ids)+1)) if normal else None)
 if trace is not None:
  events=[e for e in trace if e['status']=='NORMAL'];result['execution_fraction']=sum(e['pair'] in coherent for e in events)/len(events) if events else None
 return result
