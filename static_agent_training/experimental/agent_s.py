"""Agent S: pair input embeddings; beta-derived result-term output mappings."""
from functools import cached_property
from math import isfinite
from types import MappingProxyType
from ..initialize import term_id,is_closed
from ..repertoire import freeze
from .agent_z import Structure
from .agent_z_environment import NumberLine,NeighborNumberLine,BalancedNeighborNumberLine

STATUS=('NORMAL','BUDGET','SIZE','UNMAPPED')

class AgentS:
 schema='crt-agent-s-result-term-v1'
 def __init__(self,pairs,embedding,expectations,action_logits,mode_logits,*,terms=None,regions=2,width=24,balanced_input=True,reduction_budget=64,max_nodes=256,reduction_seed=0,kernels=None,action_count=9):
  self.pairs=Structure(pairs,{}).pairs;self.ids=tuple(self.pairs);self.index={q:i for i,q in enumerate(self.ids)}
  if terms is None:terms={term_id(t):t for pair in self.pairs.values() for t in pair}
  terms={q:freeze(t) for q,t in terms.items()}
  if not terms or any(term_id(t)!=q or not is_closed(t) for q,t in terms.items()):raise ValueError('Invalid canonical result terms')
  self.terms=MappingProxyType(dict(sorted(terms.items())));self.term_ids=tuple(self.terms);self.output_index={q:i for i,q in enumerate(self.term_ids)}
  if any(term_id(t) not in self.output_index for pair in self.pairs.values() for t in pair):raise ValueError('Output term registry must contain every pair component')
  self.pair_terms=tuple(tuple(self.output_index[term_id(t)] for t in self.pairs[q]) for q in self.ids)
  if type(width)is not int or width not in (8,24,36,48,200,208,312,400,600,784,864,1200,3456,6144,9600,10368) or type(regions)is not int or not 1<=regions<=min(64 if width in (6144,9600,10368) else 10 if width==864 else 8,width):raise ValueError('Invalid sensory interface')
  if type(balanced_input)is not bool or (balanced_input and width!=24):raise ValueError('Balanced input requires24 bits')
  if type(reduction_budget)is not int or not 0<=reduction_budget<=100000 or type(max_nodes)is not int or not 1<=max_nodes<=4096 or type(reduction_seed)is not int:raise ValueError('Invalid normalization budget')
  if action_count not in (6,9,12):raise ValueError('Unsupported action count')
  self.action_count=action_count
  self.width=width;self.regions=regions;self.balanced_input=balanced_input;self.reduction_budget=reduction_budget;self.max_nodes=max_nodes;self.reduction_seed=reduction_seed
  for name,rows,count,columns in [('embedding',embedding,len(self.ids),width+1),('expectations',expectations,len(terms),width),('action_logits',action_logits,len(terms),action_count),('mode_logits',mode_logits,len(terms),1)]:
   setattr(self,name,self._table(name,rows,count,columns))
  from .agent_s_kernels import NativeS
  if kernels is not None and not isinstance(kernels,NativeS):raise ValueError('Agent S requires native CPU kernels')
  self.kernels=kernels if kernels is not None else NativeS()
 @staticmethod
 def _table(name,rows,count,columns):
  if len(rows)!=count or any(len(row)!=columns or not all(isfinite(v) for v in row) for row in rows):raise ValueError('Invalid '+name)
  return [list(row) for row in rows]
 @cached_property
 def plan(self):
  return self.kernels.prepare(self)
 @cached_property
 def structure(self):
  edges={q:self.ids[t] for q,t in zip(self.ids,self.plan['next']) if t>=0}
  return Structure(self.pairs,edges)
 def world(self):return (BalancedNeighborNumberLine if self.balanced_input else NeighborNumberLine if self.width==24 else NumberLine)()
 def to_data(self):
  return dict(**self._metadata(),embedding=[r[:] for r in self.embedding],expectations=[r[:] for r in self.expectations],action_logits=[r[:] for r in self.action_logits],mode_logits=[r[:] for r in self.mode_logits])
 def _metadata(self):
  return dict(schema_version=self.schema,pairs=dict(self.pairs),terms=dict(self.terms),regions=self.regions,width=self.width,balanced_input=self.balanced_input,reduction_budget=self.reduction_budget,max_nodes=self.max_nodes,reduction_seed=self.reduction_seed,**({'action_count':self.action_count} if self.action_count!=9 else {}))
 @classmethod
 def from_data(cls,data,*,kernels=None):
  if data.get('schema_version')!=cls.schema or 'continuation' in data or 'successors' in data:raise ValueError('Expected Agent S schema without continuation/successor tables')
  return cls(**{k:data[k] for k in ['pairs','terms','embedding','expectations','action_logits','mode_logits','regions','width','balanced_input','reduction_budget','max_nodes','reduction_seed']},kernels=kernels,action_count=data.get('action_count',9))

def validate_evaluation(model,tasks,learning,rate,round_limit):
 if model.action_count!=9:raise ValueError('Twelve-action models require the light-grid GPU evaluator')
 if learning not in ('off','empirical','input','input-evidence'):raise ValueError('Agent S supports off, empirical input/output, or input-only learning')
 if not isfinite(rate) or rate<0 or type(round_limit)is not int or not 0<=round_limit<=2**31-1:raise ValueError('Invalid learning/round budget')
 tasks=tuple(tasks)
 if any(len(t)!=2 or any(type(v)is not int or not -20<=v<=20 for v in t) for t in tasks):raise ValueError('Expected -20..20 number-line tasks')
 if max(model.reduction_budget*model.regions*(round_limit+1),len(tasks)*round_limit*model.regions,len(model.ids)*(model.width+1),len(model.term_ids)*model.width,len(tasks)*2)>2**31-1:raise ValueError('Native index range exceeded')
 return tasks

def trace_dict(model,r):
 return dict(episode=r['episode'],round=r['round'],region=r['region'],pair=model.ids[r['pair']],result=model.term_ids[r['result']] if r['result']>=0 else None,next_pair=model.ids[r['next']] if r['next']>=0 else None,status=STATUS[r['status']],signal=f"{r['signal']:0{model.width//4}x}" if r['signal']>=0 else None,observation=f"{r['observation']:0{model.width//4}x}" if r['observation']>=0 else None,mismatches=r['mismatches'] if r['mismatches']>=0 else None,position=r['position'],actions=r['actions'],mode='action' if r['mode']==1 else 'expectation' if r['mode']==0 else None,beta_steps=r['beta'],budget_before=r['budget_before'],budget_after=r['budget_after'],pooled_chains=r['pooled_chains'])

def evaluate(model,tasks,*,seed=0,learning='off',rate=.05,round_limit=64,trace=False,return_weights=False):
 tasks=validate_evaluation(model,tasks,learning,rate,round_limit)
 return model.kernels.evaluate(model,tasks,seed=seed,learning=learning,rate=rate,round_limit=round_limit,trace=trace,return_weights=return_weights)
