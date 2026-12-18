"""S+ bridge with empirical expectations or internal activations; no direct motor output."""
import ctypes as c,hashlib,subprocess,tempfile,math
from functools import lru_cache
from pathlib import Path
from .agent_s import AgentS,validate_evaluation
from .agent_s_bridge import AgentSBridge,identity
from .agent_s_bridge_kernels import evaluate_native,kernel,flat,I,D
from .agent_s_plus_learning_bridge import create as package_create

class AgentSExpectationBridge(AgentSBridge):
 schema='crt-agent-s-expectation-bridge-v1'
 def __init__(self,*args,expectation_logits,emission_logits,**kwargs):
  super().__init__(*args,**kwargs)
  d=self.core.to_data();d.update(expectations=expectation_logits,mode_logits=emission_logits);self.core=AgentS.from_data(d);self.embedding=self.core.embedding
 def to_data(self):
  d=super().to_data();d.update(expectation_logits=[r[:] for r in self.core.expectations],emission_logits=[r[:] for r in self.core.mode_logits]);return d
 @classmethod
 def from_data(cls,data,*,kernels=None):
  if data.get('schema_version')!=cls.schema:raise ValueError('Expected expectation-capable bridge')
  core=dict(data['controller']);
  if core['regions']!=data['regions']:raise ValueError('Bridge region metadata mismatch')
  core.pop('width');core.pop('balanced_input')
  m=cls([AgentS.from_data(p) for p in data['parents']],target_logits=data['target_logits'],expectation_logits=data['expectation_logits'],emission_logits=data['emission_logits'],**core)
  if list(m.parent_ids)!=data['parent_ids']:raise ValueError('Specialist identity mismatch')
  return m

def build(*args,parents,parent=None,**kwargs):
 from .agent_s_bridge_experiment import build as base_build
 # Positional args are seeds, budgets, RNG, configuration.
 rng,config=args[2:4];plain,stops=base_build(*args,parents=parents,parent=parent,**kwargs);mutate=kwargs.get('mutate_weights',True)
 def row(term,kind,n):
  old=getattr(parent.core,kind)[parent.output_index[term]] if parent is not None and term in parent.output_index else None
  return [(v+rng.gauss(0,config.mutation.weight_stddev) if mutate else v) for v in old] if old is not None else [rng.gauss(0,.5) for _ in range(n)]
 d=plain.to_data();d.update(schema_version=AgentSExpectationBridge.schema,expectation_logits=[row(t,'expectations',plain.width) for t in plain.term_ids],emission_logits=[row(t,'mode_logits',1) for t in plain.term_ids]);return AgentSExpectationBridge.from_data(d),stops

SCHEMA='crt-splus-expectation-bridge-state-v1'
def create(model):
 if not isinstance(model,AgentSExpectationBridge):raise ValueError('Expectation-capable bridge required')
 d=package_create(model);d['schema_version']=SCHEMA;return d
def validate(state):
 if state.get('schema_version')!=SCHEMA:raise ValueError('Expected expectation bridge lifetime state')
 m=AgentSExpectationBridge.from_data(state['source']);p=state['permutation'];w=m.width
 if sorted(p)!=list(range(w)) or len(state['evidence'])!=w or any(len(row)!=w or any(not math.isfinite(v) or v<0 for v in row) for row in state['evidence']) or type(state['evidence_count'])is not int or not 0<=state['evidence_count']<2**31:raise ValueError('Invalid covering')
 if any(i%m.regions!=j%m.regions for j,i in enumerate(p)):raise ValueError('Covering must preserve bridge sensory regions')
 from .agent_s_plus import AgentSPlus
 covers=[AgentSPlus.from_data(c) for c in state['bank_covers']]
 if len(covers)!=len(m.parents) or any(c.base.to_data()!=parent.to_data() for c,parent in zip(covers,m.parents)):raise ValueError('Specialist covering source mismatch')
 return m,covers
def materialize(state):
 m,covers=validate(state);d=m.to_data();p=state['permutation'];d['controller']['embedding']=[[r[0]]+[r[j+1] for j in p] for r in m.embedding];d['expectation_logits']=[[r[j] for j in p] for r in m.core.expectations]
 for parent,cover in zip(d['parents'],covers):parent.update(embedding=cover.embedding,expectations=cover.expectations)
 d['parent_ids']=[identity(AgentS.from_data(p)) for p in d['parents']];return AgentSExpectationBridge.from_data(d)
@lru_cache(maxsize=1)
def library():
 folder=Path(__file__).resolve().parents[1]/'native';names=['evaluate_agent_s_expectation_bridge.cpp','evaluate_agent_s_plus.cpp','evaluate_agent_s.cpp','evaluate_agent_z.cpp','agent_s_learning.hpp','agent_s_grid_2d.hpp'];digest=hashlib.sha256(b''.join((folder/n).read_bytes() for n in names)).hexdigest()[:24];cache=Path.home()/'.cache/static-agent-training';cache.mkdir(parents=True,exist_ok=True);target=cache/f's-expectation-bridge-{digest}.so'
 if not target.exists():
  with tempfile.TemporaryDirectory(dir=cache) as tmp:
   out=Path(tmp)/target.name;r=subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(folder/names[0]),'-o',str(out)],capture_output=True,text=True)
   if r.returncode:raise RuntimeError(r.stderr)
   out.replace(target)
 lib=c.CDLL(str(target));lib.sb_evaluate.argtypes=kernel().argtypes;lib.sb_evaluate.restype=c.c_int;lib.seb_setup.argtypes=[c.c_int,I,D,c.c_int,D,D,c.c_double,c.c_int];lib.seb_stats.argtypes=[I,I,I,I];lib.sbl_support.argtypes=[c.c_int,D,D];lib.sbc_setup.argtypes=[c.c_int,c.c_int,c.c_double];lib.sbc_bank.argtypes=[c.c_int,c.c_int,I,D,c.c_int,D,D,c.c_double];lib.sbc_stats.argtypes=[I,I,I];return lib

def evaluate(state,tasks,*,seed=0,learning=True,specialist_learning=False,feedback_half_life=10000.,round_limit=64,trace=False,environment='original'):
 from .agent_s_plus_environment import RewiredNumberLine
 spec=RewiredNumberLine.create() if environment=='rewired-number-line' else environment if isinstance(environment,RewiredNumberLine) else None
 if spec is None and environment!='original':raise ValueError('Choose original or rewired number line')
 m,covers=validate(state);execution=materialize(state);tasks=tuple(tasks);validate_evaluation(m.core,tasks,'off',0.,round_limit)
 if not math.isfinite(feedback_half_life) or feedback_half_life<=0:raise ValueError('Positive finite half life required')
 lib=library();w=m.width;p=(c.c_int*w)(*state['permutation']);e=flat(state['evidence']);source_input=flat(m.embedding);source_output=flat(m.core.expectations);lib.seb_setup(w,p,e,state['evidence_count'],source_input,source_output,feedback_half_life,int(learning))
 n=len(covers);lib.sbc_setup(n,2 if specialist_learning else -1,feedback_half_life);keep=[];buffers=[]
 for cover in covers:
  perm=(c.c_int*w)(*cover.permutation);ev=flat(cover.evidence);inputs=flat(cover.base.embedding);outputs=flat(cover.base.expectations);keep.extend([perm,ev,inputs,outputs]);buffers.append((perm,ev));lib.sbc_bank(w,cover.regions,perm,ev,cover.evidence_count,inputs,outputs,feedback_half_life)
 r=evaluate_native(execution,tasks,seed=seed,round_limit=round_limit,trace=trace,learning='off',rate=0.,return_weights=True,native_library=lib,observation_map=spec.permutation if spec else None);count=c.c_int();tested=c.c_int();correct=c.c_int();updates=c.c_int();lib.seb_stats(c.byref(count),c.byref(tested),c.byref(correct),c.byref(updates))
 bc=(c.c_int*n)();bt=(c.c_int*n)();bu=(c.c_int*n)();lib.sbc_stats(bc,bt,bu);new=[]
 for i,(cover,(perm,ev)) in enumerate(zip(covers,buffers)):
  d=cover.to_data();d.update(permutation=list(perm),evidence=[list(ev[j:j+w]) for j in range(0,w*w,w)],evidence_count=bc[i],embedding=r['bank_embeddings'][i],expectations=r['bank_expectations'][i],adaptation='global' if specialist_learning and bt[i] else cover.adaptation);new.append(d)
  if not specialist_learning and d!=cover.to_data():raise AssertionError('Frozen specialist changed')
 r.update(bridge_tested=tested.value,bridge_correct=correct.value,bridge_expectation_emissions=tested.value,bridge_activation_emissions=r['internal_emissions'],cover_updates=updates.value,state=dict(schema_version=SCHEMA,source=state['source'],permutation=list(p),evidence=[list(e[j:j+w]) for j in range(0,w*w,w)],evidence_count=count.value,bank_covers=new),bank_tested=list(bt),bank_cover_updates=list(bu))
 if trace:
  for event in r['trace']:
   if event['bank']<0:event['kind']='bridge';event['mode']='activation' if event['target'] is not None else 'expectation' if event['signal'] is not None else None
 return r
