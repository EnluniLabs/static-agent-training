"""Independent lifetime coverings for an S+ bridge and all its specialist banks."""
import ctypes as c,hashlib,math,subprocess,tempfile
from functools import lru_cache
from pathlib import Path
from .agent_s import AgentS
from .agent_s_bridge import AgentSBridge,identity
from .agent_s_plus import AgentSPlus
from .agent_s_plus_input_bridge import create as input_create,validate as input_validate,materialize as input_materialize,SCHEMA as INPUT_SCHEMA
from .agent_s_bridge_kernels import evaluate_native,kernel,flat,I,D
SCHEMA='crt-splus-learning-bridge-v1'
def create(model):
 d=input_create(model)
 # Sources are already validated AgentS instances; do not decode/revalidate their ASTs.
 covers=[dict(schema_version=AgentSPlus.schema,source=p.to_data(),permutation=list(range(p.width)),evidence=[[0.]*p.width for _ in range(p.width)],evidence_count=0,embedding=[r[:] for r in p.embedding],expectations=[r[:] for r in p.expectations],adaptation='none',cover_objective='positive-support') for p in model.parents]
 d.update(schema_version=SCHEMA,bank_covers=covers,bridge_evidence_frame='canonical-v1');return d
def validate(state):
 if state.get('schema_version')!=SCHEMA:raise ValueError('Expected learning S+ package')
 model=input_validate(dict(state,schema_version=INPUT_SCHEMA));covers=[AgentSPlus.from_data(x) for x in state['bank_covers']]
 if len(covers)!=len(model.parents) or any(c.base.to_data()!=p.to_data() for c,p in zip(covers,model.parents)):raise ValueError('Specialist covering source mismatch')
 return model,covers
def materialize(state):
 model,covers=validate(state);d=input_materialize(dict(state,schema_version=INPUT_SCHEMA)).to_data()
 for parent,cover in zip(d['parents'],covers):parent.update(embedding=cover.embedding,expectations=cover.expectations)
 d['parent_ids']=[identity(AgentS.from_data(p)) for p in d['parents']];return AgentSBridge.from_data(d)
@lru_cache(maxsize=1)
def library():
 folder=Path(__file__).resolve().parents[1]/'native';names=['evaluate_agent_s_plus_learning_bridge.cpp','agent_s_plus_input_cover.hpp','evaluate_agent_s_plus_bank_bridge.cpp','evaluate_agent_s_bridge.cpp','evaluate_agent_s_plus.cpp','evaluate_agent_s.cpp','evaluate_agent_z.cpp','agent_s_learning.hpp','agent_s_grid_2d.hpp'];digest=hashlib.sha256(b''.join((folder/n).read_bytes() for n in names)).hexdigest()[:24];cache=Path.home()/'.cache/static-agent-training';cache.mkdir(parents=True,exist_ok=True);target=cache/f'splus-learning-bridge-{digest}.so'
 if not target.exists():
  with tempfile.TemporaryDirectory(dir=cache) as d:
   out=Path(d)/target.name;r=subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(folder/names[0]),'-o',str(out)],capture_output=True,text=True)
   if r.returncode:raise RuntimeError(r.stderr)
   out.replace(target)
 lib=c.CDLL(str(target));lib.sb_evaluate.argtypes=kernel().argtypes;lib.sb_evaluate.restype=c.c_int;lib.sbi_setup.argtypes=[c.c_int,I,D,c.c_int,D,c.c_double,c.c_int];lib.sbi_stats.argtypes=[I,I,I];lib.sbc_setup.argtypes=[c.c_int,c.c_int,c.c_double];lib.sbc_bank.argtypes=[c.c_int,c.c_int,I,D,c.c_int,D,D,c.c_double];lib.sbc_stats.argtypes=[I,I,I];lib.sbl_support.argtypes=[c.c_int,D,D];return lib

def evaluate(state,tasks,*,seed=0,bridge_learning=True,specialist_learning=True,feedback_half_life=10000.,round_limit=64,trace=False,environment="original"):
 source,covers=validate(state);model=materialize(state);tasks=tuple(tasks)
 if bridge_learning and state['evidence_count'] and state.get('bridge_evidence_frame')!='canonical-v1':raise ValueError('Legacy bridge evidence uses remapped coordinates; start a fresh covering before canonical bridge learning')
 from .agent_s_plus_environment import RewiredNumberLine
 spec=RewiredNumberLine.create() if environment=='rewired-number-line' else environment if isinstance(environment,RewiredNumberLine) else None
 if spec is None and environment!='original':raise ValueError('Choose original or rewired number line')
 if spec is not None and (model.width!=24 or not model.balanced_input or any(p.regions!=2 for p in model.parents)):raise ValueError('Rewired sensor requires the existing 24-bit two-region bank interface')
 if not math.isfinite(feedback_half_life) or feedback_half_life<=0:raise ValueError('Positive finite half life required')
 from .agent_s import validate_evaluation
 validate_evaluation(model.core,tasks,'off',0.,round_limit)
 lib=library();w=model.width;p=(c.c_int*w)(*state['permutation']);e=flat(state['evidence']);original=flat(source.embedding);lib.sbi_setup(w,p,e,state['evidence_count'],original,feedback_half_life,int(bridge_learning));n=len(covers);lib.sbc_setup(n,2 if specialist_learning else -1,feedback_half_life);keep=[];buffers=[]
 for cover in covers:
  perm=(c.c_int*w)(*cover.permutation);ev=flat(cover.evidence);inputs=flat(cover.base.embedding);outputs=flat(cover.base.expectations);keep.extend([perm,ev,inputs,outputs]);buffers.append((perm,ev));lib.sbc_bank(w,cover.regions,perm,ev,cover.evidence_count,inputs,outputs,feedback_half_life)
 result=evaluate_native(model,tasks,seed=seed,round_limit=round_limit,trace=trace,learning='off',rate=0.,return_weights=True,native_library=lib,observation_map=spec.permutation if spec else None)
 count=c.c_int();tested=c.c_int();updates=c.c_int();lib.sbi_stats(c.byref(count),c.byref(tested),c.byref(updates));bc=(c.c_int*n)();bt=(c.c_int*n)();bu=(c.c_int*n)();lib.sbc_stats(bc,bt,bu);new=[]
 for i,(cover,(perm,ev)) in enumerate(zip(covers,buffers)):
  d=cover.to_data();d.update(permutation=list(perm),evidence=[list(ev[j:j+w]) for j in range(0,w*w,w)],evidence_count=bc[i],embedding=result['bank_embeddings'][i],expectations=result['bank_expectations'][i],adaptation='global' if specialist_learning and bt[i] else cover.adaptation);new.append(d)
 result.update(state=dict(schema_version=SCHEMA,source=state['source'],permutation=list(p),evidence=[list(e[j:j+w]) for j in range(0,w*w,w)],evidence_count=count.value,bank_covers=new,**({'bridge_evidence_frame':state['bridge_evidence_frame']} if 'bridge_evidence_frame' in state else {'bridge_evidence_frame':'canonical-v1'} if not state['evidence_count'] else {})),bridge_tested=tested.value,cover_updates=updates.value,bank_tested=list(bt),bank_cover_updates=list(bu));return result
