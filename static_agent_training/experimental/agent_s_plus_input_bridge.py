"""Bridge-only input coordinate learning from frozen specialists' tested expectations."""
import ctypes as c
import hashlib,math,subprocess,tempfile
from functools import lru_cache
from pathlib import Path
from .agent_s_bridge import AgentSBridge
from .agent_s_bridge_kernels import evaluate_native,kernel,flat,I,D

SCHEMA='crt-splus-input-bridge-v1'
def create(model):
 return dict(schema_version=SCHEMA,source=model.to_data(),permutation=list(range(model.width)),evidence=[[0.]*model.width for _ in range(model.width)],evidence_count=0)
def validate(state):
 if state.get('schema_version')!=SCHEMA:raise ValueError('Expected S+ input bridge')
 model=AgentSBridge.from_data(state['source']);w=model.width
 if sorted(state['permutation'])!=list(range(w)) or len(state['evidence'])!=w or any(len(row)!=w or any(not math.isfinite(v) or v<0 for v in row) for row in state['evidence']) or type(state['evidence_count'])is not int or not 0<=state['evidence_count']<2**31:raise ValueError('Invalid bridge input covering')
 if any(i%model.regions!=j%model.regions for j,i in enumerate(state['permutation'])):raise ValueError('Bridge covering must preserve sensory regions')
 return model
def materialize(state):
 model=validate(state);data=model.to_data();p=state['permutation'];data['controller']['embedding']=[[row[0]]+[row[j+1] for j in p] for row in model.embedding];return AgentSBridge.from_data(data)
@lru_cache(maxsize=1)
def library():
 folder=Path(__file__).resolve().parents[1]/'native';names=['evaluate_agent_s_plus_input_bridge.cpp','agent_s_plus_input_cover.hpp','evaluate_agent_s_bridge.cpp','evaluate_agent_s_plus.cpp','evaluate_agent_s.cpp','evaluate_agent_z.cpp','agent_s_learning.hpp','agent_s_grid_2d.hpp'];digest=hashlib.sha256(b''.join((folder/n).read_bytes() for n in names)).hexdigest()[:24];cache=Path.home()/'.cache/static-agent-training';cache.mkdir(parents=True,exist_ok=True);target=cache/f'splus-input-bridge-{digest}.so'
 if not target.exists():
  with tempfile.TemporaryDirectory(dir=cache) as d:
   out=Path(d)/target.name;r=subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(folder/names[0]),'-o',str(out)],capture_output=True,text=True)
   if r.returncode:raise RuntimeError(r.stderr)
   out.replace(target)
 lib=c.CDLL(str(target));lib.sb_evaluate.argtypes=kernel().argtypes;lib.sb_evaluate.restype=c.c_int;lib.sbi_setup.argtypes=[c.c_int,I,D,c.c_int,D,c.c_double,c.c_int];lib.sbi_stats.argtypes=[I,I,I];return lib

def evaluate(state,tasks,*,seed=0,learning=True,feedback_half_life=10000.,round_limit=64,trace=False):
 model=validate(state)
 if not math.isfinite(feedback_half_life) or feedback_half_life<=0:raise ValueError('Positive finite feedback half life required')
 tasks=tuple(tasks)
 from .agent_s import validate_evaluation
 validate_evaluation(model.core,tasks,'off',0.,round_limit)
 lib=library();w=model.width;permutation=(c.c_int*w)(*state['permutation']);evidence=flat(state['evidence']);original=flat(model.embedding)
 lib.sbi_setup(w,permutation,evidence,state['evidence_count'],original,feedback_half_life,int(learning))
 result=evaluate_native(model,tasks,seed=seed,round_limit=round_limit,trace=trace,learning='off',rate=0.,return_weights=True,native_library=lib)
 count=c.c_int();tested=c.c_int();updates=c.c_int();lib.sbi_stats(c.byref(count),c.byref(tested),c.byref(updates))
 for m,e,o in zip(model.parents,result['bank_embeddings'],result['bank_expectations']):
  if e!=m.embedding or o!=m.expectations:raise AssertionError('Frozen specialist was modified')
 result.update(state=dict(schema_version=SCHEMA,source=state['source'],permutation=list(permutation),evidence=[list(evidence[i:i+w]) for i in range(0,w*w,w)],evidence_count=count.value),bridge_tested=tested.value,cover_updates=updates.value)
 return result
