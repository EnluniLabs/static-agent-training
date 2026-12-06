"""Experimental native bank-local S+ coverings over an immutable S bridge."""
import ctypes as c,hashlib,subprocess,tempfile
from pathlib import Path
from functools import lru_cache
from .agent_s_bridge import AgentSBridge,identity
from .agent_s_plus import AgentSPlus
from .agent_s_bridge_kernels import evaluate_native,kernel,flat,I,D
from .agent_s_plus_environment import RewiredNumberLine
@lru_cache(maxsize=1)
def library():
 folder=Path(__file__).resolve().parents[1]/'native';source=folder/'evaluate_agent_s_plus_bank_bridge.cpp';names=['evaluate_agent_s_plus_bank_bridge.cpp','evaluate_agent_s_plus.cpp','evaluate_agent_s.cpp','evaluate_agent_z.cpp','agent_s_learning.hpp','agent_s_grid_2d.hpp'];digest=hashlib.sha256(b''.join((folder/n).read_bytes() for n in names)).hexdigest()[:24];cache=Path.home()/'.cache/static-agent-training';cache.mkdir(parents=True,exist_ok=True);target=cache/f'splus-bank-bridge-{digest}.so'
 if not target.exists():
  with tempfile.TemporaryDirectory(dir=cache) as tmp:
   out=Path(tmp)/target.name;r=subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(source),'-o',str(out)],capture_output=True,text=True)
   if r.returncode:raise RuntimeError(r.stderr)
   out.replace(target)
 lib=c.CDLL(str(target));lib.sb_evaluate.argtypes=kernel().argtypes;lib.sb_evaluate.restype=c.c_int;lib.sbc_setup.argtypes=[c.c_int,c.c_int,c.c_double];lib.sbc_bank.argtypes=[c.c_int,c.c_int,I,D,c.c_int,D,D,c.c_double];lib.sbc_stats.argtypes=[I,I,I];return lib

def create(bridge):return dict(schema_version='crt-splus-bank-bridge-v1',source=bridge.to_data(),covers=[AgentSPlus(p).to_data() for p in bridge.parents])
def evaluate(state,tasks,*,seed=0,clock='off',half_life=1000,local_half_lives=None,environment='original',trace=False):
 if clock not in ('off','permanent','global','local'):raise ValueError('Invalid evidence clock')
 if half_life<=0:raise ValueError('Positive half life required')
 source=AgentSBridge.from_data(state['source']);covers=[AgentSPlus.from_data(d) for d in state['covers']];n=len(covers);halves=local_half_lives or [half_life]*n
 if len(halves)!=n or any(v<=0 for v in halves):raise ValueError('Invalid local half lives')
 material=source.to_data()
 for p,m in zip(material['parents'],covers):p.update(embedding=m.embedding,expectations=m.expectations)
 from .agent_s import AgentS
 material['parent_ids']=[identity(AgentS.from_data(p)) for p in material['parents']];model=AgentSBridge.from_data(material);lib=library();lib.sbc_setup(n,{'off':-1,'permanent':0,'global':1,'local':2}[clock],half_life);keep=[];buffers=[]
 for m,h in zip(covers,halves):
  perm=(c.c_int*m.width)(*m.permutation);e=flat(m.evidence);i=flat(m.base.embedding);o=flat(m.base.expectations);keep.extend([perm,e,i,o]);buffers.append((perm,e));lib.sbc_bank(m.width,m.regions,perm,e,m.evidence_count,i,o,h)
 spec=RewiredNumberLine.create() if environment=='rewired' else environment if isinstance(environment,RewiredNumberLine) else None
 if spec is None and environment!='original':raise ValueError('Unsupported environment')
 result=evaluate_native(model,tuple(tasks),seed=seed,round_limit=64,trace=trace,learning='off',rate=0,environment='original',observation_map=spec.permutation if spec else None,native_library=lib,return_weights=True)
 counts=(c.c_int*n)();tested=(c.c_int*n)();updates=(c.c_int*n)();lib.sbc_stats(counts,tested,updates);new=[]
 for index,(m,(perm,e),count,emb,out) in enumerate(zip(covers,buffers,counts,result['bank_embeddings'],result['bank_expectations'])):
  d=m.to_data();d.update(permutation=list(perm),evidence=[list(e[j:j+m.width]) for j in range(0,m.width*m.width,m.width)],evidence_count=count,embedding=emb,expectations=out,adaptation='global' if clock!='off' and tested[index] else m.adaptation);new.append(d)
 result['state']=dict(schema_version=state['schema_version'],source=state['source'],covers=new);result['bank_tested']=list(tested);result['bank_cover_updates']=list(updates);return result
