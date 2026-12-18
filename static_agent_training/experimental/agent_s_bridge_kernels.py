"""Native-only complete lifetimes for S bridges and frozen S banks."""
import ctypes as c
import hashlib,random,subprocess,tempfile
from functools import lru_cache
from pathlib import Path
from .agent_s_kernels import model_buffers

I=c.POINTER(c.c_int);U=c.POINTER(c.c_uint32);D=c.POINTER(c.c_double)
class Bank(c.Structure):
 _fields_=[(k,c.c_int) for k in ('nodes','terms','pairs','regions','budget','max_nodes')]+[(k,I) for k in ('ast','roots','pair_terms')]+[('reduction_states',U)]+[(k,D) for k in ('embedding','expectations','gates','motor')]
class Trace(c.Structure):
 _fields_=[(k,c.c_int) for k in ('episode','round','bank','region','pair','result','next','status','signal','mode','target','beta','before','after','pooled','position','actions','observation','mismatches')]
@lru_cache(maxsize=1)
def kernel():
 source=Path(__file__).resolve().parents[1]/'native/evaluate_agent_s_bridge.cpp'
 digest=hashlib.sha256(b''.join(source.with_name(n).read_bytes() for n in ['evaluate_agent_s_bridge.cpp','evaluate_agent_s.cpp','evaluate_agent_z.cpp','agent_s_learning.hpp','agent_s_grid_2d.hpp'])).hexdigest()[:24]
 cache=Path.home()/'.cache/static-agent-training';cache.mkdir(parents=True,exist_ok=True);target=cache/f'agent-s-bridge-{digest}.so'
 if not target.exists():
  with tempfile.TemporaryDirectory(dir=cache) as d:
   out=Path(d)/target.name
   try:subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(source),'-o',str(out)],check=True,capture_output=True,text=True)
   except subprocess.CalledProcessError as e:raise RuntimeError(e.stderr) from e
   out.replace(target)
 lib=c.CDLL(str(target));call=lib.sb_evaluate
 call.argtypes=[c.c_int]*3+[c.POINTER(Bank)]*2+[c.c_int]*2+[I]*2+[U,D,c.c_int,c.c_double,c.c_double,c.c_int,I,I,c.POINTER(Trace)];call.restype=c.c_int
 return call

def flat(rows):return (c.c_double*sum(map(len,rows)))(*(v for row in rows for v in row))
def evaluate_native(model,tasks,*,seed,round_limit,trace,learning='off',rate=.05,return_weights=False,environment='original',observation_map=None,native_library=None):
 keep=[];weight_buffers=[]
 def bank(m):
  count,ast,roots,pairs,states=model_buffers(m)
  if native_library is not None and hasattr(m,'successor_indices'):
   pairs=(c.c_int*len(pairs))(*pairs);links=(c.c_int*len(m.ids))(*m.successor_indices);keep.append(links);native_library.j_links(pairs,links)
  e=flat(m.embedding);o=flat(m.expectations);g=flat(m.mode_logits);a=flat(m.action_logits);keep.extend([ast,roots,pairs,states,e,o,g,a]);weight_buffers.append((e,o))
  return Bank(count,len(m.term_ids),len(m.ids),m.regions,m.reduction_budget,m.max_nodes,ast,roots,pairs,states,e,o,g,a)
 parents=(Bank*len(model.parents))(*(bank(p) for p in model.parents));controller=bank(model.core)
 if len(tasks)*round_limit*(8+model.regions)>2**31-1:raise ValueError('Trace budget overflow')
 t=(c.c_int*(2*len(tasks)))(*(v for task in tasks for v in task));world=model.world()
 if environment=='lights-out-2x2':
  from .agent_z_environment import LightsOut
  world=LightsOut(environment=environment)
 if environment=='grid-2d':
  from .grid_2d_environment import Grid2D
  world=Grid2D()
 moves=(c.c_int*9)(*(world.actions[k] for k in sorted(world.actions)));rng=(c.c_uint32*625)(*random.Random(seed).getstate()[1]);routes=flat(model.target_logits);stats=(c.c_int*14)();records=(Trace*(len(tasks)*round_limit*(8+model.regions)))() if trace else None
 mapping=(c.c_int*model.width)(*observation_map) if observation_map is not None else None
 rc=(kernel() if native_library is None else native_library.sb_evaluate)(model.width,int(model.balanced_input),len(parents),parents,c.byref(controller),len(tasks),round_limit,t,moves,rng,routes,(2 if environment=='grid-2d' else int(environment=='lights-out-2x2')),rate if learning in ('empirical','input','input-evidence') else 0,rate if learning=='empirical' else 0,int(learning=='input-evidence'),mapping,stats,records)
 if rc:raise RuntimeError('Native S bridge evaluation failed')
 names=('successes','rounds','actions','emitted','pooled_arrivals','logical_beta_steps','budget_failures','size_failures','unmapped_results','tested','correct','internal_emissions','input_corrections','correct_prediction_bits');result=dict(zip(names,map(int,stats)));result['episodes']=len(tasks)
 if trace:
  rows=[]
  for e in records[:result['emitted']]:
   m=model.core if e.bank<0 else model.parents[e.bank]
   rows.append(dict(episode=e.episode,round=e.round,kind='internal' if e.bank<0 else 'inherited',bank=e.bank,region=e.region,pair=m.ids[e.pair],result=m.term_ids[e.result] if e.result>=0 else None,next_pair=m.ids[e.next] if e.next>=0 else None,status=('NORMAL','BUDGET','SIZE','UNMAPPED')[e.status],signal=f'{e.signal:0{model.width//4}x}' if e.signal>=0 else None,mode='action' if e.mode==1 else 'expectation' if e.mode==0 else None,target=list(model.targets[e.target]) if e.target>=0 else None,beta_steps=e.beta,budget_before=e.before,budget_after=e.after,pooled_chains=e.pooled,position=e.position,actions=e.actions,observation=f'{e.observation:0{model.width//4}x}' if e.observation>=0 else None,mismatches=e.mismatches if e.mismatches>=0 else None))
  result['trace']=rows
 if return_weights:
  result['bank_embeddings']=[[list(e[j:j+model.width+1]) for j in range(0,len(e),model.width+1)] for e,o in weight_buffers[:-1]]
  result['bank_expectations']=[[list(o[j:j+model.width]) for j in range(0,len(o),model.width)] for e,o in weight_buffers[:-1]]
  e,o=weight_buffers[-1];result['embedding']=[list(e[j:j+model.width+1]) for j in range(0,len(e),model.width+1)]
 return result
