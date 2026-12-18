"""Complete native CPU execution and incremental global covering fitting for S+."""
import ctypes as c
import hashlib,random,subprocess,tempfile
from functools import lru_cache
from pathlib import Path
from .agent_s_kernels import Trace,model_buffers
I=c.POINTER(c.c_int);U=c.POINTER(c.c_uint32);D=c.POINTER(c.c_double)
def flat(rows):return (c.c_double*sum(map(len,rows)))(*(v for row in rows for v in row))
@lru_cache(maxsize=1)
def library():
 source=Path(__file__).resolve().parents[1]/'native/evaluate_agent_s_plus.cpp'
 digest=hashlib.sha256(b''.join(source.with_name(p).read_bytes() for p in ['evaluate_agent_s_plus.cpp','evaluate_agent_s.cpp','evaluate_agent_z.cpp','agent_s_learning.hpp','agent_s_grid_2d.hpp'])).hexdigest()[:24]
 cache=Path.home()/'.cache/static-agent-training';cache.mkdir(parents=True,exist_ok=True);target=cache/f'agent-s-plus-{digest}.so'
 if not target.exists():
  with tempfile.TemporaryDirectory(dir=cache) as tmp:
   out=Path(tmp)/target.name
   try:subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(source),'-o',str(out)],check=True,capture_output=True,text=True)
   except subprocess.CalledProcessError as e:raise RuntimeError('Native S+ compilation failed: '+e.stderr) from e
   out.replace(target)
 lib=c.CDLL(str(target))
 lib.sp_evaluate.argtypes=[c.c_int]*10+[I]*3+[U]+[I]*2+[U]+[D]*4+[c.c_double,c.c_int,c.c_int,I,I,D,I,I,D,D,I,c.POINTER(Trace)];lib.sp_evaluate.restype=c.c_int
 lib.sp_prediction_stats.argtypes=[D,I];lib.sp_prediction_stats.restype=None
 lib.sp_cover_fit.argtypes=[c.c_int]*4+[D,I,I,D,I];lib.sp_cover_fit.restype=c.c_int
 return lib

def fit_cover(model,logits,observations,*,objective='positive-support'):
 if objective not in ('positive-support','nll'):raise ValueError('Invalid covering objective')
 if model.evidence_count and model.cover_objective!=objective:raise ValueError('Reset the covering before changing its evidence objective')
 # Diagnostic path: consumes internal predictive logits and NEW observations only.
 if model.evidence_count+len(observations)>=2**31:raise ValueError('Covering evidence count would overflow')
 if len(logits)!=len(observations) or any(len(r)!=model.width for r in logits):raise ValueError('Invalid evidence batch')
 import math
 if any(not math.isfinite(v) for row in logits for v in row) or any(type(v)is not int or not 0<=v<2**model.width for v in observations):raise ValueError('Invalid empirical evidence')
 permutation=(c.c_int*model.width)(*model.permutation);evidence=flat(model.evidence);count=c.c_int(model.evidence_count);obs=(c.c_int*len(observations))(*observations);values=flat(logits)
 rc=library().sp_cover_fit(model.width,model.regions,len(observations),int(objective=='positive-support'),values,obs,permutation,evidence,c.byref(count))
 if rc:raise RuntimeError('Native covering fit failed')
 data=model.to_data();data.update(permutation=list(permutation),evidence=[list(evidence[j:j+model.width]) for j in range(0,model.width**2,model.width)],evidence_count=count.value,adaptation='global' if count.value>model.evidence_count else model.adaptation,cover_objective=objective)
 # Materialize the same global column permutation across every input/output row.
 data['embedding']=[[row[0]]+[row[j+1] for j in permutation] for row in model.base.embedding]
 data['expectations']=[[row[j] for j in permutation] for row in model.base.expectations]
 from .agent_s_plus import AgentSPlus
 return AgentSPlus.from_data(data)

def evaluate_native(model,tasks,*,seed,learning,rate,round_limit,trace,environment_permutation,environment='original',native_library=None,chains_per_region=1):
 from .agent_s import trace_dict
 if type(chains_per_region) is not int or not 1<=chains_per_region<=16//model.regions:
  raise ValueError('Expected a positive capacity with at most 16 total chain slots')
 slots=model.regions*chains_per_region
 if max(len(tasks)*round_limit*slots+model.evidence_count,
        model.base.reduction_budget*slots*(round_limit+1))>=2**31:
  raise ValueError('Native evaluation counters would overflow')
 lib=library() if native_library is None else native_library
 base=model.base;nodes,ast,roots,pairs,states=model_buffers(base);n=len(base.ids);terms=len(base.term_ids);width=base.width
 t=(c.c_int*(len(tasks)*2))(*(v for task in tasks for v in task));world=base.world()
 if environment in ('lights-out-2x2','lights-out'):
  from .agent_z_environment import LightsOut
  world=LightsOut(environment=environment)
 if environment=='grid-2d':
  from .grid_2d_environment import Grid2D
  world=Grid2D()
 moves=(c.c_int*9)(*(world.actions[a] for a in sorted(world.actions)));rng=(c.c_uint32*625)(*random.Random(seed).getstate()[1])
 emb=flat(model.embedding);out=flat(model.expectations);gates=flat(base.mode_logits);motor=flat(base.action_logits);old_emb=flat(base.embedding);old_out=flat(base.expectations)
 env=(c.c_int*width)(*environment_permutation);permutation=(c.c_int*width)(*model.permutation);evidence=flat(model.evidence);count=c.c_int(model.evidence_count);updates=c.c_int(0);stats=(c.c_int*13)();records=(Trace*(len(tasks)*round_limit*slots))() if trace else None
 mode={'off':0,'local-legacy':1,'global-legacy':2,'global':3,'local':4}[learning]
 configure=None
 if chains_per_region!=1:
  configure=lib.sp_set_chains_per_region
  configure.argtypes=[c.c_int]
  configure.restype=c.c_int
  previous=configure(chains_per_region)
 try:
  rc=lib.sp_evaluate(width,int(base.balanced_input),nodes,terms,n,base.regions,len(tasks),round_limit,base.reduction_budget,base.max_nodes,ast,roots,pairs,states,t,moves,rng,emb,out,gates,motor,rate if mode in (1,4) else 0,mode,(2 if environment=='grid-2d' else int(environment in ('lights-out-2x2','lights-out'))),env,permutation,evidence,c.byref(count),c.byref(updates),old_emb,old_out,stats,records)
 finally:
  if configure is not None:
   configure(previous)
 if rc:raise RuntimeError('Native Agent S+ evaluation failed')
 nll=c.c_double();covered=c.c_int();lib.sp_prediction_stats(c.byref(nll),c.byref(covered))
 names=('successes','rounds','emitted','actions','tested','correct','successful_actions','budget_failures','size_failures','unmapped_results','logical_beta_steps','pooled_arrivals','input_corrections');result=dict(zip(names,map(int,stats)));result.update(episodes=len(tasks),cover_updates=updates.value,evidence_count=count.value,prediction_nll_sum=nll.value,prediction_episodes=covered.value)
 data=model.to_data();data.update(embedding=[list(emb[j:j+width+1]) for j in range(0,n*(width+1),width+1)],expectations=[list(out[j:j+width]) for j in range(0,terms*width,width)],permutation=list(permutation),evidence=[list(evidence[j:j+width]) for j in range(0,width**2,width)],evidence_count=count.value,adaptation=('global' if mode in (2,3) else learning) if learning!='off' else model.adaptation,cover_objective=('positive-support' if mode==3 else 'nll') if mode in (2,3) else model.cover_objective);result['state']=data
 if trace:result['trace']=[trace_dict(base,dict((name,getattr(r,name)) for name,_ in Trace._fields_)) for r in records[:result['emitted']]]
 return result
