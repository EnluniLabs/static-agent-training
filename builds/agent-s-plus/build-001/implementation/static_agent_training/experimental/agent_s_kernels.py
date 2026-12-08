"""Complete native CPU beta reduction and Agent S lifetime execution."""
import ctypes as c
import hashlib,random,subprocess,tempfile
from functools import lru_cache
from pathlib import Path

class Trace(c.Structure):
 _fields_=[(k,c.c_int) for k in ('episode','round','region','pair','result','next','status','signal','observation','mismatches','position','actions','mode','beta','budget_before','budget_after','pooled_chains')]

@lru_cache(maxsize=1)
def library():
 source=Path(__file__).resolve().parents[1]/'native/evaluate_agent_s.cpp'
 digest=hashlib.sha256(source.read_bytes()+source.with_name('evaluate_agent_z.cpp').read_bytes()+source.with_name('agent_s_learning.hpp').read_bytes()).hexdigest()[:24]
 cache=Path.home()/'.cache/static-agent-training';cache.mkdir(parents=True,exist_ok=True);target=cache/f'agent-s-{digest}.so'
 if not target.exists():
  with tempfile.TemporaryDirectory(dir=cache) as tmp:
   out=Path(tmp)/target.name
   try:subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(source),'-o',str(out)],check=True,capture_output=True,text=True)
   except subprocess.CalledProcessError as e:raise RuntimeError('Agent S native build failed: '+e.stderr) from e
   out.replace(target)
 lib=c.CDLL(str(target));i=c.POINTER(c.c_int);u=c.POINTER(c.c_uint32);v=c.POINTER(c.c_double)
 lib.s_prepare.argtypes=[c.c_int]*3+[i]*3+[u]+[c.c_int]*2+[i]*4;lib.s_prepare.restype=c.c_int
 lib.s_evaluate.argtypes=[c.c_int]*10+[i]*3+[u]+[i]*2+[u]+[v]*4+[c.c_double,c.c_double,c.c_int,i,c.POINTER(Trace)];lib.s_evaluate.restype=c.c_int
 return lib

@lru_cache(maxsize=128)
def buffers(term_values,pair_terms,reduction_seed,pair_ids):
 # Postorder immutable AST serialization. Canonical terms may share subtrees.
 nodes=[];index={}
 def visit(t):
  if t in index:return index[t]
  tag=t[0]
  row=(0,t[1],-1,-1) if tag=='var' else (1,0,visit(t[1]),-1) if tag=='abs' else (2,0,visit(t[1]),visit(t[2]))
  j=len(nodes);nodes.append(row);index[t]=j;return j
 roots=[visit(t) for t in term_values]
 ast=(c.c_int*(4*len(nodes)))(*(v for row in nodes for v in row))
 root_buffer=(c.c_int*len(roots))(*roots)
 pair_buffer=(c.c_int*(2*len(pair_terms)))(*(v for row in pair_terms for v in row))
 states=(c.c_uint32*(625*len(pair_ids)))(*(v for q in pair_ids for v in random.Random(f'agent-s:{reduction_seed}:{q}').getstate()[1]))
 return len(nodes),ast,root_buffer,pair_buffer,states

def model_buffers(m):return buffers(tuple(m.terms.values()),m.pair_terms,m.reduction_seed,m.ids)

class NativeS:
 def prepare(self,model):
  count,ast,roots,pairs,states=model_buffers(model);n=len(model.ids)
  arrays=[(c.c_int*n)() for _ in range(4)]
  rc=library().s_prepare(count,len(model.term_ids),n,ast,roots,pairs,states,model.reduction_budget,model.max_nodes,*arrays)
  if rc:raise RuntimeError('Native Agent S reduction preparation failed')
  return dict(zip(('result','next','status','cost'),[list(a) for a in arrays]))
 def evaluate(self,model,tasks,*,seed,learning='off',rate=.05,round_limit=64,trace=False,return_weights=False):
  from .agent_s import validate_evaluation,trace_dict
  tasks=validate_evaluation(model,tasks,learning,rate,round_limit)
  count,ast,roots,pairs,states=model_buffers(model);n=len(model.ids);terms=len(model.term_ids)
  task_buffer=(c.c_int*(2*len(tasks)))(*(v for t in tasks for v in t));world=model.world();actions=world.actions
  moves=(c.c_int*9)(*(actions[a] for a in sorted(actions)));rng=(c.c_uint32*625)(*random.Random(seed).getstate()[1])
  def flat(rows):return (c.c_double*sum(map(len,rows)))(*(v for row in rows for v in row))
  emb=flat(model.embedding);out=flat(model.expectations);mode=flat(model.mode_logits);motor=flat(model.action_logits)
  stats=(c.c_int*13)();records=(Trace*(len(tasks)*round_limit*model.regions))() if trace else None
  rc=library().s_evaluate(model.width,int(model.balanced_input),count,terms,n,model.regions,len(tasks),round_limit,model.reduction_budget,model.max_nodes,ast,roots,pairs,states,task_buffer,moves,rng,emb,out,mode,motor,rate if learning in ('empirical','input','input-evidence') else 0,rate if learning=='empirical' else 0,int(learning=='input-evidence'),stats,records)
  if rc:raise RuntimeError('Native Agent S lifetime evaluation failed')
  names=('successes','rounds','emitted','actions','tested','correct','successful_actions','budget_failures','size_failures','unmapped_results','logical_beta_steps','pooled_arrivals','input_corrections')
  result=dict(zip(names,map(int,stats)));result['episodes']=len(tasks)
  if trace:result['trace']=[trace_dict(model,dict((name,getattr(r,name)) for name,_ in Trace._fields_)) for r in records[:result['emitted']]]
  if return_weights:
   result['expectations']=[list(out[j:j+model.width]) for j in range(0,terms*model.width,model.width)]
   result['embedding']=[list(emb[j:j+model.width+1]) for j in range(0,n*(model.width+1),model.width+1)]
  return result
