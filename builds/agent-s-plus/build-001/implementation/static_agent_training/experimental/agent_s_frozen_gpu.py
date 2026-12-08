"""Experimental frozen 24-bit balanced-number-line batch. No training integration.
CPU native owns semantics/RNG/reduction. CUDA computes batched entry softmax only.
Each job has an explicit independent seed, matching one native reference call.
"""
import ctypes as c,hashlib,random,subprocess,time
from functools import lru_cache
from pathlib import Path
import numpy as np
from .agent_s_kernels import model_buffers,Trace
from .agent_s import trace_dict

I=c.POINTER(c.c_int);U=c.POINTER(c.c_uint32);D=c.POINTER(c.c_double)
class Model(c.Structure):
 _fields_=[(k,c.c_int) for k in ('nodes','terms','pairs','regions','budget','max_nodes')]+[(k,I) for k in ('ast','roots','pair_terms')]+[('reduction_states',U)]+[(k,D) for k in ('embedding','expectations','gates','motor')]
class Record(c.Structure):_fields_=[('job',c.c_int),('event',Trace)]
@lru_cache(None)
def library():
 folder=Path(__file__).resolve().parents[1]/'native';files=['agent_s_frozen_batch.cpp','evaluate_agent_s.cpp','evaluate_agent_z.cpp','agent_s_learning.hpp'];digest=hashlib.sha256(b''.join((folder/f).read_bytes() for f in files)).hexdigest()[:24];target=Path.home()/'.cache/static-agent-training'/('s-frozen-batch-'+digest+'.so');target.parent.mkdir(parents=True,exist_ok=True)
 if not target.exists():subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(folder/files[0]),'-o',str(target)],capture_output=True,check=True)
 lib=c.CDLL(str(target));lib.gb_create.argtypes=[c.c_int,c.POINTER(Model),c.c_int,I,I,I,U,c.c_int,c.c_int,c.c_int];lib.gb_create.restype=c.c_void_p
 lib.gb_requests.argtypes=[c.c_void_p,I];lib.gb_requests.restype=c.c_int;lib.gb_cpu.argtypes=[c.c_void_p,D];lib.gb_cpu.restype=c.c_int;lib.gb_advance.argtypes=[c.c_void_p,D];lib.gb_advance.restype=c.c_int;lib.gb_stats.argtypes=[c.c_void_p,I];lib.gb_trace.argtypes=[c.c_void_p,c.POINTER(Record)];lib.gb_trace.restype=c.c_int;lib.gb_destroy.argtypes=[c.c_void_p];lib.gb_losses.argtypes=[c.c_void_p,D];return lib

CUDA=r"""
extern "C" __global__ void entry(const double* weights,const int* counts,const int* regions,const int* query,int n,int stride,double* output){
 int k=blockDim.x*blockIdx.x+threadIdx.x;if(k>=n)return;int m=query[3*k],r=query[3*k+1],obs=query[3*k+2],qcount=counts[m],parts=regions[m];double peak=-1.7976931348623157e308;
 for(int q=0;q<qcount;++q){const double* row=weights+(m*stride+q)*25;double value=0.;for(int j=r;j<24;j+=parts)if((obs>>(23-j))&1)value+=row[j+1];value+=row[0];output[k*stride+q]=value;if(value>peak)peak=value;}
 double total=0.;for(int q=0;q<qcount;++q){double v=exp(output[k*stride+q]-peak);output[k*stride+q]=v;total+=v;}for(int q=0;q<qcount;++q)output[k*stride+q]/=total;
}
"""
class FrozenBatch:
 def __init__(self,models,*,backend='gpu'):
  if backend not in ('gpu','cpu'):raise ValueError('Choose gpu or cpu')
  self.models=list(models);self.backend=backend;self.keep=[];self.descriptors=[]
  if not self.models:raise ValueError('No models')
  self.maximum=max(len(m.ids) for m in self.models);weights=np.zeros((len(models),self.maximum,25),dtype=np.float64)
  for i,m in enumerate(models):
   if m.width!=24 or not m.balanced_input:raise ValueError('Prototype requires balanced 24-bit models')
   b=m.base if hasattr(m,'base') else m;nodes,ast,roots,pairs,states=model_buffers(b);arrays=[np.ascontiguousarray(x,dtype=np.float64) for x in [m.embedding,m.expectations,b.mode_logits,b.action_logits]];self.keep.extend([ast,roots,pairs,states,*arrays]);self.descriptors.append(Model(nodes,len(m.term_ids),len(m.ids),m.regions,m.reduction_budget,m.max_nodes,ast,roots,pairs,states,*(a.ctypes.data_as(D) for a in arrays)));weights[i,:len(m.ids)]=arrays[0]
  self.array=(Model*len(models))(*self.descriptors);self.lib=library()
  if backend=='gpu':
   import cupy as cp
   self.cp=cp;self.weights=cp.asarray(weights);self.counts=cp.asarray([len(m.ids) for m in models],dtype=cp.int32);self.regions=cp.asarray([m.regions for m in models],dtype=cp.int32);self.kernel=cp.RawKernel(CUDA,'entry',options=('--std=c++17','--fmad=false'));self.kernel.compile();cp.cuda.Stream.null.synchronize()
 def evaluate(self,jobs,*,round_limit=64,trace=False,check_probabilities=False,self_score=False):
  # Jobs: (model index, (start,goal), explicit seed).
  if not jobs or type(round_limit)is not int or round_limit<1:raise ValueError('Nonempty jobs and positive limit required')
  for i,(start,goal),seed in jobs:
   if type(i)is not int or not 0<=i<len(self.models) or any(type(v)is not int or not -20<=v<=20 for v in (start,goal)):raise ValueError('Invalid job')
  indices=np.asarray([x[0] for x in jobs],dtype=np.int32);tasks=np.asarray([x[1] for x in jobs],dtype=np.int32);seed_cache={};seed_indices=[]
  for job in jobs:
   key=(type(job[2]).__name__,str(job[2]))
   if key not in seed_cache:seed_cache[key]=(len(seed_cache),random.Random(job[2]).getstate()[1])
   seed_indices.append(seed_cache[key][0])
  seed_bank=np.asarray([v[1] for v in seed_cache.values()],dtype=np.uint32);states=np.ascontiguousarray(seed_bank[np.asarray(seed_indices,dtype=np.int32)])
  world=self.models[0].base.world() if hasattr(self.models[0],'base') else self.models[0].world();moves=np.asarray([world.actions[k] for k in sorted(world.actions)],dtype=np.int32);capacity=len(jobs)*max(m.regions for m in self.models);queries=np.zeros((capacity,3),dtype=np.int32);prob=np.zeros((capacity,self.maximum),dtype=np.float64);reference=np.zeros_like(prob);maximum_error=0.;requests=0;activation_seconds=0.;started=time.perf_counter()
  if self.backend=='gpu':gqueries=self.cp.empty_like(queries);gprob=self.cp.empty_like(prob)
  h=self.lib.gb_create(len(self.models),self.array,len(jobs),indices.ctypes.data_as(I),tasks.ctypes.data_as(I),moves.ctypes.data_as(I),states.ctypes.data_as(U),round_limit,int(trace),int(self_score))
  if not h:raise RuntimeError('Native batch initialization failed')
  try:
   for iteration in range(round_limit+1):
    n=self.lib.gb_requests(h,queries.ctypes.data_as(I))
    if n<0:raise RuntimeError('Native activation extraction failed')
    requests+=n;t=time.perf_counter()
    if n:
     if self.backend=='cpu':
      if self.lib.gb_cpu(h,prob.ctypes.data_as(D)):raise RuntimeError('CPU activation failed')
     else:
      gqueries[:n].set(queries[:n]);self.kernel(((n+127)//128,),(128,),(self.weights,self.counts,self.regions,gqueries,np.int32(n),np.int32(self.maximum),gprob));gprob[:n].get(out=prob[:n])
      if check_probabilities:
       self.lib.gb_cpu(h,reference.ctypes.data_as(D))
       for k in range(n):
        count=len(self.models[queries[k,0]].ids);maximum_error=max(maximum_error,float(np.max(np.abs(prob[k,:count]-reference[k,:count]))));np.testing.assert_allclose(prob[k,:count],reference[k,:count],rtol=1e-11,atol=1e-12)
    activation_seconds+=time.perf_counter()-t
    live=self.lib.gb_advance(h,prob.ctypes.data_as(D))
    if live<0:raise RuntimeError('Native execution step failed')
    if not live:break
   else:raise RuntimeError('Batch exceeded round bound')
   stats=np.zeros((len(jobs),13),dtype=np.int32);self.lib.gb_stats(h,stats.ctypes.data_as(I));names=('successes','rounds','emitted','actions','tested','correct','successful_actions','budget_failures','size_failures','unmapped_results','logical_beta_steps','pooled_arrivals','input_corrections');result=dict(rows=[dict(zip(names,map(int,row))) for row in stats],seconds=time.perf_counter()-started,activation_seconds=activation_seconds,activation_requests=requests,max_probability_error=maximum_error,backend=self.backend)
   if self_score:
    losses=np.zeros(len(jobs));self.lib.gb_losses(h,losses.ctypes.data_as(D))
    for i,row in enumerate(result['rows']):row.update(prediction_nll_sum=float(losses[i]),prediction_episodes=int(row['tested']>0))
   if trace:
    count=self.lib.gb_trace(h,None);records=(Record*count)();self.lib.gb_trace(h,records);traces=[[] for _ in jobs]
    for record in records:
     e=record.event;model=self.models[jobs[record.job][0]];base=model.base if hasattr(model,'base') else model;traces[record.job].append(trace_dict(base,{k:getattr(e,k) for k,_ in Trace._fields_}))
    result['traces']=traces
   return result
  finally:self.lib.gb_destroy(h)
