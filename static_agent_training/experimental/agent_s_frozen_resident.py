"""Fully resident CUDA frozen S/S+ evaluator. Separate independent-job RNG API."""
import ctypes as c,time,random
from functools import lru_cache
from pathlib import Path
import numpy as np
import cupy as cp
from .agent_s_frozen_gpu import FrozenBatch,Model,D
from .agent_s_kernels import library as native_library,Trace
from .agent_s import trace_dict

@lru_cache(maxsize=4096)
def reduction_prefix(terms,pair_terms,reduction_seed,pair_ids,bound,max_nodes):
 from .agent_s_kernels import buffers
 nodes,ast,roots,pairs,states=buffers(terms,pair_terms,reduction_seed,pair_ids);n=len(pair_ids);outputs=[(c.c_int*n)() for _ in range(4)]
 rc=native_library().s_prepare(nodes,len(terms),n,ast,roots,pairs,states,bound,max_nodes,*outputs)
 if rc:raise RuntimeError('Native bounded reduction preparation failed')
 result=np.asarray([list(x) for x in outputs],dtype=np.int32).T.copy();result.flags.writeable=False;return result

@lru_cache(maxsize=4)
def episode_seed_bank(seeds):
 return cp.asarray(np.asarray([random.Random(seed).getstate()[1] for seed in seeds],dtype=np.uint32).T.copy())

class ResidentFrozen:
 def __init__(self,models,*,round_limit=64,extra_budget_factor=0,budget_bounds=None):
  start=time.perf_counter();self.host=FrozenBatch(models,backend='cpu');self.models=self.host.models;self.limit=round_limit;self.qmax=self.host.maximum;self.rmax=max(m.regions for m in models);self.tmax=max(len(m.term_ids) for m in models);self.action_count=models[0].base.action_count if hasattr(models[0],'base') else models[0].action_count
  if any((m.base.action_count if hasattr(m,'base') else m.action_count)!=self.action_count for m in models):raise ValueError('Mixed action counts in GPU batch')
  if not 1<=round_limit<=1024 or self.qmax>256:raise ValueError('Prototype limits: 1..1024 rounds, <=256 pairs')
  count=len(models);plans=np.zeros((count,self.qmax,4),dtype=np.int32);weights=np.zeros((count,self.qmax,25));ex=np.zeros((count,self.tmax,24));logits=np.zeros_like(ex);gate=np.zeros((count,self.tmax));motor=np.zeros((count,self.tmax,self.action_count));self.bounds=[]
  self.host.lib.gb_heads.argtypes=[c.POINTER(Model),D,D,D];self.host.lib.gb_heads.restype=c.c_int
  for i,(m,d) in enumerate(zip(models,self.host.descriptors)):
   n=len(m.ids);t=len(m.term_ids);bound=(budget_bounds[i] if budget_bounds is not None else (m.regions+extra_budget_factor)*m.reduction_budget*(round_limit+1));self.bounds.append(bound);base=m.base if hasattr(m,'base') else m
   plans[i,:n]=reduction_prefix(tuple(base.terms.values()),base.pair_terms,base.reduction_seed,base.ids,bound,base.max_nodes);weights[i,:n]=m.embedding
   if hasattr(m,'successor_indices'):
    for q,next_pair in enumerate(m.successor_indices):
     if plans[i,q,2]==0:plans[i,q,1]=next_pair
   a=np.zeros(t*24);b=np.zeros(t);z=np.zeros(t*9)
   if self.host.lib.gb_heads(c.byref(d),a.ctypes.data_as(D),b.ctypes.data_as(D),z.ctypes.data_as(D)):raise RuntimeError('Native head preparation failed')
   ex[i,:t]=a.reshape(t,24);logits[i,:t]=m.expectations;gate[i,:t]=b
   if self.action_count==9:motor[i,:t]=z.reshape(t,9)
   else:
    raw=np.asarray(base.action_logits,dtype=np.float64)
    motor[i,:t]=np.exp(raw-raw.max(axis=1,keepdims=True))
  self.plans=plans;self.weights=cp.asarray(weights);self.expectations=cp.asarray(ex);self.logits=cp.asarray(logits);self.gates=cp.asarray(gate);self.motor=cp.asarray(motor);self.gplans=cp.asarray(plans);self.counts=cp.asarray([len(m.ids) for m in models],dtype=cp.int32);self.regions=cp.asarray([m.regions for m in models],dtype=cp.int32);self.budgets=cp.asarray([m.reduction_budget for m in models],dtype=cp.int32)
  world=models[0].base.world() if hasattr(models[0],'base') else models[0].world();self.moves=cp.asarray([world.actions[k] for k in sorted(world.actions)],dtype=cp.int32);self.kernels={};cp.cuda.Stream.null.synchronize();self.setup_seconds=time.perf_counter()-start
 def kernel(self,trace):
  if trace not in self.kernels:
   code=f'#define QMAX {self.qmax}\n#define REGMAX {self.rmax}\n#define TRACE {int(trace)}\n'+(Path(__file__).resolve().parents[1]/'native/agent_s_frozen_resident.cu').read_text();kernel=cp.RawKernel(code,'lifetime',options=('--std=c++17','--fmad=false'));kernel.compile();self.kernels[trace]=kernel
  return self.kernels[trace]
 def prepare_jobs(self,jobs):
  start=time.perf_counter();jobs=list(jobs)
  if not jobs:raise ValueError('Empty jobs')
  unique={};states=[];seed_indices=[]
  for i,(x,g),seed in jobs:
   if type(i)is not int or not 0<=i<len(self.models) or any(type(v)is not int or not -20<=v<=20 for v in (x,g)):raise ValueError('Invalid job')
   key=(type(seed).__name__,str(seed))
   if key not in unique:unique[key]=len(states);states.append(random.Random(seed).getstate()[1])
   seed_indices.append(unique[key])
  seedbank=cp.asarray(np.asarray(states,dtype=np.uint32).T.copy());indices=cp.asarray(seed_indices,dtype=cp.int32);initial=seedbank[:,indices].copy();bundle=dict(jobs=jobs,indices=cp.asarray([x[0] for x in jobs],dtype=cp.int32),tasks=cp.asarray([x[1] for x in jobs],dtype=cp.int32),initial=initial,unique_seeds=len(states));cp.cuda.Stream.null.synchronize();bundle['setup_seconds']=time.perf_counter()-start;return bundle
 def evaluate_prepared(self,bundle,*,trace=False,group_size=None,self_score=False):
  kernel=self.kernel(trace);jobs=bundle.get('jobs');n=bundle['count'] if 'count' in bundle else len(jobs);start=time.perf_counter();states=bundle['initial'].copy();stats=cp.empty((n,13),dtype=cp.int32);trace_count=cp.empty(n,dtype=cp.int32);losses=cp.empty(n,dtype=cp.float64);records=cp.empty((n,self.limit*self.rmax,17),dtype=cp.int32) if trace else cp.empty(1,dtype=cp.int32)
  kernel(((n+63)//64,),(64,),(np.int32(n),bundle['indices'],bundle['tasks'],states,self.counts,self.regions,self.budgets,self.gplans,self.weights,self.expectations,self.gates,self.motor,self.moves,np.int32(self.tmax),np.int32(self.limit),stats,records,trace_count,self.logits,losses,np.int32(self_score)));actual=cp.asnumpy(stats.reshape(-1,group_size,13).sum(axis=1,dtype=cp.int64) if group_size else stats);elapsed=time.perf_counter()-start
  names=('successes','rounds','emitted','actions','tested','correct','successful_actions','budget_failures','size_failures','unmapped_results','logical_beta_steps','pooled_arrivals','input_corrections');result=dict(rows=[dict(zip(names,map(int,row))) for row in actual],resident_seconds=elapsed,jobs=n)
  if self_score:
   loss=cp.asnumpy(losses.reshape(-1,group_size).sum(axis=1) if group_size else losses)
   covered=cp.asnumpy((stats[:,4]>0).reshape(-1,group_size).sum(axis=1) if group_size else (stats[:,4]>0))
   for i,row in enumerate(result['rows']):row.update(prediction_nll_sum=float(loss[i]),prediction_episodes=int(covered[i]))
  if trace:
   if group_size or jobs is None:raise ValueError('Aggregated traces unsupported')
   counts=cp.asnumpy(trace_count);raw=cp.asnumpy(records);traces=[]
   for j in range(n):
    m=self.models[jobs[j][0]];b=m.base if hasattr(m,'base') else m;traces.append([trace_dict(b,dict(zip([k for k,t in Trace._fields_],map(int,row)))) for row in raw[j,:counts[j]]])
   result['traces']=traces
  return result
 def evaluate(self,jobs,*,trace=False):
  start=time.perf_counter();bundle=self.prepare_jobs(jobs);result=self.evaluate_prepared(bundle,trace=trace);result['wall_seconds']=time.perf_counter()-start;result['job_setup_seconds']=bundle['setup_seconds'];return result
 def evaluate_population(self,tasks,*,episode_seeds,self_score=False):
  tasks=tuple(tasks);seeds=tuple(episode_seeds)
  if not tasks or len(tasks)!=len(seeds):raise ValueError('One independent seed per task required')
  for task in tasks:
   if len(task)!=2 or any(type(v)is not int or not -20<=v<=20 for v in task):raise ValueError('Invalid task')
  episodes=len(tasks);count=len(self.models);bank=episode_seed_bank(seeds)
  bundle=dict(count=count*episodes,indices=cp.repeat(cp.arange(count,dtype=cp.int32),episodes),tasks=cp.tile(cp.asarray(tasks,dtype=cp.int32),(count,1)),initial=cp.tile(bank,(1,count)))
  result=self.evaluate_prepared(bundle,group_size=episodes,self_score=self_score)
  for row in result['rows']:row['episodes']=episodes
  return result

 def check_prefixes(self,budgets):
  checked=0
  for i,d in enumerate(self.host.descriptors):
   n=d.pairs
   for budget in budgets:
    if not 0<=budget<=self.bounds[i]:raise ValueError('Outside prepared bound')
    outputs=[(c.c_int*n)() for _ in range(4)];rc=native_library().s_prepare(d.nodes,d.terms,n,d.ast,d.roots,d.pair_terms,d.reduction_states,budget,d.max_nodes,*outputs)
    if rc:raise RuntimeError('Native check failed')
    actual=np.asarray([list(x) for x in outputs],dtype=np.int32).T;predicted=self.plans[i,:n].copy()
    for q,t in enumerate(predicted):
     if t[2]==1 or budget<t[3]:predicted[q]=[-1,-1,1,budget]
    np.testing.assert_array_equal(predicted,actual);checked+=n
  return checked
