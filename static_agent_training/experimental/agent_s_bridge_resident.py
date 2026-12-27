"""Frozen native-equivalent CUDA bridge execution for evolutionary fitness."""
import ctypes as c,time
from pathlib import Path
import numpy as np
import cupy as cp
from .agent_s_frozen_resident import ResidentFrozen,episode_seed_bank
from .agent_s_frozen_gpu import D
from .agent_s_bridge_kernels import Trace

NAMES=('successes','rounds','actions','emitted','pooled_arrivals','logical_beta_steps','budget_failures','size_failures','unmapped_results','tested','correct','internal_emissions','input_corrections','correct_prediction_bits')
class ResidentBridge:
 def __init__(self,models,*,round_limit=64,environment="original"):
  if environment not in ('original','grid-2d','light-grid'):raise ValueError('Unsupported GPU bridge environment')
  self.environment=environment
  if not models:raise ValueError('Empty bridge population')
  self.models=list(models);self.banks=len(models[0].parents);self.limit=round_limit;modules=[];lookup={};maps=[];bounds=[]
  for i,m in enumerate(models):
   if len(m.parents)!=self.banks or m.width!=24 or not m.balanced_input or sum(p.regions for p in m.parents)>(12 if environment=='light-grid' else 8):raise ValueError('GPU bridge requires matching bank counts and balanced 24-bit interfaces')
   row=[]
   for identity,parent in zip(m.parent_ids,m.parents):
    key=('bank',identity)
    if key not in lookup:lookup[key]=len(modules);modules.append(parent);bounds.append((parent.regions+1)*parent.reduction_budget*(round_limit+1))
    row.append(lookup[key])
   row.append(len(modules));modules.append(m.core);bounds.append(m.core.regions*m.core.reduction_budget*(round_limit+1));maps.append(row)
  self.engine=ResidentFrozen(modules,round_limit=round_limit,extra_budget_factor=1,budget_bounds=bounds);self.map=cp.asarray(maps,dtype=cp.int32);self.target_stride=max(len(m.targets) for m in models);self.targets=cp.asarray([len(m.targets) for m in models],dtype=cp.int32);self.kernels={};self.module_count=len(modules)
  route=np.zeros((len(models),self.engine.tmax,self.target_stride),dtype=np.float64);lib=self.engine.host.lib;lib.gb_routing.argtypes=[c.c_int,c.c_int,D,D];lib.gb_routing.restype=c.c_int
  for i,m in enumerate(models):
   a=np.ascontiguousarray(m.target_logits,dtype=np.float64);b=np.zeros_like(a)
   if lib.gb_routing(len(m.term_ids),len(m.targets),a.ctypes.data_as(D),b.ctypes.data_as(D)):raise RuntimeError('Routing-head preparation failed')
   route[i,:len(m.term_ids),:len(m.targets)]=b
  self.routing=cp.asarray(route);self.moves=self.engine.moves
  if environment=='light-grid':
   from .light_sensor_grid import MOVEMENT_VECTORS,physical_action_codes
   self.moves=cp.asarray([((MOVEMENT_VECTORS[code][0]+5)*11+MOVEMENT_VECTORS[code][1]+5) for code in physical_action_codes()],dtype=cp.int32)
  if environment=='grid-2d':
   from .grid_2d_environment import Grid2D
   world=Grid2D();self.moves=cp.asarray([world.actions[k] for k in sorted(world.actions)],dtype=cp.int32)
 def kernel(self,trace):
  if trace not in self.kernels:
   folder=Path(__file__).resolve().parents[1]/'native';code=f'''#define BRIDGE_GRID_2D {int(self.environment=="grid-2d")}
#define BRIDGE_LIGHT_GRID {int(self.environment=="light-grid")}
#define QMAX {self.engine.qmax}
#define REGMAX {self.engine.rmax}
#define TRACE {int(trace)}
'''+(('#define LIGHT_VALUES '+','.join(map(str,__import__('static_agent_training.experimental.light_sensor_grid',fromlist=['measurements']).measurements()))+'\n') if self.environment=='light-grid' else '')+(folder/'agent_s_frozen_resident.cu').read_text()+'\n'+(folder/('agent_s_light_bridge_resident.cu' if self.environment=='light-grid' else 'agent_s_bridge_resident.cu')).read_text()
   k=cp.RawKernel(code,'bridge_lifetime',options=('--std=c++17','--fmad=false'));k.compile();self.kernels[trace]=k
  return self.kernels[trace]
 def serial_kernel(self,trace):
  key=('serial',trace)
  if key not in self.kernels:
   folder=Path(__file__).resolve().parents[1]/'native';episode=(folder/('agent_s_light_bridge_resident.cu' if self.environment=='light-grid' else 'agent_s_bridge_resident.cu')).read_text()
   episode=episode.replace('void bridge_lifetime(int n,','void bridge_lifetime_serial(int n,int episodes,',1)
   old='int mi=model_index[job],ctrl=module_map[mi*(banks+1)+banks],position=tasks[job*2],goal=tasks[job*2+1],remaining=12,records=0,counts[14]={0};RNG rng(states,n,job);int active['+('48' if self.environment=='light-grid' else '8')+']'
   new='int mi=model_index[job],ctrl=module_map[mi*(banks+1)+banks],records=0,counts[14]={0};RNG rng(states,n,job);for(int episode=0;episode<episodes;++episode){int position=tasks[(job*episodes+episode)*2],goal=tasks[(job*episodes+episode)*2+1],remaining=12;int active['+('48' if self.environment=='light-grid' else '8')+']'
   if old not in episode:raise RuntimeError('Serial bridge kernel template drift')
   episode=episode.replace(old,new,1).replace('job*limit*('+('48' if self.environment=='light-grid' else '8')+'+REGMAX)+','job*episodes*limit*('+('48' if self.environment=='light-grid' else '8')+'+REGMAX)+').replace('job*1*limit*('+('48' if self.environment=='light-grid' else '8')+'+REGMAX)+','job*episodes*limit*('+('48' if self.environment=='light-grid' else '8')+'+REGMAX)+').replace('values[]={0,iteration,','values[]={episode,counts[1],')
   episode=episode.replace('counts[0]=position==goal;counts[2]=12-remaining;counts[3]=records;','counts[0]+=position==goal;counts[2]+=12-remaining;}counts[3]=records;',1)
   code=f'#define BRIDGE_GRID_2D {int(self.environment=="grid-2d")}\n#define BRIDGE_LIGHT_GRID {int(self.environment=="light-grid")}\n'+(('#define LIGHT_VALUES '+','.join(map(str,__import__('static_agent_training.experimental.light_sensor_grid',fromlist=['measurements']).measurements()))+'\n') if self.environment=='light-grid' else '')+f'#define QMAX {self.engine.qmax}\n#define REGMAX {self.engine.rmax}\n#define TRACE {int(trace)}\n'+(folder/'agent_s_frozen_resident.cu').read_text()+'\n'+episode
   k=cp.RawKernel(code,'bridge_lifetime_serial',options=('--std=c++17','--fmad=false'));k.compile();self.kernels[key]=k
  return self.kernels[key]
 def evaluate_serial_population(self,tasks,*,seed,trace=False):
  tasks=tuple(tasks)
  if not tasks or any(len(t)!=2 or any(type(v)is not int or not ((0<=v<49) if self.environment=='grid-2d' else (0<=v<81) if self.environment=='light-grid' else (-20<=v<=20)) for v in t) for t in tasks):raise ValueError('Invalid number-line tasks')
  n=len(self.models);episodes=len(tasks);engine=self.engine;bank=episode_seed_bank((seed,));states=cp.tile(bank,(1,n));indices=cp.arange(n,dtype=cp.int32);g_tasks=cp.tile(cp.asarray(tasks,dtype=cp.int32),(n,1));stats=cp.empty((n,14),dtype=cp.int32);counts=cp.empty(n,dtype=cp.int32);records=cp.empty((n,episodes*self.limit*((48 if self.environment=='light-grid' else 8)+engine.rmax),19),dtype=cp.int32) if trace else cp.empty(1,dtype=cp.int32)
  self.serial_kernel(trace)(((n+31)//32,),(32,),(np.int32(n),np.int32(episodes),indices,g_tasks,states,np.int32(self.banks),self.map,engine.counts,engine.regions,engine.budgets,engine.gplans,engine.weights,engine.expectations,engine.gates,engine.motor,self.routing,self.targets,np.int32(self.target_stride),self.moves,np.int32(engine.tmax),np.int32(self.limit),stats,records,counts))
  rows=[dict(zip(NAMES,map(int,row))) for row in cp.asnumpy(stats)]
  for row in rows:row['episodes']=episodes
  result=dict(rows=rows)
  if trace:
   raw=cp.asnumpy(records);nrecords=cp.asnumpy(counts);traces=[]
   for i,m in enumerate(self.models):
    events=[]
    for row in raw[i,:nrecords[i]]:
     d=dict(zip([k for k,t in Trace._fields_],map(int,row)));bank=d['bank'];core=m.core if bank<0 else m.parents[bank];target=d['target'];events.append(dict(episode=d['episode'],round=d['round'],kind='internal' if bank<0 else 'inherited',bank=bank,region=d['region'],pair=core.ids[d['pair']],result=core.term_ids[d['result']] if d['result']>=0 else None,next_pair=core.ids[d['next']] if d['next']>=0 else None,status=('NORMAL','BUDGET','SIZE','UNMAPPED')[d['status']],signal=f"{d['signal']:06x}" if d['signal']>=0 else None,mode='action' if d['mode']==1 else 'expectation' if d['mode']==0 else None,target=list(m.targets[target]) if target>=0 else None,beta_steps=d['beta'],budget_before=d['before'],budget_after=d['after'],pooled_chains=d['pooled'],position=d['position'],actions=d['actions'],observation=f"{d['observation']:06x}" if d['observation']>=0 else None,mismatches=d['mismatches'] if d['mismatches']>=0 else None))
    traces.append(events)
   result['traces']=traces
  return result

 def _run(self,bundle,*,trace=False,group_size=None):
  n=bundle['count'] if 'count' in bundle else len(bundle['jobs']);engine=self.engine;states=bundle['initial'].copy();stats=cp.empty((n,14),dtype=cp.int32);counts=cp.empty(n,dtype=cp.int32);records=cp.empty((n,self.limit*((48 if self.environment=='light-grid' else 8)+engine.rmax),19),dtype=cp.int32) if trace else cp.empty(1,dtype=cp.int32)
  self.kernel(trace)(((n+63)//64,),(64,),(np.int32(n),bundle['indices'],bundle['tasks'],states,np.int32(self.banks),self.map,engine.counts,engine.regions,engine.budgets,engine.gplans,engine.weights,engine.expectations,engine.gates,engine.motor,self.routing,self.targets,np.int32(self.target_stride),self.moves,np.int32(engine.tmax),np.int32(self.limit),stats,records,counts))
  actual=cp.asnumpy(stats.reshape(-1,group_size,14).sum(axis=1,dtype=cp.int64) if group_size else stats);result=dict(rows=[dict(zip(NAMES,map(int,row))) for row in actual])
  if trace:
   if group_size:raise ValueError('Aggregated traces unsupported')
   nrecords=cp.asnumpy(counts);raw=cp.asnumpy(records);traces=[]
   for j,job in enumerate(bundle['jobs']):
    m=self.models[job[0]];events=[]
    for row in raw[j,:nrecords[j]]:
     d=dict(zip([k for k,t in Trace._fields_],map(int,row)));bank=d['bank'];core=m.core if bank<0 else m.parents[bank];target=d['target'];events.append(dict(episode=d['episode'],round=d['round'],kind='internal' if bank<0 else 'inherited',bank=bank,region=d['region'],pair=core.ids[d['pair']],result=core.term_ids[d['result']] if d['result']>=0 else None,next_pair=core.ids[d['next']] if d['next']>=0 else None,status=('NORMAL','BUDGET','SIZE','UNMAPPED')[d['status']],signal=f"{d['signal']:06x}" if d['signal']>=0 else None,mode='action' if d['mode']==1 else 'expectation' if d['mode']==0 else None,target=list(m.targets[target]) if target>=0 else None,beta_steps=d['beta'],budget_before=d['before'],budget_after=d['after'],pooled_chains=d['pooled'],position=d['position'],actions=d['actions'],observation=f"{d['observation']:06x}" if d['observation']>=0 else None,mismatches=d['mismatches'] if d['mismatches']>=0 else None))
    traces.append(events)
   result['traces']=traces
  return result
 def evaluate(self,jobs,*,trace=False):
  # Reuse only seed/task upload helper; model-index validation must use bridges.
  jobs=list(jobs)
  if any(type(i)is not int or not 0<=i<len(self.models) for i,t,s in jobs):raise ValueError('Invalid bridge index')
  if self.environment in ('grid-2d','light-grid'):
   if not jobs or any(len(t)!=2 or any(type(v)is not int or not 0<=v<(81 if self.environment=='light-grid' else 49) for v in t) for i,t,s in jobs):raise ValueError('Invalid grid jobs')
   bundle=dict(jobs=jobs,indices=cp.asarray([j[0] for j in jobs],dtype=cp.int32),tasks=cp.asarray([j[1] for j in jobs],dtype=cp.int32),initial=episode_seed_bank(tuple(j[2] for j in jobs)).copy())
  else:bundle=self.engine.prepare_jobs(jobs)
  return self._run(bundle,trace=trace)
 def evaluate_population(self,tasks,*,episode_seeds):
  tasks=tuple(tasks);seeds=tuple(episode_seeds)
  if not tasks or len(tasks)!=len(seeds) or any(len(t)!=2 or any(type(v)is not int or not ((0<=v<49) if self.environment=='grid-2d' else (0<=v<81) if self.environment=='light-grid' else (-20<=v<=20)) for v in t) for t in tasks):raise ValueError('Invalid number-line task list')
  episodes=len(tasks);n=len(self.models);bundle=dict(count=n*episodes,indices=cp.repeat(cp.arange(n,dtype=cp.int32),episodes),tasks=cp.tile(cp.asarray(tasks,dtype=cp.int32),(n,1)),initial=cp.tile(episode_seed_bank(seeds),(1,n)));result=self._run(bundle,group_size=episodes)
  for row in result['rows']:row['episodes']=episodes
  return result
