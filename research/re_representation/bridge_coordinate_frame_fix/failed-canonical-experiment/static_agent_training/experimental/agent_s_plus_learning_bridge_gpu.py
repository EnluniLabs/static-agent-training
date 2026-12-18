"""CUDA full bridge lifetimes with bridge-only global input re-representation."""
from pathlib import Path
import math
import numpy as np
import cupy as cp
from .agent_s_bridge_resident import ResidentBridge,NAMES
from .agent_s_frozen_resident import episode_seed_bank
from .agent_s_plus_learning_bridge import validate,create as create_initial,SCHEMA

def scores(states,tasks,*,seed,bridge_learning=True,specialist_learning=True,feedback_half_life=10000.,round_limit=64,_profile=False,_reference=False,_models=None):
 states=list(states);tasks=tuple(tasks)
 if bridge_learning and any(s['evidence_count'] and s.get('bridge_evidence_frame')!='canonical-v1' for s in states):raise ValueError('Legacy bridge evidence uses remapped coordinates; start a fresh covering before canonical bridge learning')
 if not states or not tasks or not math.isfinite(feedback_half_life) or feedback_half_life<=0:raise ValueError('Nonempty states/tasks and positive finite half life required')
 if _models is None:
  validated=[validate(s) for s in states];models=[row[0] for row in validated];covers=[row[1] for row in validated]
 else:
  from .agent_s_bridge import AgentSBridge
  models=list(_models)
  if len(models)!=len(states) or any(not isinstance(m,AgentSBridge) for m in models):raise ValueError('Validated bridge instances required')
  class InheritedCover:
   def __init__(self,parent,data):
    self.base=parent;self.width=parent.width;self.regions=parent.regions;self.data=data
    self.permutation=data['permutation'];self.evidence=data['evidence'];self.evidence_count=data['evidence_count'];self.adaptation=data['adaptation']
   def to_data(self):return dict(self.data)
  covers=[]
  for m,s in zip(models,states):
   if s!=create_initial(m):raise ValueError('Fast setup accepts only fresh inherited lifetime state')
   covers.append([InheritedCover(p,c) for p,c in zip(m.parents,s['bank_covers'])])
 from .agent_s import validate_evaluation
 for model in models:validate_evaluation(model.core,tasks,'off',0.,round_limit)
 resident=ResidentBridge(models,round_limit=round_limit);e=resident.engine;n=len(models);episodes=len(tasks)
 folder=Path(__file__).resolve().parents[1]/'native';utility=(folder/'agent_s_frozen_resident.cu').read_text();co=(folder/'agent_s_plus_learning_cooperative.cu').read_text();rng=co[co.index('struct RNG'):co.index('__device__ int sample')];utility=rng+utility[utility.index('__device__ int sample'):]
 code=f'#define QMAX {e.qmax}\n#define REGMAX {e.rmax}\n#define TRACE 0\n'+utility+'\n'+(folder/('agent_s_plus_learning_bridge_reference.cu' if _reference else 'agent_s_plus_learning_bridge.cu')).read_text()
 if _profile:
  code=code.replace('struct Coop {','struct Coop {unsigned long long observe_cycles,solve_cycles,start_cycles; ',1)
  code=code.replace('__shared__ Coop sh;','__shared__ Coop sh;if(threadIdx.x==0){sh.observe_cycles=0;sh.solve_cycles=0;sh.start_cycles=clock64();}__syncthreads();',1)
  code=code.replace('const int*support_perm=nullptr){','const int*support_perm=nullptr){unsigned long long profile_begin=clock64();',1)
  code=code.replace('return result;}','if(threadIdx.x==0)s.observe_cycles+=clock64()-profile_begin;return result;}',1)
  code=code.replace('int regions,Coop& s){','int regions,Coop& s){unsigned long long profile_begin=clock64();',1)
  marker='\n}\n__device__ int cover_activate'
  assert marker in code
  code=code.replace(marker,'\n if(threadIdx.x==0)s.solve_cycles+=clock64()-profile_begin;'+marker,1)
  code=code.replace('int bank_learn){','int bank_learn,unsigned long long*profile){',1)
  code=code.replace('states[624*n+job]=rng.index;}','states[624*n+job]=rng.index;profile[job*3]=sh.observe_cycles;profile[job*3+1]=sh.solve_cycles;profile[job*3+2]=clock64()-sh.start_cycles;}',1)
 k=cp.RawKernel(code,'bridge_learning_lifetime',options=('--std=c++17','--fmad=false'))
 indices=cp.arange(n,dtype=cp.int32);g_tasks=cp.tile(cp.asarray(tasks,dtype=cp.int32),(n,1));rng=cp.tile(episode_seed_bank((seed,)),(1,n));stats=cp.empty((n,14),dtype=cp.int32);records=cp.empty(1,dtype=cp.int32);counts=cp.empty(n,dtype=cp.int32);perms=cp.asarray([s['permutation'] for s in states],dtype=cp.int32);ev=cp.asarray([s['evidence'] for s in states],dtype=cp.float64);ec=cp.asarray([s['evidence_count'] for s in states],dtype=cp.int32);updates=cp.empty(n,dtype=cp.int32)
 bp=cp.asarray([[c.permutation for c in row] for row in covers],dtype=cp.int32);be=cp.asarray([[c.evidence for c in row] for row in covers],dtype=cp.float64);bc=cp.asarray([[c.evidence_count for c in row] for row in covers],dtype=cp.int32);bu=cp.empty((n,resident.banks,2),dtype=cp.int32)
 # Compute immutable support constants once through the native scalar arithmetic.
 # Tiny CPU/CUDA log differences can otherwise break exactly tied assignments.
 from .agent_s_plus_learning_bridge import library
 from .agent_s_bridge_kernels import D
 host_logits=cp.asnumpy(e.logits);host_support=np.empty(host_logits.shape+(2,),dtype=np.float64);library().sbl_support(host_logits.size,host_logits.ctypes.data_as(D),host_support.ctypes.data_as(D));support=cp.asarray(host_support)
 profile=cp.empty((n,3),dtype=cp.uint64) if _profile else None
 k((n,),(32,),(np.int32(n),np.int32(episodes),indices,g_tasks,rng,np.int32(resident.banks),resident.map,e.counts,e.regions,e.budgets,e.gplans,e.weights,e.expectations,e.gates,e.motor,resident.routing,resident.targets,np.int32(resident.target_stride),resident.moves,np.int32(e.tmax),np.int32(round_limit),stats,records,counts,e.logits,perms,ev,ec,updates,np.float64(feedback_half_life),np.int32(bridge_learning),support,bp,be,bc,bu,np.int32(specialist_learning))+((profile,) if _profile else ()))
 bp=cp.asnumpy(bp);be=cp.asnumpy(be);bc=cp.asnumpy(bc);bu=cp.asnumpy(bu)
 profile_rows=cp.asnumpy(profile) if _profile else None
 actual=cp.asnumpy(stats);perms=cp.asnumpy(perms);ev=cp.asnumpy(ev);ec=cp.asnumpy(ec);updates=cp.asnumpy(updates);rows=[]
 for i,row in enumerate(actual):
  new=[]
  for j,cover in enumerate(covers[i]):
   d=cover.to_data();p=bp[i,j].tolist();d.update(permutation=p,evidence=be[i,j].tolist(),evidence_count=int(bc[i,j]),embedding=[[v[0]]+[v[k+1] for k in p] for v in cover.base.embedding],expectations=[[v[k] for k in p] for v in cover.base.expectations],adaptation='global' if specialist_learning and bu[i,j,1] else cover.adaptation);new.append(d)
  result=dict(zip(NAMES,map(int,row)));
  if _profile:result['profile_cycles']=profile_rows[i].tolist()
  result.update(bank_tested=bu[i,:,1].tolist(),bank_cover_updates=bu[i,:,0].tolist(),episodes=episodes,cover_updates=int(updates[i]),bridge_tested=result['tested'],state=dict(schema_version=SCHEMA,source=states[i]['source'],permutation=perms[i].tolist(),evidence=ev[i].tolist(),evidence_count=int(ec[i]),bank_covers=new,**({'bridge_evidence_frame':states[i]['bridge_evidence_frame']} if 'bridge_evidence_frame' in states[i] else {'bridge_evidence_frame':'canonical-v1'} if not states[i]['evidence_count'] else {})));rows.append(result)
 if len(rows)!=n:raise RuntimeError('Population result count mismatch')
 return rows

def scores_initial(models,tasks,**kwargs):
 """Reuse validated evolutionary objects; learned/restored states use full validation."""
 models=list(models);states=[create_initial(m) for m in models]
 return scores(states,tasks,_models=models,**kwargs)
