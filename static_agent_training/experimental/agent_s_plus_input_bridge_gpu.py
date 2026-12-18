"""CUDA full bridge lifetimes with bridge-only global input re-representation."""
from pathlib import Path
import math
import numpy as np
import cupy as cp
from .agent_s_bridge_resident import ResidentBridge,NAMES
from .agent_s_frozen_resident import episode_seed_bank
from .agent_s_plus_input_bridge import validate,SCHEMA

def scores(states,tasks,*,seed,learning=True,feedback_half_life=10000.,round_limit=64,_reference=False):
 states=list(states);tasks=tuple(tasks)
 if not states or not tasks or not math.isfinite(feedback_half_life) or feedback_half_life<=0:raise ValueError('Nonempty states/tasks and positive finite half life required')
 models=[validate(s) for s in states]
 if any(m.regions>1 for m in models):
  # Reuse the native-equivalent multi-region package kernel; bank learning remains disabled.
  from .agent_s_plus_learning_bridge import create as package_create
  from .agent_s_plus_learning_bridge_gpu import scores as package_scores
  packages=[]
  for model,state in zip(models,states):
   package=package_create(model)
   for key in ['permutation','evidence','evidence_count']:package[key]=state[key]
   packages.append(package)
  rows=package_scores(packages,tasks,seed=seed,bridge_learning=learning,specialist_learning=False,feedback_half_life=feedback_half_life,round_limit=round_limit)
  for row in rows:
   state=row['state'];row['state']={key:state[key] for key in ['source','permutation','evidence','evidence_count']};row['state']['schema_version']=SCHEMA
   row.pop('bank_cover_updates');row.pop('bank_tested')
  return rows
 from .agent_s import validate_evaluation
 for model in models:validate_evaluation(model.core,tasks,'off',0.,round_limit)
 resident=ResidentBridge(models,round_limit=round_limit);e=resident.engine;n=len(models);episodes=len(tasks)
 folder=Path(__file__).resolve().parents[1]/'native';utility=(folder/'agent_s_frozen_resident.cu').read_text()
 if not _reference:
  co=(folder/'agent_s_plus_learning_cooperative.cu').read_text();rng=co[co.index('struct RNG'):co.index('__device__ int sample')];utility=rng+utility[utility.index('__device__ int sample'):]
 code=f'#define QMAX {e.qmax}\n#define REGMAX {e.rmax}\n#define TRACE 0\n'+utility+'\n'+(folder/('agent_s_plus_input_bridge.cu' if _reference else 'agent_s_plus_input_bridge_cooperative.cu')).read_text();k=cp.RawKernel(code,'bridge_input_lifetime' if _reference else 'bridge_input_lifetime_cooperative',options=('--std=c++17','--fmad=false'))
 indices=cp.arange(n,dtype=cp.int32);g_tasks=cp.tile(cp.asarray(tasks,dtype=cp.int32),(n,1));rng=cp.tile(episode_seed_bank((seed,)),(1,n));stats=cp.empty((n,14),dtype=cp.int32);records=cp.empty(1,dtype=cp.int32);counts=cp.empty(n,dtype=cp.int32);perms=cp.asarray([s['permutation'] for s in states],dtype=cp.int32);ev=cp.asarray([s['evidence'] for s in states],dtype=cp.float64);ec=cp.asarray([s['evidence_count'] for s in states],dtype=cp.int32);updates=cp.empty(n,dtype=cp.int32)
 extra=()
 if not _reference:
  support=cp.empty((resident.module_count,e.tmax,24,2),dtype=cp.float64);prep=cp.RawKernel(code,'prepare_support',options=('--std=c++17','--fmad=false'));size=resident.module_count*e.tmax*24;prep(((size+255)//256,),(256,),(np.int32(size),e.logits,support));extra=(support,)
 k(((n+31)//32,) if _reference else (n,),(32,),(np.int32(n),np.int32(episodes),indices,g_tasks,rng,np.int32(resident.banks),resident.map,e.counts,e.regions,e.budgets,e.gplans,e.weights,e.expectations,e.gates,e.motor,resident.routing,resident.targets,np.int32(resident.target_stride),resident.moves,np.int32(e.tmax),np.int32(round_limit),stats,records,counts,e.logits,perms,ev,ec,updates,np.float64(feedback_half_life),np.int32(learning))+extra)
 actual=cp.asnumpy(stats);perms=cp.asnumpy(perms);ev=cp.asnumpy(ev);ec=cp.asnumpy(ec);updates=cp.asnumpy(updates);rows=[]
 for i,row in enumerate(actual):
  result=dict(zip(NAMES,map(int,row)));result.update(episodes=episodes,cover_updates=int(updates[i]),bridge_tested=result['tested'],state=dict(schema_version=SCHEMA,source=states[i]['source'],permutation=perms[i].tolist(),evidence=ev[i].tolist(),evidence_count=int(ec[i])));rows.append(result)
 return rows
