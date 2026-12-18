"""GPU-resident S+ global covering learning with local feedback decay."""
import random,time
from pathlib import Path
import numpy as np
import cupy as cp
from .agent_s_frozen_resident import ResidentFrozen

def evidence_layout(width, regions):
 """Row-major indices for only the legal within-region assignments."""
 columns=(width+regions-1)//regions
 return columns, tuple((i,j,i*columns+j//regions)
                       for i in range(width) for j in range(i%regions,width,regions))

def pack_evidence(models):
 layouts=[evidence_layout(m.width,m.regions) for m in models]
 stride=max(m.width*columns for m,(columns,_) in zip(models,layouts))
 payload=np.zeros((len(models),stride),dtype=np.float64)
 for n,(m,(_,entries)) in enumerate(zip(models,layouts)):
  # Older imported checkpoints may contain nonzero off-region evidence.
  # Keep the dense ABI for those so even their unused values decay as before.
  if any(v for i,row in enumerate(m.evidence) for j,v in enumerate(row)
         if (i-j)%m.regions):
   return None,None
  for i,j,k in entries:payload[n,k]=m.evidence[i][j]
 return payload,layouts

def unpack_evidence(payload,models,layouts):
 rows=[]
 for values,m,(_,entries) in zip(payload,models,layouts):
  dense=[[0.]*m.width for _ in range(m.width)]
  for i,j,k in entries:dense[i][j]=float(values[k])
  rows.append(dense)
 return rows

def scores(models,tasks,*,seed,feedback_half_life=10000,round_limit=64,_reference=False,_coalesced=False,_cached_costs=None,_cooperative=None,_continue_state=False,environment_permutation=None,chains_per_region=1,environment="original",_compact_evidence=True):
 if environment_permutation is not None:
  from .agent_s_plus import validate_permutation
  environment_permutation=validate_permutation(environment_permutation,24)
  if _cooperative is False or _reference or _coalesced:raise ValueError('Rewired learning requires cooperative kernel')
  _cooperative=True
 if _cooperative is None:_cooperative=not (_reference or _coalesced or _cached_costs is not None)
 if _cached_costs is None:_cached_costs=not (_reference or _coalesced)
 if environment not in ('original','lights-out-2x2','lights-out','grid-2d') or (environment!='original' and not _cooperative):
  raise ValueError('Grid and puzzle environments require cooperative CUDA')
 models=list(models);tasks=tuple(tasks)
 if environment=='grid-2d':
  from .grid_2d_environment import decode
  for start,goal in tasks:
   decode(start);decode(goal)
 if environment in ('lights-out-2x2','lights-out'):
  from ..lights_out import solutions
  if any(start==0 or start not in solutions(environment) or goal!=0 for start,goal in tasks):
   raise ValueError('Expected nonzero Lights Out boards targeting zero')
 if not models or not tasks or feedback_half_life<=0:raise ValueError('Nonempty models/tasks and positive half life required')
 if any(m.width!=24 or not m.balanced_input or (not _continue_state and (m.adaptation!='none' or m.evidence_count)) or (_continue_state and m.adaptation not in ('none','global')) for m in models):raise ValueError('Evolutionary GPU lifetimes start from inherited unadapted balanced 24-bit coverings')
 if type(chains_per_region) is not int or not 1<=chains_per_region<=16//max(m.regions for m in models):
  raise ValueError('Expected at most sixteen live slots')
 if chains_per_region!=1 and not _cooperative:
  raise ValueError('Expanded activation requires the cooperative original-world kernel')
 from .agent_s_plus import AgentSPlus
 execution_models=[AgentSPlus(m.base) for m in models] if _continue_state else models
 r=ResidentFrozen(execution_models,round_limit=round_limit,budget_bounds=[m.regions*chains_per_region*m.base.reduction_budget*(round_limit+1) for m in execution_models]);n=len(models);code=f'#define QMAX {r.qmax}\n#define REGMAX {r.rmax*chains_per_region}\n#define CHAINS_PER_REGION {chains_per_region}\n#define TRACE 0\n'+((Path(__file__).resolve().parents[2]/'research/re_representation/agent_s_plus_learning_reference.cu') if _reference else (Path(__file__).resolve().parents[1]/('native/agent_s_plus_learning_cooperative.cu' if _cooperative else 'native/agent_s_plus_learning_cached_costs.cu' if _cached_costs else 'native/agent_s_plus_learning_coalesced.cu' if _coalesced else 'native/agent_s_plus_learning.cu'))).read_text();code=('#define ENV_PERM '+','.join(map(str,environment_permutation))+'\n'+code) if environment_permutation is not None else code;kernel=cp.RawKernel(code,'learning_population',options=('--std=c++17','--fmad=false'))
 moves=r.moves
 if environment in ('lights-out-2x2','lights-out'):
  from .agent_z_environment import LightsOut
  world=LightsOut(environment=environment)
  moves=cp.asarray([world.actions[a] for a in sorted(world.actions)],dtype=cp.int32)
  code='#define SPLUS_LIGHTS_OUT 1\n'+code
  kernel=cp.RawKernel(code,'learning_population',options=('--std=c++17','--fmad=false'))
 if environment=='grid-2d':
  from .grid_2d_environment import Grid2D
  world=Grid2D()
  moves=cp.asarray([world.actions[a] for a in sorted(world.actions)],dtype=cp.int32)
  code='#define SPLUS_GRID_2D 1\n'+code
  kernel=cp.RawKernel(code,'learning_population',options=('--std=c++17','--fmad=false'))
 packed,layouts=pack_evidence(models) if _cooperative and _compact_evidence else (None,None)
 if packed is not None:
  code=f'#define SPLUS_COMPACT_EVIDENCE {packed.shape[1]}\n'+code
  kernel=cp.RawKernel(code,'learning_population',options=('--std=c++17','--fmad=false'))
 rng=cp.asarray(np.tile(np.asarray(random.Random(seed).getstate()[1],dtype=np.uint32)[:,None],(1,n)));perms=cp.asarray([m.permutation for m in models],dtype=cp.int32);ev=cp.asarray(packed if packed is not None else [m.evidence for m in models],dtype=cp.float64);counts=cp.asarray([m.evidence_count for m in models],dtype=cp.int32);updates=cp.empty(n,dtype=cp.int32);stats=cp.empty((n,13),dtype=cp.int32);gpu_tasks=cp.asarray(tasks,dtype=cp.int32)
 if _coalesced:ev=cp.ascontiguousarray(ev.reshape(n,576).T)
 extra=()
 if not _reference:
  support=cp.empty((n,r.tmax,24,2),dtype=cp.float64);prep=cp.RawKernel(code,'prepare_support',options=('--std=c++17','--fmad=false'));size=n*r.tmax*24;prep(((size+255)//256,),(256,),(np.int32(size),r.logits,support));extra=(support,)
 kernel((n,) if _cooperative else ((n+63)//64,),(32,) if _cooperative else (64,),(np.int32(n),gpu_tasks,np.int32(len(tasks)),rng,r.counts,r.regions,r.budgets,r.gplans,r.weights,r.expectations,r.gates,r.motor,moves,np.int32(r.tmax),np.int32(round_limit),stats,r.logits,perms,ev,counts,updates,np.float64(feedback_half_life))+extra)
 actual=cp.asnumpy(stats);perms=cp.asnumpy(perms);ev=cp.asnumpy(ev);ev=ev.T.reshape(n,24,24) if _coalesced else ev;counts=cp.asnumpy(counts);updates=cp.asnumpy(updates);names=('successes','rounds','emitted','actions','tested','correct','successful_actions','budget_failures','size_failures','unmapped_results','logical_beta_steps','pooled_arrivals','input_corrections');rows=[]
 decoded=unpack_evidence(ev,models,layouts) if layouts else ev.tolist()
 for i,v in enumerate(actual):
  row=dict(zip(names,map(int,v)));row.update(episodes=len(tasks),cover_updates=int(updates[i]),_cover_state=dict(permutation=perms[i].tolist(),evidence=decoded[i],evidence_count=int(counts[i])));rows.append(row)
 return rows

def adapted(model,row):
 from .agent_s_plus import AgentSPlus
 d=model.to_data();d.update(row['_cover_state']);p=d['permutation'];d.update(embedding=[[v[0]]+[v[j+1] for j in p] for v in model.base.embedding],expectations=[[v[j] for j in p] for v in model.base.expectations],adaptation='global');return AgentSPlus.from_data(d)
