"""GPU-resident S+ global covering learning with local feedback decay."""
import random,time
from pathlib import Path
from .oriented_light_grid import PIXEL_CONTRAST, PIXEL_PAIRS, PIXEL_EVOLVED, HORIZONTAL_PIXEL, LAMP_PIXEL, LAMP_PAIRED, LAMP_ACTIONS, PIXEL_REGION_WORLDS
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

def scores(models,tasks,*,seed,feedback_half_life=10000,round_limit=64,_reference=False,_coalesced=False,_cached_costs=None,_cooperative=None,_continue_state=False,environment_permutation=None,chains_per_region=1,environment="original",_compact_evidence=True,learning=True,freeze_goal_cover=False,cross_region_cover=False,view_trace=False,presented_goals=None,move_cap=12):
 if type(move_cap)!=int or move_cap<1 or (move_cap!=12 and environment not in (PIXEL_EVOLVED,LAMP_PIXEL,LAMP_PAIRED)):
  raise ValueError('Custom move caps require the evolved pixel world')
 if view_trace and round_limit>100:raise ValueError('Trace packing requires at most 100 rounds')
 if view_trace and environment not in ('light-grid-oriented','light-grid-oriented-views','light-grid-oriented-eyes','light-grid-oriented-pixels',*PIXEL_REGION_WORLDS):
  raise ValueError('View traces require oriented light')
 if presented_goals is not None and (not view_trace or learning):
  raise ValueError('Goal substitution is a frozen evaluation diagnostic only')
 if environment_permutation is not None:
  from .agent_s_plus import validate_permutation
  environment_permutation=validate_permutation(environment_permutation,24)
  if _cooperative is False or _reference or _coalesced:raise ValueError('Rewired learning requires cooperative kernel')
  _cooperative=True
 if _cooperative is None:_cooperative=not (_reference or _coalesced or _cached_costs is not None)
 if _cached_costs is None:_cached_costs=not (_reference or _coalesced)
 if environment not in ('original','lights-out-2x2','lights-out','grid-2d','light-grid','light-grid-difference','light-grid-oriented','light-grid-oriented-views','light-grid-oriented-eyes','light-grid-oriented-pixels',*PIXEL_REGION_WORLDS,'light-grid-48') or (environment!='original' and not _cooperative):
  raise ValueError('Grid and puzzle environments require cooperative CUDA')
 if cross_region_cover and (environment!='light-grid' or not freeze_goal_cover or not _cooperative):raise ValueError('Cross-region cover requires 24-bit light-grid GPU learning with frozen goal')
 if freeze_goal_cover and environment not in ('light-grid','light-grid-difference','light-grid-48'):raise ValueError('Frozen goal covering requires the light-grid interface')
 models=list(models);tasks=tuple(tasks)
 if environment in ('light-grid','light-grid-difference','light-grid-oriented','light-grid-oriented-views','light-grid-oriented-eyes','light-grid-oriented-pixels',*PIXEL_REGION_WORLDS,'light-grid-48'):
  from .light_sensor_grid import SIZE
  if any(not (0<=start<(4*SIZE*SIZE if environment in ('light-grid-oriented','light-grid-oriented-views','light-grid-oriented-eyes','light-grid-oriented-pixels',*PIXEL_REGION_WORLDS) else SIZE*SIZE) and 0<=goal<(4*SIZE*SIZE if environment in ('light-grid-oriented','light-grid-oriented-views','light-grid-oriented-eyes','light-grid-oriented-pixels',*PIXEL_REGION_WORLDS) else SIZE*SIZE)) for start,goal in tasks):
   raise ValueError('Invalid light-grid task')
 if environment=='grid-2d':
  from .grid_2d_environment import decode
  for start,goal in tasks:
   decode(start);decode(goal)
 if environment in ('lights-out-2x2','lights-out'):
  from ..lights_out import solutions
  if any(start==0 or start not in solutions(environment) or goal!=0 for start,goal in tasks):
   raise ValueError('Expected nonzero Lights Out boards targeting zero')
 if environment in ('light-grid','light-grid-difference','light-grid-oriented','light-grid-oriented-views','light-grid-oriented-eyes','light-grid-oriented-pixels',*PIXEL_REGION_WORLDS,'light-grid-48') and (len({m.base.action_count for m in models})!=1 or models[0].base.action_count not in (9,12)):raise ValueError('Light grid requires a uniform nine- or twelve-action alphabet')
 if environment in ('light-grid-oriented','light-grid-oriented-views','light-grid-oriented-eyes','light-grid-oriented-pixels',*PIXEL_REGION_WORLDS) and any(m.base.action_count!=12 for m in models):raise ValueError('Oriented light grid requires twelve relative actions')
 if not models or not tasks or feedback_half_life<=0:raise ValueError('Nonempty models/tasks and positive half life required')
 if any(m.width!=(36 if environment==LAMP_PAIRED else 48 if environment=='light-grid-48' else 24) or (environment not in ('light-grid-48',LAMP_PAIRED) and not m.balanced_input) or (not _continue_state and (m.adaptation!='none' or m.evidence_count)) or (_continue_state and m.adaptation not in ('none','global')) for m in models):raise ValueError('Evolutionary GPU lifetimes start from inherited unadapted balanced 24-bit coverings')
 if environment in PIXEL_REGION_WORLDS and environment not in (PIXEL_EVOLVED,HORIZONTAL_PIXEL,LAMP_PIXEL,LAMP_PAIRED) and any(m.regions!=(3 if environment==PIXEL_PAIRS else 6) for m in models):
  raise ValueError('Pixel layout and sensory region count disagree')
 if type(chains_per_region) is not int or not 1<=chains_per_region<=(24 if environment in ('light-grid','light-grid-difference','light-grid-oriented','light-grid-oriented-views','light-grid-oriented-eyes','light-grid-oriented-pixels',*PIXEL_REGION_WORLDS,'light-grid-48') else 16)//max(m.regions for m in models):
  raise ValueError('Expected at most sixteen live slots')
 if chains_per_region!=1 and not _cooperative:
  raise ValueError('Expanded activation requires the cooperative original-world kernel')
 from .agent_s_plus import AgentSPlus
 execution_models=[AgentSPlus(m.base) for m in models] if _continue_state else models
 if environment in ('light-grid-48',LAMP_PAIRED):
  from .agent_s_plus_light48_resident import ResidentLight48
  r=ResidentLight48(execution_models,round_limit=round_limit,budget_bounds=[m.regions*chains_per_region*m.base.reduction_budget*(round_limit+1) for m in execution_models])
 else:
  r=ResidentFrozen(execution_models,round_limit=round_limit,budget_bounds=[m.regions*chains_per_region*m.base.reduction_budget*(round_limit+1) for m in execution_models])
 if environment in (PIXEL_EVOLVED,HORIZONTAL_PIXEL,LAMP_PIXEL,LAMP_PAIRED) and any(m.sensory_wiring is None or not 1<=m.regions<=6 for m in models):raise ValueError('Missing evolved sensory layout')
 n=len(models);code=f'#define MOVE_CAP {move_cap}\n#define QMAX {r.qmax}\n#define REGMAX {r.rmax*chains_per_region}\n#define CHAINS_PER_REGION {chains_per_region}\n#define TRACE 0\n'+((Path(__file__).resolve().parents[2]/'research/re_representation/agent_s_plus_learning_reference.cu') if _reference else (Path(__file__).resolve().parents[1]/('native/agent_s_plus_learning_cooperative.cu' if _cooperative else 'native/agent_s_plus_learning_cached_costs.cu' if _cached_costs else 'native/agent_s_plus_learning_coalesced.cu' if _coalesced else 'native/agent_s_plus_learning.cu'))).read_text();code=('#define ENV_PERM '+','.join(map(str,environment_permutation))+'\n'+code) if environment_permutation is not None else code;kernel=cp.RawKernel(code,'learning_population',options=('--std=c++17','--fmad=false'))
 moves=r.moves
 if environment in ('lights-out-2x2','lights-out'):
  from .agent_z_environment import LightsOut
  world=LightsOut(environment=environment)
  moves=cp.asarray([world.actions[a] for a in sorted(world.actions)],dtype=cp.int32)
  code='#define SPLUS_LIGHTS_OUT 1\n'+code
  kernel=cp.RawKernel(code,'learning_population',options=('--std=c++17','--fmad=false'))
 if environment in ('light-grid','light-grid-difference','light-grid-oriented','light-grid-oriented-views','light-grid-oriented-eyes','light-grid-oriented-pixels',*PIXEL_REGION_WORLDS,'light-grid-48'):
  from .grid_2d_environment import Grid2D
  if environment=='light-grid-48':
   from .light_sensor_grid_48 import measurements
  elif environment in ('light-grid-oriented','light-grid-oriented-views','light-grid-oriented-eyes','light-grid-oriented-pixels',*PIXEL_REGION_WORLDS):
   from .oriented_light_grid import measurements, tuned_eye_measurements, pixel_eye_measurements
   if environment=='light-grid-oriented-eyes': measurements=tuned_eye_measurements
   if environment in (LAMP_PIXEL,LAMP_PAIRED):
    from .oriented_light_grid import reflected_pixel_measurements
    measurements=reflected_pixel_measurements
   if environment in ('light-grid-oriented-pixels',*PIXEL_REGION_WORLDS) and environment not in (LAMP_PIXEL,LAMP_PAIRED): measurements=pixel_eye_measurements
  else:
   from .light_sensor_grid import measurements
  world=Grid2D()
  from .light_sensor_grid import MOVEMENT_VECTORS,physical_action_codes
  if models[0].base.action_count==9:
   from .grid_2d_environment import VECTORS
   moves=cp.asarray([((VECTORS[world.actions[bytes([112+i])]][0]+5)*11+VECTORS[world.actions[bytes([112+i])]][1]+5) for i in range(9)],dtype=cp.int32)
   code='#define SPLUS_LIGHT_GRID_LEGACY9 1\n'+code
  elif environment in ('light-grid-oriented','light-grid-oriented-views','light-grid-oriented-eyes','light-grid-oriented-pixels',*PIXEL_REGION_WORLDS):
   moves=cp.asarray(physical_action_codes(),dtype=cp.int32)
  else:
   moves=cp.asarray([((MOVEMENT_VECTORS[code][0]+5)*11+MOVEMENT_VECTORS[code][1]+5) for code in physical_action_codes()],dtype=cp.int32)
  if environment=='light-grid-48':
   code=(Path(__file__).resolve().parents[1]/'native/agent_s_plus_learning_light48.cu').read_text()
   code=f'#define MOVE_CAP {move_cap}\n#define QMAX {r.qmax}\n#define REGMAX {r.rmax*chains_per_region}\n#define CHAINS_PER_REGION {chains_per_region}\n#define TRACE 0\n'+code
  code='#define LIGHT_VALUES '+','.join(map(str,measurements()))+'\n#define SPLUS_LIGHT_GRID 1\n'+code
  if environment in ('light-grid-difference','light-grid-oriented','light-grid-oriented-eyes','light-grid-oriented-pixels',*PIXEL_REGION_WORLDS):code='#define SPLUS_LIGHT_DELTA 1\n'+code
  if environment in ('light-grid-oriented','light-grid-oriented-views','light-grid-oriented-eyes','light-grid-oriented-pixels',*PIXEL_REGION_WORLDS):code='#define SPLUS_LIGHT_ORIENTED 1\n'+code
  if environment in ('light-grid-oriented-pixels',*PIXEL_REGION_WORLDS):code='#define SPLUS_LIGHT_PIXELS 1\n'+code
  if environment in PIXEL_REGION_WORLDS:code='#define SPLUS_LIGHT_PIXEL_REGIONS 1\n'+code
  if environment==LAMP_PAIRED:
   code='#define SPLUS_PAIRED_VIEWS 1\n#define SIGNAL_WIDTH 36\n'+code
  if environment==PIXEL_PAIRS:code='#define SPLUS_PIXEL_PAIRS 1\n'+code
  if environment==PIXEL_CONTRAST:code='#define SPLUS_PIXEL_CONTRAST 1\n'+code
  if any(m.protected_pairs for m in models):
   if environment!=PIXEL_EVOLVED:
    raise ValueError('Protected horizontal specialists require the evolved pixel environment')
   # Keep the original horizontal motor distribution on canonical specialist terms.
   lateral=np.array([c>=8 for c in physical_action_codes()])
   protected=np.zeros((n,r.tmax),dtype=bool)
   for i,m in enumerate(models):
    if m.protected_pairs:
     protected[i,:len(m.term_ids)]=[t in m.protected_terms for t in m.term_ids]
   mask=cp.asarray(protected)[:,:,None] & ~cp.asarray(lateral)[None,None,:]
   r.motor=cp.where(mask,0.,r.motor)
  if environment in (HORIZONTAL_PIXEL,LAMP_PIXEL,LAMP_PAIRED):
   if environment==HORIZONTAL_PIXEL and any(not (0<=a<81 and 0<=b<81 and a//9==b//9) for a,b in tasks):
    raise ValueError('Expected horizontal north-facing tasks')
   enabled=LAMP_ACTIONS if environment in (LAMP_PIXEL,LAMP_PAIRED) else (8,9,10,11)
   lateral=[i for i,c in enumerate(physical_action_codes()) if c in enabled]
   moves[:4]=moves[lateral]
   for i,m in enumerate(models):
    logits=cp.asarray(m.base.action_logits,dtype=cp.float64)[:,lateral]
    r.motor[i,:len(m.term_ids),:4]=cp.exp(logits-logits.max(axis=1,keepdims=True))
   code='#define SPLUS_HORIZONTAL_ONLY 1\n'+code
  if environment in (PIXEL_EVOLVED,HORIZONTAL_PIXEL,LAMP_PIXEL,LAMP_PAIRED):
   code='#define SPLUS_EVOLVED_WIRING 1\n'+code
   wiring=cp.asarray([m.sensory_wiring for m in models],dtype=cp.int32)
   moves=cp.concatenate((moves,wiring.ravel()))
  if cross_region_cover:code='#define SPLUS_CROSS_REGION_COVER 1\n'+code
  if freeze_goal_cover:code='#define SPLUS_FREEZE_GOAL_COVER 1\n'+code
  kernel=cp.RawKernel(code,'learning_population',options=('--std=c++17','--fmad=false'))
 if environment=='grid-2d':
  from .grid_2d_environment import Grid2D
  world=Grid2D()
  moves=cp.asarray([world.actions[a] for a in sorted(world.actions)],dtype=cp.int32)
  code='#define SPLUS_GRID_2D 1\n'+code
  kernel=cp.RawKernel(code,'learning_population',options=('--std=c++17','--fmad=false'))
 if view_trace:
  code='#define SPLUS_VIEW_TRACE 1\n'+code
  kernel=cp.RawKernel(code,'learning_population',options=('--std=c++17','--fmad=false'))
 if not learning:
  code='#define SPLUS_FROZEN 1\n'+code
  kernel=cp.RawKernel(code,'learning_population',options=('--std=c++17','--fmad=false'))
 packed,layouts=pack_evidence(models) if _cooperative and _compact_evidence and not cross_region_cover else (None,None)
 if packed is not None:
  code=f'#define SPLUS_COMPACT_EVIDENCE {packed.shape[1]}\n'+code
  kernel=cp.RawKernel(code,'learning_population',options=('--std=c++17','--fmad=false'))
 rng=cp.asarray(np.tile(np.asarray(random.Random(seed).getstate()[1],dtype=np.uint32)[:,None],(1,n)));perms=cp.asarray([m.permutation for m in models],dtype=cp.int32);ev=cp.asarray(packed if packed is not None else [m.evidence for m in models],dtype=cp.float64);counts=cp.asarray([m.evidence_count for m in models],dtype=cp.int32);updates=cp.empty(n,dtype=cp.int32);stats=cp.empty((n,13),dtype=cp.int32);gpu_tasks=cp.asarray(tasks,dtype=cp.int32)
 if view_trace:
  stimulus=[g for _,g in tasks] if presented_goals is None else list(presented_goals)
  if len(stimulus)!=len(tasks) or any(type(g)!=int or not 0<=g<324 for g in stimulus):
   raise ValueError('One valid stimulus per oriented task is required')
  gpu_tasks=cp.concatenate((gpu_tasks.ravel(),cp.asarray(stimulus,dtype=cp.int32)))
  stats=cp.full(n*(13+move_cap*len(tasks)),-1,dtype=cp.int32)
 if _coalesced:ev=cp.ascontiguousarray(ev.reshape(n,576).T)
 extra=()
 if not _reference:
  width=models[0].width
  support=cp.empty((n,r.tmax,width,2),dtype=cp.float64);prep=cp.RawKernel(code,'prepare_support',options=('--std=c++17','--fmad=false'));size=n*r.tmax*width;prep(((size+255)//256,),(256,),(np.int32(size),r.logits,support));extra=(support,)
 kernel((n,) if _cooperative else ((n+63)//64,),(32,) if _cooperative else (64,),(np.int32(n),gpu_tasks,np.int32(len(tasks)),rng,r.counts,r.regions,r.budgets,r.gplans,r.weights,r.expectations,r.gates,r.motor,moves,np.int32(r.tmax),np.int32(round_limit),stats,r.logits,perms,ev,counts,updates,np.float64(feedback_half_life))+extra)
 actual=cp.asnumpy(stats);perms=cp.asnumpy(perms);ev=cp.asnumpy(ev);ev=ev.T.reshape(n,24,24) if _coalesced else ev;counts=cp.asnumpy(counts);updates=cp.asnumpy(updates);names=('successes','rounds','emitted','actions','tested','correct','successful_actions','budget_failures','size_failures','unmapped_results','logical_beta_steps','pooled_arrivals','input_corrections');rows=[]
 if view_trace:
  trace=actual[n*13:].reshape(n,len(tasks),move_cap)
  actual=actual[:n*13].reshape(n,13)
 decoded=unpack_evidence(ev,models,layouts) if layouts else ev.tolist()
 for i,v in enumerate(actual):
  row=dict(zip(names,map(int,v)));row.update(episodes=len(tasks),cover_updates=int(updates[i]),_cover_state=dict(permutation=perms[i].tolist(),evidence=decoded[i],evidence_count=int(counts[i]),**({'cross_region_cover':True} if cross_region_cover else {})));rows.append(row)
  if view_trace:row["view_trace"]=trace[i]
 return rows

def adapted(model,row):
 from .agent_s_plus import AgentSPlus
 d=model.to_data();d.update(row['_cover_state']);d['cross_region_cover']=row['_cover_state'].get('cross_region_cover',False);p=d['permutation'];d.update(embedding=[[v[0]]+[v[j+1] for j in p] for v in model.base.embedding],expectations=[[v[j] for j in p] for v in model.base.expectations],adaptation='global');return AgentSPlus.from_data(d)
