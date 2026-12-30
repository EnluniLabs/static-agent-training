"""Independent-episode Maxwell selection with paired random streams.

Spatial wiring must be shared. Frozen replays factor activation logits into
a sum over current bits and a sum over desired bits. Both are accumulated
in float64. Direct mode keeps the unfactored summation as a parity check.
"""
from functools import lru_cache
from pathlib import Path
import random
import cupy as cp
import numpy as np
from .agent_s_frozen_resident import reduction_prefix
NATIVE=Path(__file__).resolve().parents[1]/"native"


@lru_cache(maxsize=8)
def compile_replay(qmax,direct):
 src=(NATIVE/"agent_s_plus_rgb332.cu").read_text()
 code=f"""#define SPLUS_EYES 1
#define SPLUS_DISTANCE 1
#define QMAX {qmax}
#define QQ {qmax}
#define SIGNAL_WIDTH 9600
#define GRID_SIZE 25
#define VIEW_WIDTH 4800
#define NREGIONS 12
"""+src[:src.index('__device__ bool at_target')]+(NATIVE/"maxwell_replay.cu").read_text()
 return cp.RawKernel(('#define DIRECT_DOT 1\n' if direct else '')+code,'fast_frozen',options=('--std=c++17','--fmad=false'))

def replay(models,wires,field,seed,move_cap,permutations=None,*,direct=False,per_episode=False):
 from .agent_s_plus_maxwell import wire_scene
 if not all((m.width,m.regions)==(9600,12) and len(m.ids)<=256 for m in models):
  raise ValueError("Expected Maxwell 9600x12 models with at most 256 pairs")
 n=len(models);qq=max(len(m.ids) for m in models);qq=(qq+31)//32*32
 tt=max(len(m.term_ids) for m in models)
 plans=np.zeros((n,qq,4),dtype=np.int32)
 weights=np.zeros((n,qq,9601))
 logits=np.zeros((n,tt,9600));gates=np.zeros((n,tt));motor=np.zeros((n,tt,6))
 for i,m in enumerate(models):
  q,s=len(m.ids),len(m.term_ids)
  plans[i,:q]=reduction_prefix(tuple(m.terms.values()),m.pair_terms,m.reduction_seed,m.ids,48*m.reduction_budget*65,m.max_nodes)
  weights[i,:q]=m.embedding;logits[i,:s]=m.expectations
  gates[i,:s]=np.asarray(m.mode_logits)[:,0]
  row=np.asarray(m.action_logits);motor[i,:s]=np.exp(row-row.max(axis=1,keepdims=True))
 def sigmoid(x):
  z=cp.exp(-cp.abs(x))
  return cp.where(x>=0,1/(1+z),z/(1+z))
 if permutations is not None:
  # Both activation and predicted bits index the fixed covering.
  for i,perm in enumerate(cp.asnumpy(permutations)):
   weights[i,:,1:]=weights[i,:,1:][:,perm]
   logits[i]=logits[i][:,perm]
 tasks,initial=field
 if not (1<=len(tasks)<=2000 and tasks.dtype==cp.int32 and tasks.shape==(len(tasks),2)
         and initial.shape==(648,150) and initial.dtype==cp.uint32 and 1<=move_cap<=64):
  raise ValueError('Invalid Maxwell replay data')
 order=np.asarray(wires,dtype=np.int32)
 if order.shape!=(n,9600) or not np.all(order==order[0]):
  raise ValueError('Replay requires shared wiring')
 scene=wire_scene(initial,order[:1]).reshape(648,300)
 i32=cp.int32
 stats=cp.empty((n,len(tasks),13),dtype=i32)
 w=cp.asarray(weights).transpose(0,2,1).copy()
 if direct:
  table=cp.empty(0)
 else:
  bits=((scene[:,:,None]>>cp.arange(32,dtype=cp.uint32))&1)
  x=bits.reshape(648,2,400,12).transpose(1,3,0,2).astype(cp.float64,order='C')
  wt=w[:,1:].reshape(n,2,400,12,qq).transpose(0,1,3,2,4).copy()
  # Matrix multiply all individual rows over the same camera views.
  table=cp.empty((n,2,12,648,qq),dtype=cp.float64)
  for side in range(2):
   for r in range(12):
    cp.matmul(x[side,r],wt[:,side,r],out=table[:,side,r])
 stream=random.Random(seed)
 keys=cp.asarray([stream.getrandbits(64) for _ in range(len(tasks))],dtype=cp.uint64)
 args=(cp.ascontiguousarray(tasks),i32(len(tasks)),scene,i32(0),
       cp.asarray([len(m.ids) for m in models],dtype=i32),
       cp.asarray([m.reduction_budget for m in models],dtype=i32),
       cp.asarray(plans),w,sigmoid(cp.asarray(logits)),sigmoid(cp.asarray(gates)),cp.asarray(motor),
       i32(tt),stats,keys,i32(move_cap),table)
 compile_replay(qq,direct)((n,len(tasks)),(384,),args)
 return stats.get() if per_episode else stats.sum(axis=1,dtype=cp.int32).get()

def adapt_rank(shortlist,members,wires,field,seed,cap,grounding,values):
    """Rank finalists by task performance after a disjoint learning episode.

    All start from identity. Only their frozen replays use the fitted
    permutation. No lifetime information is inserted in the offspring.
    """
    from time import monotonic
    from .agent_s_plus_rgb332 import scores
    from .agent_s_plus_maxwell import wire_scene
    start=monotonic()
    tasks,scene=field
    if not shortlist or tuple(grounding) in set(map(tuple,tasks.get().tolist())):
        raise ValueError('Use a separate episode for covering adaptation')
    selected=[members[i][0] for i in shortlist]
    orders=[wires[i] for i in shortlist]
    perms=[]
    for i in range(0,len(selected),8):
        batch=selected[i:i+8]
        adapted_field=(cp.asarray([grounding],dtype=cp.int32),wire_scene(scene,orders[i:i+8]))
        _,cover=scores(batch,adapted_field,seed+':ground',learning=True,retain=True,
                       eyes=True,move_cap=cap,episode_chunk=1)
        perms.append(cover[0].copy())
        del cover
    permutations=cp.concatenate(perms)
    scores_after=replay(selected,orders,field,seed,cap,permutations)
    order=sorted(range(len(shortlist)),key=lambda i:-scores_after[i,0])
    denom=len(tasks)*1e6
    rows=[dict(index=int(k),before=float(values[k,0]/denom),
               after=float(scores_after[i,0]/denom)) for i,k in enumerate(shortlist)]
    return [shortlist[i] for i in order],dict(selection_adapted=True,shortlist=rows,
           adapted_train=rows[order[0]]['after'],selection_seconds=monotonic()-start)
