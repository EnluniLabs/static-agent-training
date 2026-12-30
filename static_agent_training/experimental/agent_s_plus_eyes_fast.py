"""Frozen 9600-bit Maxwell evaluation, preserving the raw MT19937 draw stream.

For each simultaneous activation, one warp per region reads the same field.
Region draws are assigned in original order. Shared MT words are random-access.
Prediction comparisons may exit on the first discrepancy, but the draw offset
always advances by 9600. Lifetime learning still uses the standard CUDA solver.
"""
from functools import lru_cache
from pathlib import Path
import random
import cupy as cp
import numpy as np
from .agent_s_frozen_resident import reduction_prefix
NATIVE=Path(__file__).resolve().parents[1]/"native"


@lru_cache(maxsize=8)
def compile_fast(qmax):
 src=(NATIVE/"agent_s_plus_rgb332.cu").read_text()
 code=f"""#define SPLUS_EYES 1
#define SPLUS_DISTANCE 1
#define QMAX {qmax}
#define QQ {qmax}
#define SIGNAL_WIDTH 9600
#define GRID_SIZE 25
#define VIEW_WIDTH 4800
#define NREGIONS 12
"""+src[:src.index('__device__ bool at_target')]+(NATIVE/"agent_s_plus_eyes_fast.cu").read_text()
 return tuple(cp.RawKernel(code,name,options=('--std=c++17','--fmad=false')) for name in ('mt','fast_frozen'))
def fast(models,wires,field,seed,move_cap,permutations=None):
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
 scene=field[1] if wires is None else wire_scene(field[1],wires[:1] if all(x==wires[0] for x in wires) else wires)
 i32=cp.int32
 stats=cp.zeros((n,13),dtype=i32)
 args=(field[0],i32(len(field[0])),scene,i32(0 if len(scene)==1 else 648*300),cp.asarray([len(m.ids) for m in models],dtype=i32),cp.asarray([m.reduction_budget for m in models],dtype=i32),cp.asarray(plans),cp.asarray(weights).transpose(0,2,1).copy(),sigmoid(cp.asarray(logits)),sigmoid(cp.asarray(gates)),cp.asarray(motor),i32(tt),stats)
 mt,k=compile_fast(qq)
 seed_words=cp.asarray(random.Random(seed).getstate()[1],dtype=cp.uint32)
 # Bounded scratch, never truncate an evaluation. Replay the same stream
 # with a larger allocation or let the caller use the reference evaluator.
 cap=min(384000000,max(1024,len(field[0])*1300000))
 while True:
  draws=cp.empty(2*cap,dtype=cp.uint32)
  mt((1,),(224,),(seed_words,draws,i32(2*cap)))
  k((n,),(384,),args+(draws,i32(cap),i32(move_cap)))
  res=stats.get()
  del draws
  if np.all(res[:,0]>=0):return res
  if cap>=384000000:return None
  cap=min(384000000,cap*2)
