"""Isolated dense-math feasibility probe, not a GPU agent evaluator."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import time,json,sys
from pathlib import Path
import numpy as np

def run(out):
 out=Path(out);rows=[]
 try:
  import cupy as cp
  rng=np.random.default_rng(77)
  for batch in [1,100,1000]:
   x=rng.integers(0,2,size=(batch,500,25)).astype(np.float64);w=rng.normal(size=(batch,25,32))
   def cpu():
    a=x@w;a-=a.max(axis=-1,keepdims=True);np.exp(a,out=a);a/=a.sum(axis=-1,keepdims=True);return a
   t=time.perf_counter();gx=cp.asarray(x);gw=cp.asarray(w);cp.cuda.Stream.null.synchronize();transfer=time.perf_counter()-t
   def gpu():
    a=gx@gw;a-=a.max(axis=-1,keepdims=True);cp.exp(a,out=a);a/=a.sum(axis=-1,keepdims=True);return a
   reference=cpu();gpu();cp.cuda.Stream.null.synchronize();ct=[];gt=[]
   for _ in range(3):
    t=time.perf_counter();reference=cpu();ct.append(time.perf_counter()-t)
    t=time.perf_counter();value=gpu();cp.cuda.Stream.null.synchronize();gt.append(time.perf_counter()-t)
   actual=cp.asnumpy(value);np.testing.assert_allclose(actual,reference,rtol=1e-11,atol=1e-12)
   row=dict(batch_agents=batch,episodes=500,anchors=32,features=25,cpu_seconds=min(ct),gpu_resident_seconds=min(gt),upload_seconds=transfer,max_absolute_error=float(np.max(np.abs(actual-reference))),dense_speedup=min(ct)/min(gt));rows.append(row);print(row,flush=True)
   del x,w,gx,gw,actual,reference,value;cp.get_default_memory_pool().free_all_blocks()
  result=dict(status='completed',scope='isolated float64 batched logits and softmax; excludes AST reduction, sampling, environment, transfers per round, checkpoints; NOT end-to-end agent speedup',rows=rows)
 except Exception as e:result=dict(status='unavailable',error=repr(e),rows=rows)
 (out/'gpu-dense-feasibility.json').write_text(json.dumps(result,indent=2));print(result['status'])
if __name__=='__main__':run(sys.argv[1])
