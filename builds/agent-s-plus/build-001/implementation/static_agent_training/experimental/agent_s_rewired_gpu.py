"""Frozen resident GPU evaluator with the external number-line sensor permutation."""
from pathlib import Path
import cupy as cp
from .agent_s_frozen_resident import ResidentFrozen
from .agent_s_plus import validate_permutation
class RewiredResidentFrozen(ResidentFrozen):
 def __init__(self,models,permutation,**kwargs):
  self.environment_permutation=validate_permutation(permutation,24);super().__init__(models,**kwargs)
 def kernel(self,trace):
  if trace not in self.kernels:
   code=f'#define QMAX {self.qmax}\n#define REGMAX {self.rmax}\n#define TRACE {int(trace)}\n#define ENV_PERM '+','.join(map(str,self.environment_permutation))+'\n'+(Path(__file__).resolve().parents[1]/'native/agent_s_frozen_rewired.cu').read_text();k=cp.RawKernel(code,'lifetime',options=('--std=c++17','--fmad=false'));k.compile();self.kernels[trace]=k
  return self.kernels[trace]
