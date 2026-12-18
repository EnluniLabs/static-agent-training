"""Opt-in native standalone S+ evidence clocks; baseline remains unchanged."""
import ctypes as c,hashlib,subprocess,tempfile,math
from functools import lru_cache
from pathlib import Path
from .agent_s_plus_kernels import library as baseline,evaluate_native
@lru_cache(maxsize=1)
def library():
 folder=Path(__file__).resolve().parents[1]/'native';names=['evaluate_agent_s_plus_clock.cpp','evaluate_agent_s.cpp','evaluate_agent_z.cpp','agent_s_learning.hpp','agent_s_grid_2d.hpp'];digest=hashlib.sha256(b''.join((folder/n).read_bytes() for n in names)).hexdigest()[:24];cache=Path.home()/'.cache/static-agent-training';cache.mkdir(parents=True,exist_ok=True);target=cache/f'splus-clock-{digest}.so'
 if not target.exists():
  with tempfile.TemporaryDirectory(dir=cache) as tmp:
   out=Path(tmp)/target.name;r=subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(folder/names[0]),'-o',str(out)],capture_output=True,text=True)
   if r.returncode:raise RuntimeError(r.stderr)
   out.replace(target)
 lib=c.CDLL(str(target));lib.sp_evaluate.argtypes=baseline().sp_evaluate.argtypes;lib.sp_evaluate.restype=c.c_int;lib.sp_prediction_stats.argtypes=baseline().sp_prediction_stats.argtypes;lib.spc_setup.argtypes=[c.c_int,c.c_double,c.c_double];return lib

def evaluate(model,tasks,*,seed=0,clock='permanent',half_life=1000,feedback_half_life=10000,chains_per_region=1):
 if clock not in ('permanent','global','local') or any(not math.isfinite(v) or v<=0 for v in [half_life,feedback_half_life]):raise ValueError('Invalid clock')
 from .agent_s import validate_evaluation
 tasks=tuple(validate_evaluation(model.base,tuple(tasks),'off',.05,64));lib=library();lib.spc_setup({'permanent':0,'global':1,'local':2}[clock],half_life,feedback_half_life)
 return evaluate_native(model,tasks,seed=seed,learning='global',rate=.05,round_limit=64,trace=False,environment_permutation=list(range(model.width)),native_library=lib,chains_per_region=chains_per_region)
