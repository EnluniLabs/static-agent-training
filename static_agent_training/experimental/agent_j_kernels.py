"""Agent J native CPU execution; no Python agent evaluator."""
import ctypes as c,hashlib,subprocess,tempfile
from functools import lru_cache
from pathlib import Path
from .agent_s_kernels import model_buffers
from .agent_s_plus_kernels import I,U,D

@lru_cache(maxsize=1)
def library():
 from .agent_s_plus_kernels import library as plus_library
 from .agent_s_bridge_kernels import kernel
 folder=Path(__file__).resolve().parents[1]/'native';names=['evaluate_agent_j.cpp','evaluate_agent_s_plus.cpp','evaluate_agent_s_bridge.cpp','evaluate_agent_s.cpp','evaluate_agent_z.cpp','agent_s_learning.hpp','agent_s_grid_2d.hpp'];digest=hashlib.sha256(b''.join((folder/n).read_bytes() for n in names)).hexdigest()[:24];cache=Path.home()/'.cache/static-agent-training';cache.mkdir(parents=True,exist_ok=True);target=cache/f'agent-j-{digest}.so'
 if not target.exists():
  with tempfile.TemporaryDirectory(dir=cache) as d:
   out=Path(d)/target.name;r=subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(folder/names[0]),'-o',str(out)],capture_output=True,text=True)
   if r.returncode:raise RuntimeError(r.stderr)
   out.replace(target)
 lib=c.CDLL(str(target));lib.sp_evaluate.argtypes=plus_library().sp_evaluate.argtypes;lib.sp_evaluate.restype=c.c_int;lib.sp_prediction_stats.argtypes=[D,I];lib.sp_prediction_stats.restype=None;lib.sb_evaluate.argtypes=kernel().argtypes;lib.sb_evaluate.restype=c.c_int;lib.j_links.argtypes=[I,I];lib.j_links.restype=None;lib.j_clear_links.argtypes=[];lib.j_clear_links.restype=None
 lib.j_normal_forms.argtypes=[c.c_int]*3+[I]*3+[U]+[c.c_int]*2+[c.c_void_p,c.c_int]+[I]*3;lib.j_normal_forms.restype=c.c_int;return lib

def normal_forms(model):
 count,ast,roots,pairs,states=model_buffers(model);n=len(model.ids);capacity=n*model.max_nodes*8;output=c.create_string_buffer(capacity);offsets=(c.c_int*n)();lengths=(c.c_int*n)();status=(c.c_int*n)();rc=library().j_normal_forms(count,len(model.term_ids),n,ast,roots,pairs,states,model.reduction_budget,model.max_nodes,output,capacity,offsets,lengths,status)
 if rc:raise RuntimeError('Native J normal-form discovery failed')
 def decode(raw):
  offset=0
  def read():
   nonlocal offset
   tag=raw[offset];offset+=1
   if tag==118:
    value=0;shift=0
    while True:
     byte=raw[offset];offset+=1;value|=(byte&127)<<shift
     if byte<128:return ('var',value)
     shift+=7
   if tag==108:return ('abs',read())
   if tag==97:return ('app',read(),read())
   raise ValueError('Invalid native lambda encoding')
  result=read();assert offset==len(raw);return result
 return [decode(output.raw[o:o+n]) if n else None for o,n in zip(offsets,lengths)],list(status)

def evaluate_native(model,tasks,**kwargs):
 from .agent_s_plus_kernels import evaluate_native as evaluate
 lib=library();links=(c.c_int*len(model.ids))(*model.successor_indices);pair_terms=model_buffers(model.base)[3];lib.j_clear_links();lib.j_links(pair_terms,links)
 try:return evaluate(model,tasks,native_library=lib,**kwargs)
 finally:lib.j_clear_links()
