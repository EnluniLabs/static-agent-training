"""Persistent native CPU bridge session; Python handles buffers and UI transport only."""
import ctypes as c,hashlib,random,subprocess,tempfile
from functools import lru_cache
from pathlib import Path
from .agent_s_bridge_kernels import Bank,Trace,flat,I,U,D
from .agent_s_kernels import model_buffers
from .agent_s_bridge import AgentSBridge,identity
from .agent_s import AgentS
from .grid_2d_environment import Grid2D,decode

@lru_cache(maxsize=1)
def library():
 folder=Path(__file__).resolve().parents[1]/'native';names=['agent_s_bridge_live.cpp','evaluate_agent_s_bridge.cpp','evaluate_agent_s.cpp','evaluate_agent_z.cpp','agent_s_learning.hpp','agent_s_grid_2d.hpp'];digest=hashlib.sha256(b''.join((folder/n).read_bytes() for n in names)).hexdigest()[:24];cache=Path.home()/'.cache/static-agent-training';cache.mkdir(parents=True,exist_ok=True);target=cache/f's-grid-live-{digest}.so'
 if not target.exists():
  with tempfile.TemporaryDirectory(dir=cache) as tmp:
   output=Path(tmp)/target.name;r=subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(folder/'agent_s_bridge_live.cpp'),'-o',str(output)],capture_output=True,text=True)
   if r.returncode:raise RuntimeError(r.stderr)
   output.replace(target)
 lib=c.CDLL(str(target));lib.sgl_create.argtypes=[c.c_int,c.POINTER(Bank),c.POINTER(Bank),D,U,I,c.c_int,c.c_int,c.c_double,c.c_int];lib.sgl_create.restype=c.c_void_p;lib.sgl_step.argtypes=[c.c_void_p,c.POINTER(Trace)];lib.sgl_step.restype=c.c_int
 for name in ['sgl_goal','sgl_position']:
  f=getattr(lib,name);f.argtypes=[c.c_void_p,c.c_int];f.restype=c.c_int
 lib.sgl_state.argtypes=[c.c_void_p,I];lib.sgl_state.restype=None;lib.sgl_destroy.argtypes=[c.c_void_p];lib.sgl_destroy.restype=None;return lib

class LiveBridge:
 def __init__(self,model,*,start=24,goal=40,seed=11,rate=.05,continuous=False):
  decode(start)
  if goal is not None:decode(goal)
  if model.width!=24:raise ValueError('Live grid requires a 24-bit bridge')
  self.model=AgentSBridge.from_data(model.to_data());self.goal=goal;self.keep=[];self.buffers=[];self.rate=rate;self.continuous=continuous
  def bank(m):
   n,ast,roots,pairs,states=model_buffers(m);emb=flat(m.embedding);out=flat(m.expectations);g=flat(m.mode_logits);motor=flat(m.action_logits);self.keep.extend([ast,roots,pairs,states,emb,out,g,motor]);self.buffers.append((emb,out));return Bank(n,len(m.term_ids),len(m.ids),m.regions,m.reduction_budget,m.max_nodes,ast,roots,pairs,states,emb,out,g,motor)
  self.parents=(Bank*len(model.parents))(*(bank(p) for p in model.parents));self.core=bank(model.core);self.routes=flat(model.target_logits);self.rng=(c.c_uint32*625)(*random.Random(seed).getstate()[1]);w=Grid2D();self.moves=(c.c_int*9)(*(w.actions[k] for k in sorted(w.actions)));self.lib=library();self.ptr=self.lib.sgl_create(len(model.parents),self.parents,c.byref(self.core),self.routes,self.rng,self.moves,start,-1 if goal is None else goal,rate,int(continuous))
  if not self.ptr:raise RuntimeError('Native live session creation failed')
 def close(self):
  if getattr(self,'ptr',None):self.lib.sgl_destroy(self.ptr);self.ptr=None
 def __del__(self):self.close()
 def step(self):
  records=(Trace*9)();n=self.lib.sgl_step(self.ptr,records)
  if n<0:raise RuntimeError('Native live step failed')
  events=[]
  for e in records[:n]:
   model=self.model.core if e.bank<0 else self.model.parents[e.bank]
   events.append(dict(episode=e.episode,round=e.round,kind='internal' if e.bank<0 else 'inherited',bank=e.bank,region=e.region,pair=model.ids[e.pair],result=model.term_ids[e.result] if e.result>=0 else None,next_pair=model.ids[e.next] if e.next>=0 else None,status=('NORMAL','BUDGET','SIZE','UNMAPPED')[e.status],signal=f'{e.signal:06x}' if e.signal>=0 else None,mode='action' if e.mode==1 else 'expectation' if e.mode==0 else None,target=list(self.model.targets[e.target]) if e.target>=0 else None,beta_steps=e.beta,budget_before=e.before,budget_after=e.after,pooled_chains=e.pooled,position=e.position,actions=e.actions,observation=f'{e.observation:06x}' if e.observation>=0 else None,mismatches=e.mismatches if e.mismatches>=0 else None))
  return events
 def set_goal(self,goal):
  if goal is not None:decode(goal)
  if self.lib.sgl_goal(self.ptr,-1 if goal is None else goal):raise ValueError('Invalid goal')
  self.goal=goal
 def set_position(self,start):
  decode(start)
  if self.lib.sgl_position(self.ptr,start):raise ValueError('Invalid start')
 def state(self):
  values=(c.c_int*15)();self.lib.sgl_state(self.ptr,values);names=['position','actions','done','success','rounds','goal_rounds','beta_steps','pooled','expectations','correct','input_corrections','internal_routes','emissions','budget_failures','size_failures'];d=dict(zip(names,map(int,values)));d.update(goal=self.goal,point=decode(d['position']),goal_point=decode(self.goal) if self.goal is not None else None,rate=self.rate,round_limit=None if self.continuous else 64,action_limit=None if self.continuous else 12,continuous=self.continuous,limit_reached=not self.continuous and d['goal_rounds']>=64);return d
 def adapted_model(self):
  data=self.model.to_data()
  for i,parent in enumerate(data['parents']):
   e,o=self.buffers[i];parent['embedding']=[list(e[j:j+25]) for j in range(0,len(e),25)];parent['expectations']=[list(o[j:j+24]) for j in range(0,len(o),24)]
  e,o=self.buffers[-1];data['controller']['embedding']=[list(e[j:j+25]) for j in range(0,len(e),25)];data['parent_ids']=[identity(AgentS.from_data(p)) for p in data['parents']];return AgentSBridge.from_data(data)
