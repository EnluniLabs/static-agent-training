"""Full C++ internal-bridge execution; no Python runtime callbacks."""
import ctypes as c
from functools import lru_cache
import hashlib,subprocess,tempfile,random
from pathlib import Path
from .agent_bridge_accelerated import Parent,_flatten
class Trace(c.Structure):
 _fields_=[(k,c.c_int) for k in ('episode','kind','source','target','parent','signal','position','actions','region')]
@lru_cache(maxsize=1)
def _library():
 source=Path(__file__).resolve().parents[1]/'native/evaluate_internal_bridge.cpp'
 digest=hashlib.sha256(b''.join(source.with_name(n).read_bytes() for n in ('evaluate_internal_bridge.cpp','evaluate_agent_bridge.cpp','evaluate_agent_z.cpp'))).hexdigest()[:24]
 cache=Path.home()/'.cache/static-agent-training';cache.mkdir(parents=True,exist_ok=True);library=cache/f'internal-bridge-{digest}.so'
 if not library.exists():
  with tempfile.TemporaryDirectory(dir=cache) as d:
   target=Path(d)/library.name
   subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(source),'-o',str(target)],check=True,capture_output=True)
   target.replace(library)
 return c.CDLL(str(library))
@lru_cache(maxsize=1)
def kernel():
 call=_library().internal_bridge_evaluate
 call.argtypes=[c.c_int]*6+[c.POINTER(Parent)]+[c.POINTER(c.c_int)]*3+[c.POINTER(c.c_uint32)]+[c.POINTER(c.c_double)]*3+[c.POINTER(c.c_int),c.POINTER(Trace)];call.restype=c.c_int
 return call
@lru_cache(maxsize=1)
def multi_kernel():
 call=_library().internal_bridge_multi_evaluate
 call.argtypes=[c.c_int]+kernel().argtypes;call.restype=c.c_int
 return call
class NativeInternalBridge:
 def evaluate(self,agent,tasks,*,seed,learning='off',round_limit=64,trace=False,return_weights=False,**kwargs):
  if learning!='off':raise ValueError('Internal bridge lifetime learning is disabled')
  if type(round_limit)!=int or round_limit<1 or max(len(tasks)*round_limit*9,len(agent.ids)*(len(agent.targets)))>2**31-1:raise ValueError('Native budget overflow')
  from .agent_d_control import validate_rows
  if hasattr(agent,'transitions'):validate_rows(agent.transitions,len(agent.ids),len(agent.ids)+1)
  if sum(p.regions for p in agent.parents)>8:raise ValueError('At most eight combined regions supported')
  for parent in agent.parents:
   if hasattr(parent,'transitions'):validate_rows(parent.transitions,len(parent.ids),len(parent.ids)+1)
  keep=[];parents=[]
  for p in agent.parents:
   edges=(c.c_int*len(p.ids))(*(p.index.get(p.structure.successors.get(q),-1) for q in p.ids));emb=_flatten(p.embedding);cont=_flatten(p.continuation);act=_flatten(p.action_logits) if p.action_logits is not None else None;mode=_flatten(p.mode_logits) if p.mode_logits is not None else None
   transition=_flatten(p.transitions) if hasattr(p,"transitions") else None
   keep.extend((edges,emb,cont,act,mode,transition));parents.append(Parent(len(p.ids),p.regions,edges,emb,cont,act,mode,transition))
  ps=(Parent*len(parents))(*parents);edges=(c.c_int*len(agent.ids))(*(agent.index.get(agent.structure.successors.get(q),-1) for q in agent.ids));t=(c.c_int*(len(tasks)*2))(*(v for task in tasks for v in task));world=agent.world();moves=(c.c_int*9)(*(world.actions[k] for k in sorted(world.actions)));rng=(c.c_uint32*625)(*random.Random(seed).getstate()[1]);emb=_flatten(agent.embedding);cont=_flatten([p[0] for p in agent.predictions]);stats=(c.c_int*3)();records=(Trace*(len(tasks)*round_limit*9))() if trace else None
  transition=_flatten(agent.transitions) if hasattr(agent,"transitions") else None
  call=kernel() if len(parents)==2 else multi_kernel()
  prefix=() if len(parents)==2 else (len(parents),)
  code=call(*prefix,agent.width,int(agent.parents[0].balanced_input),int(agent.vacant_only),len(agent.ids),len(tasks),round_limit,ps,edges,t,moves,rng,emb,cont,transition,stats,records)
  if code:raise RuntimeError('Internal bridge native evaluation failed')
  wins,rounds,actions=stats;result=dict(successes=wins,episodes=len(tasks),rounds=rounds,actions=actions,tested=0,correct=0,modal_representation_agreement=0,structural_checks=0,mean_empirical_error=0.,mean_structural_error=0.,mean_compatibility=0.)
  if trace:
   events=[];frames=[]
   for i in range(rounds):
    group=[]
    for r in records[9*i:9*i+9]:
     if r.kind==0:group.append(dict(kind='internal',source=agent.ids[r.source],target=list(agent.targets[r.target]),action=None,episode=r.episode))
     elif r.kind==1:
      p=agent.parents[r.parent];signal=r.signal.to_bytes(agent.width//8,'big');wire=world._action_wire(signal)
      # Explicit classification comes from frozen mode head in evaluator; wire is descriptive only here.
      group.append(dict(kind='inherited',parent=r.parent,region=r.region,source=p.ids[r.source],signal=signal.hex(),action=wire.hex() if r.target else None,episode=r.episode))
    events.append(group);r=records[9*i];frames.append(dict(position=r.position,actions=r.actions))
   result.update(trace=events,world_frames=frames)
  if return_weights:result.update(embedding=agent.embedding,predictions=agent.predictions)
  return result
