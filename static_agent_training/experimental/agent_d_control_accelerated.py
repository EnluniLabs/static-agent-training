"""Full native CPU stochastic D specialist lifetimes."""
import ctypes as c
from functools import lru_cache
import hashlib,subprocess,tempfile,random
from pathlib import Path
from .agent_bridge_accelerated import _flatten
class Trace(c.Structure):
 _fields_=[(k,c.c_int) for k in ('episode','region','source','successor','signal','action','position','actions')]
@lru_cache(maxsize=1)
def kernel():
 source=Path(__file__).resolve().parents[1]/'native/evaluate_d_control.cpp'
 digest=hashlib.sha256(b''.join(source.with_name(n).read_bytes() for n in ('evaluate_d_control.cpp','evaluate_agent_bridge.cpp','evaluate_agent_z.cpp'))).hexdigest()[:24];cache=Path.home()/'.cache/static-agent-training';cache.mkdir(parents=True,exist_ok=True);library=cache/f'd-control-{digest}.so'
 if not library.exists():
  with tempfile.TemporaryDirectory(dir=cache) as temp:
   target=Path(temp)/library.name;subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(source),'-o',str(target)],check=True,capture_output=True);target.replace(library)
 call=c.CDLL(str(library)).d_control_evaluate
 call.argtypes=[c.c_int]*6+[c.POINTER(c.c_int)]*2+[c.POINTER(c.c_uint32)]+[c.POINTER(c.c_double)]*5+[c.POINTER(c.c_int),c.POINTER(Trace)];call.restype=c.c_int
 return call
class NativeDControl:
 def evaluate(self,agent,tasks,*,seed,learning='off',round_limit=64,trace=False,return_weights=False):
  if learning!='off':raise ValueError('D control is evolution-only')
  from .agent_d_control import validate_rows
  tasks=tuple(tasks);n=len(agent.ids)
  if type(round_limit)is not int or not 1<=agent.regions<=8 or any(len(t)!=2 or any(type(v)is not int or not -20<=v<=20 for v in t) for t in tasks):raise ValueError('Invalid native D tasks/regions/budget')
  for key,width in [('embedding',agent.width+1),('continuation',agent.width),('action_logits',9),('mode_logits',1),('transitions',n+1)]:validate_rows(getattr(agent,key),n,width)
  if round_limit<1 or max(len(tasks)*round_limit*agent.regions,n*(n+1))>2**31-1:raise ValueError('Native buffer limit exceeded')
  t=(c.c_int*(len(tasks)*2))(*(v for task in tasks for v in task));world=agent.world();moves=(c.c_int*9)(*(world.actions[k] for k in sorted(world.actions)));rng=(c.c_uint32*625)(*random.Random(seed).getstate()[1]);arrays=[_flatten(getattr(agent,k)) for k in ['embedding','continuation','action_logits','mode_logits','transitions']];stats=(c.c_int*4)();records=(Trace*(len(tasks)*round_limit*agent.regions))() if trace else None
  if kernel()(agent.width,int(agent.balanced_input),n,agent.regions,len(tasks),round_limit,t,moves,rng,*arrays,stats,records):raise RuntimeError('Native D evaluator failed')
  wins,rounds,actions,successful_actions=stats;result=dict(successes=wins,episodes=len(tasks),rounds=rounds,actions=actions,successful_actions=successful_actions)
  if trace:
   groups=[];frames=[]
   for i in range(rounds):
    events=[]
    for r in records[i*agent.regions:(i+1)*agent.regions]:
     if r.source<0:continue
     signal=r.signal.to_bytes(agent.width//8,'big');events.append(dict(episode=r.episode,region=r.region,node=agent.ids[r.source],successor=agent.ids[r.successor] if r.successor>=0 else None,signal=signal.hex(),action=world._action_wire(signal).hex() if r.action else None))
    groups.append(events);r=records[i*agent.regions];frames.append(dict(position=r.position,actions=r.actions))
   result.update(trace=groups,world_frames=frames)
  if return_weights:result.update(**{k:getattr(agent,k) for k in ['embedding','continuation','transitions','action_logits','mode_logits']})
  return result
