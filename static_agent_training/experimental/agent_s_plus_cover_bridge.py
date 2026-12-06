"""Experimental native two-cover gate; frozen coherent structure and coverings.
No environment labels/rewards enter selection or updates. Episode-level switching.
"""
import ctypes as c,hashlib,subprocess,random,math
from pathlib import Path
from functools import lru_cache
from .agent_s_plus import AgentSPlus,evaluate

@lru_cache(None)
def library():
 p=Path(__file__).resolve().parents[1]/'native/agent_s_plus_cover_router.cpp'
 out=Path.home()/'.cache/static-agent-training'/('splus-router-'+hashlib.sha256(p.read_bytes()).hexdigest()[:20]+'.so')
 out.parent.mkdir(parents=True,exist_ok=True)
 if not out.exists():subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(p),'-o',str(out)],check=True)
 lib=c.CDLL(str(out));lib.spr_pick.argtypes=[c.POINTER(c.c_double),c.c_double,c.c_double,c.c_double];lib.spr_pick.restype=c.c_int
 lib.spr_update.argtypes=[c.POINTER(c.c_double),c.c_int,c.c_double,c.c_int,c.c_double]
 return lib

class CoverBridge:
 schema='crt-splus-two-cover-bridge-v1'
 def __init__(self,covers,*,loss=None,rate=.1,temperature=.05,epsilon=.1):
  if len(covers)!=2 or covers[0].base.to_data()!=covers[1].base.to_data():raise ValueError('Two coverings of the same frozen base required')
  if not 0<rate<=1 or temperature<=0 or not 0<=epsilon<=1:raise ValueError('Invalid gate settings')
  self.covers=[AgentSPlus.from_data(m.to_data()) for m in covers];self.loss=list(loss or [math.log(2)]*2);self.rate=rate;self.temperature=temperature;self.epsilon=epsilon
  if len(self.loss)!=2 or any(not math.isfinite(x) for x in self.loss):raise ValueError('Invalid losses')
 def pick(self,u):return library().spr_pick((c.c_double*2)(*self.loss),self.temperature,self.epsilon,u)
 def update(self,chosen,nll,count):
  x=(c.c_double*2)(*self.loss);library().spr_update(x,chosen,nll,count,self.rate);self.loss=list(x)
 def to_data(self):return dict(schema_version=self.schema,covers=[m.to_data() for m in self.covers],loss=self.loss,rate=self.rate,temperature=self.temperature,epsilon=self.epsilon)
 @classmethod
 def from_data(cls,d):
  if d['schema_version']!=cls.schema:raise ValueError('Wrong schema')
  return cls([AgentSPlus.from_data(x) for x in d['covers']],loss=d['loss'],rate=d['rate'],temperature=d['temperature'],epsilon=d['epsilon'])
 def episode(self,task,*,seed,environment,learn=True):
  chosen=self.pick(random.Random(str(seed)+':gate').random());m=self.covers[chosen]
  row=evaluate(m,[task],seed=seed,environment=environment,learning='off',trace=True)
  losses=[]
  for t in row['trace']:
   if t['mode']!='expectation' or t['result'] is None or t['observation'] is None:continue
   obs=int(t['observation'],16);z=m.expectations[m.base.term_ids.index(t['result'])]
   losses.extend(max(v,0)-v*((obs>>(m.width-1-j))&1)+math.log1p(math.exp(-abs(v))) for j,v in enumerate(z))
  nll=sum(losses)/len(losses) if losses else None
  if learn and losses:self.update(chosen,nll,len(losses))
  return dict(chosen=chosen,successes=row['successes'],actions=row['actions'],nll=nll,feedback_bits=len(losses))
