"""Native feedforward/Elman controllers and a small parity reference.
No lambda terms, fixed transition oracle or route labels are supplied.
"""
import ctypes,hashlib,subprocess,random,math,bisect,time
from pathlib import Path
from functools import lru_cache
import numpy as np
from static_agent_training.experimental.agent_z_kernels import TraceRecord
from static_agent_training.experimental.agent_z_environment import BalancedNeighborNumberLine
from static_agent_training.experimental.agent_z import bits

def sigmoid(z):
 e=math.exp(-abs(z));return 1/(1+e) if z>=0 else e/(1+e)

@lru_cache(maxsize=1)
def library():
 source=Path(__file__).with_name('native_nn.cpp');zsource=source.parents[1].parent/'static_agent_training/native/evaluate_agent_z.cpp'
 key=hashlib.sha256(source.read_bytes()+zsource.read_bytes()).hexdigest()[:24]
 target=Path.home()/'.cache/static-agent-training'/('architecture-nn-'+key+'.so');target.parent.mkdir(exist_ok=True,parents=True)
 if not target.exists():
  temporary=target.with_suffix('.tmp.so')
  subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(source),'-o',str(temporary)],check=True,capture_output=True)
  temporary.replace(target)
 lib=ctypes.CDLL(str(target));v=ctypes.POINTER(ctypes.c_double);i=ctypes.POINTER(ctypes.c_int)
 lib.ac_nn_evaluate.argtypes=[ctypes.c_int]*4+[v,i,i,ctypes.POINTER(ctypes.c_uint32),ctypes.c_double,ctypes.c_double,i,ctypes.POINTER(TraceRecord)]
 lib.ac_nn_evaluate.restype=ctypes.c_int
 lib.ac_nn_forward.argtypes=[ctypes.c_int]*2+[v]*5
 lib.ac_nn_update.argtypes=[ctypes.c_int]*2+[v]*6+[i,ctypes.c_double,ctypes.c_double]
 return lib

class NeuralController:
 schema='research-independent-neural-controller-v1'
 def __init__(self,hidden,recurrent,weights):
  self.hidden=int(hidden);self.recurrent=int(recurrent);self.weights=np.asarray(weights,dtype=np.float64).copy()
  if self.recurrent not in (0,1,2) or self.hidden<1 or self.weights.shape!=(self.parameter_count(),) or not np.isfinite(self.weights).all():raise ValueError('Bad neural parameter vector')
 def offset(self):return (3 if self.recurrent==2 else 1)*(self.hidden*25+(self.hidden*self.hidden if self.recurrent else 0))
 def parameter_count(self):return self.offset()+34*(self.hidden+1)
 @classmethod
 def initialize(cls,hidden,recurrent,rng):
  gates=3 if recurrent==2 else 1
  weights=[rng.gauss(0,1/math.sqrt(25)) for _ in range(gates*hidden*25)]
  if recurrent:weights.extend(rng.gauss(0,1/math.sqrt(hidden)) for _ in range(gates*hidden*hidden))
  weights.extend(rng.gauss(0,1/math.sqrt(hidden+1)) for _ in range(34*(hidden+1)))
  return cls(hidden,recurrent,weights)
 def to_data(self):return dict(schema_version=self.schema,hidden=self.hidden,recurrent=self.recurrent,weights=self.weights.tolist())
 @classmethod
 def from_data(cls,d):
  if d['schema_version']!=cls.schema:raise ValueError('Expected independent neural candidate')
  return cls(d['hidden'],d['recurrent'],d['weights'])
 def copy(self):return type(self)(self.hidden,self.recurrent,self.weights)
 def evaluate(self,tasks,seed,learning='empirical',round_limit=64,trace=False,backend='native',return_weights=False):
  if learning not in ('off','empirical'):raise ValueError('NN supports empirical or off')
  if backend=='python':return reference(self,tasks,seed,learning,round_limit,trace,return_weights)
  tasks=list(tasks);h=self.hidden;size=self.parameter_count();vec=(ctypes.c_double*size)(*self.weights)
  tb=(ctypes.c_int*(2*len(tasks)))(*(v for t in tasks for v in t));world=BalancedNeighborNumberLine();moves=(ctypes.c_int*9)(*(world.actions[a] for a in sorted(world.actions)))
  rng=random.Random(seed);state=(ctypes.c_uint32*625)(*rng.getstate()[1]);stats=(ctypes.c_int*7)()
  records=(TraceRecord*(len(tasks)*round_limit*2))() if trace else None
  rate=.05 if learning=='empirical' else 0.;hidden_rate=.005 if learning=='empirical' else 0.
  start=time.perf_counter();rc=library().ac_nn_evaluate(h,self.recurrent,len(tasks),round_limit,vec,tb,moves,state,rate,hidden_rate,stats,records)
  if rc:raise RuntimeError('Native neural lifetime failed')
  wins,rounds,emitted,actions,tested,correct,successful_actions=stats
  out=dict(successes=wins,episodes=len(tasks),rounds=rounds,actions=actions,tested=tested,correct=correct,successful_actions=successful_actions,seconds=time.perf_counter()-start)
  if trace:out['trace']=[dict(round=r.round,region=r.region,signal=r.signal,observation=r.observation,mismatches=r.mismatches,position=r.position,actions=r.actions) for r in records[:emitted]]
  if return_weights:out['weights']=list(vec)
  return out

def gru_values(model,x,prior):
 h=model.hidden;w=model.weights;rec=3*h*25;z=np.zeros(h);reset=np.zeros(h);candidate=np.zeros(h)
 for gate in range(2):
  for i in range(h):
   a=sum(float(w[(gate*h+i)*25+j])*float(x[j]) for j in range(25))
   a+=sum(float(w[rec+(gate*h+i)*h+j])*float(prior[j]) for j in range(h))
   (z if gate==0 else reset)[i]=sigmoid(a)
 for i in range(h):
  a=sum(float(w[(2*h+i)*25+j])*float(x[j]) for j in range(25))
  a+=sum(float(w[rec+(2*h+i)*h+j])*float(reset[j])*float(prior[j]) for j in range(h))
  candidate[i]=math.tanh(a)
 return z,reset,candidate

def forward(model,input,prior):
 h=model.hidden;weights=model.weights;hidden=np.zeros((2,h));logits=np.zeros((2,34));off=model.offset()
 for r in range(2):
  if model.recurrent==2:
   z,reset,candidate=gru_values(model,input[r],prior[r])
   hidden[r]=(1-z)*prior[r]+z*candidate
  else:
   for i in range(h):
    z=sum(float(weights[i*25+j])*float(input[r,j]) for j in range(25))
    if model.recurrent:z+=sum(float(weights[h*25+i*h+j])*float(prior[r,j]) for j in range(h))
    hidden[r,i]=math.tanh(z)
  for k in range(34):logits[r,k]=weights[off+k*(h+1)]+sum(float(weights[off+k*(h+1)+i+1])*float(hidden[r,i]) for i in range(h))
 return hidden,logits

def update(model,input,prior,hidden,logits,target,recipients,head_rate=.05,hidden_rate=.005):
 h=model.hidden;off=model.offset();w=model.weights;delta=np.zeros_like(w)
 for r in range(2):
  if not recipients[r]:continue
  dh=np.zeros(h)
  for k in range(24):
   error=target[k]-sigmoid(logits[r,k]);delta[off+k*(h+1)]+=head_rate*error
   for i in range(h):
    delta[off+k*(h+1)+i+1]+=head_rate*error*hidden[r,i];dh[i]+=error*w[off+k*(h+1)+i+1]
  if model.recurrent==2:
   z,reset,candidate=gru_values(model,input[r],prior[r]);rec=3*h*25
   dc=hidden_rate*dh/24*z*(1-candidate*candidate)
   dz=hidden_rate*dh/24*(candidate-prior[r])*z*(1-z);dr=np.zeros(h)
   for j in range(h):dr[j]=sum(float(w[rec+(2*h+i)*h+j])*float(dc[i]) for i in range(h))*prior[r,j]*reset[j]*(1-reset[j])
   for gate,dvec in enumerate([dz,dr,dc]):
    for i in range(h):
     for j in range(25):delta[(gate*h+i)*25+j]+=dvec[i]*input[r,j]
     for j in range(h):delta[rec+(gate*h+i)*h+j]+=dvec[i]*prior[r,j]*(reset[j] if gate==2 else 1.)
  else:
   for i in range(h):
    d=hidden_rate*dh[i]/24*(1-hidden[r,i]*hidden[r,i])
    for j in range(25):delta[i*25+j]+=d*input[r,j]
    if model.recurrent:
     for j in range(h):delta[h*25+i*h+j]+=d*prior[r,j]
 model.weights+=delta

def reference(model,tasks,seed,learning,round_limit,trace,return_weights):
 model=model.copy();rng=random.Random(seed);world=BalancedNeighborNumberLine();rows=[];wins=rounds=actions=tested=correct=successful_actions=0
 for task in tasks:
  last=world.reset(task);current=np.zeros((2,model.hidden))
  for t in range(round_limit):
   if world.done:break
   input=np.zeros((2,25));input[:,0]=1;v=bits(last,24)
   for r in range(2):
    for j in range(r,24,2):input[r,j+1]=v[j]
   prior=current.copy();current,logits=forward(model,input,prior);signals=[];modes=[]
   for r in range(2):
    action=rng.random()<sigmoid(logits[r,33]);modes.append(action)
    if action:
     row=logits[r,24:33];peak=max(row);cum=[];total=0
     for value in row:total+=math.exp(value-peak);cum.append(total)
     selected=bisect.bisect_right(cum[:-1],rng.random()*total);signal=0x70+selected
    else:
     signal=0
     for j in range(24):signal=(signal<<1)|int(rng.random()<sigmoid(logits[r,j]))
    signals.append(signal.to_bytes(3,'big'))
   feedback=world.interpret(signals,action_mask=modes);recipients=[int(r in feedback.recipients) for r in range(2)];target=bits(feedback.observation,24) if feedback.observation is not None else [0]*24
   if feedback.observation is not None:last=feedback.observation
   for r in range(2):
    mismatch=sum(a!=b for a,b in zip(bits(signals[r],24),target)) if recipients[r] else -1
    tested+=bool(recipients[r]);correct+=mismatch==0
    if trace:rows.append(dict(round=rounds,region=r,signal=int.from_bytes(signals[r],'big'),observation=int.from_bytes(last,'big') if recipients[r] else -1,mismatches=mismatch,position=world.position,actions=12-world.remaining))
   if learning=='empirical':update(model,input,prior,current,logits,target,recipients)
   rounds+=1
  wins+=world.position==world.goal;actions+=12-world.remaining
  if world.position==world.goal:successful_actions+=12-world.remaining
 out=dict(successes=wins,episodes=len(tasks),rounds=rounds,actions=actions,tested=tested,correct=correct,successful_actions=successful_actions)
 if trace:out['trace']=rows
 if return_weights:out['weights']=model.weights.tolist()
 return out
