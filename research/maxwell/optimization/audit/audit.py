import numpy as np, json, gzip, random, ctypes as ct, pathlib, time, collections
from static_agent_training.experimental.agent_s import AgentS
from static_agent_training.experimental.agent_s_kernels import buffers, library
from pathlib import Path
src=Path('..')
probe=Path('seed')
views=np.load(src/'maxwell-9600.npy')
bits=np.unpackbits(views.view('u1'),axis=1,bitorder='little')
wires=np.array(json.load(open(probe/'champion-wiring.json'))).reshape(2,4800)%4800
assert (wires[0]==wires[1]).all()
sensors=bits[:,wires[0]].reshape(648,400,12).transpose(2,0,1).astype('d')
work=ct.CDLL('./replay.so')
work.replay.argtypes=[ct.c_int]*3+[ct.c_void_p]*9+[ct.c_int]*2
work.replay.restype=None
held=np.array(json.load(open(probe/'held-tasks.json')))
cells=set(random.Random('eyes:11:cells').sample(range(81),16))
ids=[row.tobytes() for row in views]
withheld={ids[g] for g in range(648) if g%81 in cells}
train=[]; test=[]
for g in range(648):
    if g%81 not in cells and ids[g] in withheld:continue
    for s in range(648):
        if s//9==g//9 and abs(s%9-g%9)>1:
            (test if g%81 in cells else train).append((s,g))
def tasks(gen):return np.array(random.Random(f's:11:train:{gen-1}').choices(train,k=96))
class Model:
  def __init__(self,data):
    self.m=m=AgentS.from_data(data)
    n=self.n=len(m.ids)
    nodes,ast,roots,pairs,states=buffers(tuple(m.terms.values()),m.pair_terms,m.reduction_seed,m.ids)
    outputs=[(ct.c_int*n)() for _ in range(4)]
    rc=library().s_prepare(nodes,len(m.term_ids),n,ast,roots,pairs,states,48*64*65,m.max_nodes,*outputs)
    assert not rc
    self.plan=np.array([list(x) for x in outputs],np.int32).T.copy()
    x=np.array(m.action_logits)
    self.ac=np.exp(x-x.max(1,keepdims=True))
    self.gate=1/(1+np.exp(-np.array(m.mode_logits)))
    w=np.array(m.embedding)
    self.bias=w[:,0].copy()
    w=w[:,1:].reshape(n,2,400,12).transpose(1,3,2,0).copy()
    a,b=sensors@w
    self.actual=a.transpose(1,0,2).copy()
    self.desired=b.transpose(1,0,2).copy()
  def run(self,ts,rng='s:11:held:replay',cue=None,lock=False,quick=True):
    ts=np.array(ts)
    if cue is None:cue=ts[:,1]
    task=np.column_stack((ts,cue)).astype('i')
    state=np.array(random.Random(rng).getstate()[1],dtype='uint32')
    stats=np.zeros((len(ts),28),np.int32)
    args=[self.plan,self.ac,self.gate,self.actual,self.desired,self.bias,task,state,stats]
    assert all(a.flags.c_contiguous for a in args)
    work.replay(self.n,len(ts),self.m.reduction_budget,*[a.ctypes.data for a in args],int(lock),int(quick))
    return stats
  def embed(self,ts,cue=None):
    ts=np.array(ts)
    if cue is None:cue=ts[:,1]
    z=self.actual[ts[:,0]]+self.desired[cue]+self.bias
    p=np.exp(z-z.max(-1,keepdims=True));p/=p.sum(-1,keepdims=True)
    return p
def metrics(data):
    a=data.mean(axis=0)
    return dict(fitness=a[0]/1e6,hits=a[12],rounds=a[1],translations=a[3],tested=a[4],pooled=a[11],proposed=a[13],executed=a[14],discarded=1-a[14]/a[13],actions=a[15:21],first_horizontal=a[21],first_closer=a[22],rounds_feedback=a[23],coactivations=a[24])
def run_main():
    m=Model(json.load(gzip.open(probe/'champion.json.gz')))
    print('views unique:',len(set(ids)),len(test),len(train))
    print('plan',m.plan)
    hist=json.load(open(probe/'history.json'))
    for ts,seed in [(held,'s:11:held:replay'),(tasks(202),'s:11:replay:201')]:
        t=time.time();s=m.run(ts,seed,quick=False);print('t',time.time()-t,metrics(s),flush=True)
    print('reference',hist[-1])
    testarr=np.array(test)
    start=testarr[:,0];goal=testarr[:,1];swap=np.random.default_rng(42).permutation(goal)
    p=m.embed(testarr)
    print('top prob',p.max(-1).mean(),'entropy',-(p*np.log(p)).sum(-1).mean(), 'on swapped goal TV',abs(p-m.embed(testarr,swap)).sum(-1).mean()/2)
    for data in [train,test,held]:
      t=np.tile(data,(8 if len(data)>1000 else 30,1))
      g=np.random.default_rng(42).permutation(t[:,1])
      z=np.zeros(len(t),dtype='i')
      for label,gg,lock in [('real',None,False),('shuffled',g,False),('blind',z,True),('start-only',None,True)]:
        r=m.run(t,cue=gg,lock=lock,quick=True);print(len(data),label,metrics(r),flush=True)
if __name__=='__main__':run_main()
