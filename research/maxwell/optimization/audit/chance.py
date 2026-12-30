import numpy as np,json,random
from pathlib import Path
from static_agent_training.experimental.agent_s_plus_maxwell import world
def calculate(tasks,turns):
    tasks=np.asarray(tasks);s,g=tasks.T
    d=np.array([[0,-1],[1,-1],[1,0],[1,1],[0,1],[-1,1],[-1,0],[-1,-1]])
    direction=np.arange(8)[:,None]
    nxt=d[(direction+np.array([0,4,6,2]))%8]
    cells=np.arange(81)
    x,y=cells%9,cells//9
    target,inv=np.unique(g%81,return_inverse=True)
    dist=(target[:,None]%9-x)**2+(target[:,None]//9-y)**2
    selected=dist[inv,s%81]
    transition=(np.clip(x+nxt[:,:,0,None],0,8)+np.clip(y+nxt[:,:,1,None],0,8)*9+direction[:,:,None]*81).reshape(8,4,81)
    D=np.eye(8)
    roll=np.linalg.inv(np.eye(8)-(np.roll(D,1,axis=0)+np.roll(D,-1,axis=0))*turns/2)*(1-turns)
    result=0.;prev=0.
    for k in np.unique(dist):
        if not 1<=k<=selected.max():continue
        hits=(dist<=k)[:,None,:]
        prob=np.broadcast_to(hits,(len(target),8,81)).astype(float)
        for _ in range(15):
            nxt_prob=prob.reshape(len(target),648)[:,transition].mean(axis=2)
            prob=np.where(hits,1.,roll@nxt_prob)
        p=prob.reshape(len(target),648)[inv,s].mean()
        if k==1:success=p
        result+=(p-prev)*round(1e6/np.sqrt(k))/1e6
        prev=p
    return result,success
if __name__=='__main__':
    _,_,tr,te=world(11,True,'../maxwell-9600.npy')
    for name,ts in [('held250',json.loads(Path('seed/held-tasks.json').read_text())), ('held',te),('train',tr)]:
        ts=[(s,g) for s,g in ts if s//9==g//9]
        print(name,len(ts),'legacy',calculate(ts,.5),'uniform(6)',calculate(ts,1/3))
