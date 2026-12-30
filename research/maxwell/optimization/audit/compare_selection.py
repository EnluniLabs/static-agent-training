import numpy as np
from selection import competition_plan
assign=np.load('assignment.npy')
z=[np.load(f'rankings-{mode}.npy')[:,:,0]/1e6 for mode in ['exact',2,3]]
for name,x in zip(['exact','episode','slot'],z):
    ref=np.mean([data for data in z if data is not x],axis=(0,2))
    for k in [1,2,4,8]:
        results=[]
        for j in range(24):
            score=x[:,(j+np.arange(k))%24].mean(1)
            rank=np.argsort(-score,kind='stable')
            survivors,parents=competition_plan(rank,assign)
            old_parents=[]
            for s in set(assign):
                ids=rank[assign[rank]==s]
                n=max(1,len(ids)//2)
                old_parents.extend([ref[ids[:n]].mean()]*(len(ids)-n))
            results.append((np.mean(old_parents),ref[parents].mean(),len(set(parents)),len(survivors),len(set(assign[survivors]))))
        print(name,k,np.mean(results,axis=0))
