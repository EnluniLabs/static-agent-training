from audit import *
import concurrent.futures as cf
from collections import Counter
rows=json.load(gzip.open(probe/'checkpoint.json.gz'))
assign=rows['niches']['assignments']
models=[]
print('niches',Counter(assign),flush=True)
for r in rows['population']:
    assert np.array_equal(wires,np.asarray(r['wiring']).reshape(2,4800)%4800)
    models.append(Model(r['individual']))
def score(m):
    result=[]
    for gen in range(203,227):
        seed=f's:11:replay:{gen-1}'
        result.append(m.run(tasks(gen),seed,quick=mode)[:,[0,12]].mean(0))
    return np.array(result)
for mode in [2,3]:
 with cf.ThreadPoolExecutor(5) as ex:
    z=np.array(list(ex.map(score,models)))
 np.save(f'rankings-{mode}.npy',z)
 x=z[:,:,0]/1e6
 for k in [1,2,4,8]:
     blocks=np.array([x[:,i:i+k].mean(1) for i in range(0,24,k)]).T
     print(k,'mean corr',np.triu(np.corrcoef(blocks.T),1).sum()/(blocks.shape[1]*(blocks.shape[1]-1)/2))
     means=[]
     for j in range(blocks.shape[1]):
         a=blocks[:,j]; b=np.delete(blocks,j,axis=1).mean(1)
         winner=a.argmax()
         kept=[]; total=0; overlap=0
         for s in set(assign):
             ids=np.flatnonzero(np.array(assign)==s)
             if len(ids)<2:continue
             n=len(ids)//2
             ka=ids[np.argsort(-a[ids],kind='stable')[:n]]
             kb=ids[np.argsort(-b[ids],kind='stable')[:n]]
             kept.extend(list(ka));total+=n;overlap+=len(set(ka)&set(kb))
         means.append([a[winner],b[winner],b.mean(),b.max(),b[kept].mean(),overlap/total])
     print(k,'champ train / reeval / pop avg / best / selected avg / group agreement',np.mean(means,axis=0))
 print('mean candidate SD',x.std(1).mean(),'SD avg candidate',x.mean(1).std())
 print('train fitness range',x.mean(1).min(),x.mean(1).max())
 print('hits range',z[:,:,1].mean(1).min(),z[:,:,1].mean(1).max())
