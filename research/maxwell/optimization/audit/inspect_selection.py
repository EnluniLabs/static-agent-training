from audit import *
from collections import Counter
rows=json.load(gzip.open(probe/'checkpoint.json.gz'))
assign=np.array(rows['niches']['assignments']);freq=Counter(assign)
np.save('assignment.npy',assign)
counts=np.array([freq[j] for j in assign])
modes=['exact',2,3]
z=[np.load(f'rankings-{mode}.npy')[:,:,0]/1e6 for mode in modes]
print('idx, species, size, actual frozen estimated expected fitness, repertoire')
for i in np.argsort(-np.mean(z,axis=(0,2)))[:12]:
 print(i,assign[i],counts[i], np.mean(z,axis=(0,2))[i],len(rows['population'][i]['individual']['pairs']))
for mi,mode in enumerate(modes):
 x=z[mi];ref=np.mean(z[:mi]+z[mi+1:],axis=(0,2))
 print('Mode',mode,'cross validation ref mean / weighted by expected offspring under random selection')
 baseline=sum(np.mean(ref[assign==s])*(n-n//2) for s,n in freq.items() if n>1)/sum(n-n//2 for n in freq.values() if n>1)
 print(ref.mean(),baseline)
 for k in [1,2,4,8,16,24]:
    vals=[]
    for j in range(24):
        score=x[:,(j+np.arange(k))%24].mean(1)
        offspring=[]; overlap=0;total=0
        for s,n in freq.items():
            if n<2:continue
            ids=np.flatnonzero(assign==s)
            ka=ids[np.argsort(-score[ids],kind='stable')[:n//2]]
            kb=ids[np.argsort(-ref[ids],kind='stable')[:n//2]]
            offspring.extend([ref[ka].mean()]*(n-n//2))
            overlap+=len(set(ka)&set(kb));total+=len(ka)
        vals.append([np.corrcoef(score,ref)[0,1],score.max(),ref[score.argmax()],(counts[score.argmax()]==1),np.mean(offspring),ref[np.argsort(-score)[:16]].mean(),overlap/total])
    print(k,'corr train champion singleton offspring_top16 agreement',np.mean(vals,axis=0))
m=Model(json.load(gzip.open(probe/'champion.json.gz')))
p=m.embed(test);g=np.array(test)[:,1]
diff=[]
for i in range(24):
    fake=g.copy()
    for h in range(8):
        mask=fake//81==h
        fake[mask]=np.random.default_rng(700+i*8+h).permutation(fake[mask])
    q=m.embed(test,fake)
    diff.append([np.abs(q-p).sum(-1).mean()/2,(p.argmax(-1)!=q.argmax(-1)).mean()])
print('same heading TV and modal pair changed',np.mean(diff,axis=0))
