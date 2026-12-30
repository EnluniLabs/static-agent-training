from audit import *
import concurrent.futures as cf
from math import sqrt
def estimate(rows):
    return [float(rows.mean()),float(2.069*rows.std(ddof=1)/sqrt(len(rows)))]
def evaluate(arm):
    p=Path(arm)
    with gzip.open(p/'champion.json.gz') as f: data=json.load(f)
    identity=Model(data)
    perm=np.load(p/'final-perm.npy')
    w=np.array(data['embedding'])
    data['embedding']=np.column_stack([w[:,0],w[:,1:][:,perm]]).tolist()
    learnt=Model(data)
    def sample(j):
        ts=np.array(test)
        g=ts[:,1].copy()
        for h in range(8):
            mask=g//81==h
            g[mask]=np.random.default_rng(700+j*8+h).permutation(g[mask])
        seed=f'maxwell:paired:{j}'
        rows=[]
        for m in (identity,learnt):
            for cues in (None,g):
                r=m.run(ts,seed,cue=cues,quick=False)
                rows.append([r[:,0].mean()/1e6,r[:,12].mean(),r[:,4].mean(),r[:,24].mean()])
        return rows
    with cf.ThreadPoolExecutor(6) as ex:
        z=np.array(list(ex.map(sample,range(24))))
    np.testing.assert_allclose(z[:,:2,:3],np.load(p/'swap.npy')[:,:,:3],rtol=0,atol=0)
    np.save(p/'paired-assessment.npy',z)
    v=z[:,:,1]
    print(arm,z.mean(axis=0))
    print('cue advantage frozen/adapted',estimate(v[:,0]-v[:,1]),estimate(v[:,2]-v[:,3]))
    print('learning change',estimate(v[:,2]-v[:,0]))
    return z
if __name__=='__main__':
    a=evaluate('baseline')
    b=evaluate('revised')
    for j in [0,2]:
        print(['frozen','adapted'][j//2], 'revised-original',estimate(b[:,j,1]-a[:,j,1]))
