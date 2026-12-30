from audit import *
import concurrent.futures as cf,sys
def assess(path):
    m=Model(json.load(gzip.open(Path(path)/'champion.json.gz')))
    def taskstats(j):
        ts=np.array(test)
        g=ts[:,1].copy()
        for h in range(8):
            mask=g//81==h
            g[mask]=np.random.default_rng(700+j*8+h).permutation(g[mask])
        seed=f'maxwell:paired:{j}'
        x=m.run(ts,seed,quick=False)
        y=m.run(ts,seed,cue=g,quick=False)
        return np.array([[r[:,0].mean()/1e6,r[:,12].mean(),r[:,4].mean(),r[:,3].mean()] for r in [x,y]])
    with cf.ThreadPoolExecutor(6) as ex:
        z=np.array(list(ex.map(taskstats,range(24))))
        np.save(Path(path)/'swap.npy',z)
        d=z[:,0]-z[:,1]
        print(path, 'true vs shuffled',z.mean(axis=0),'diff',d.mean(axis=0),'CI',2.069*d.std(axis=0,ddof=1)/np.sqrt(len(z)), 'CI_true',2.069*z[:,0].std(axis=0,ddof=1)/np.sqrt(len(z)))
for path in sys.argv[1:]:assess(path)
