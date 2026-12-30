from audit import *
import concurrent.futures as cf
start=time.time()
rows=json.load(gzip.open(probe/'checkpoint.json.gz'))
print('load',time.time()-start);start=time.time()
models=[Model(r['individual']) for r in rows['population']]
print('prep',time.time()-start)
with cf.ThreadPoolExecutor(6) as ex:
 for i in [203,204,205]:
    t=tasks(i);start=time.time()
    z=np.asarray(list(ex.map(lambda m:m.run(t,f's:11:replay:{i-1}',quick=False),models)))
    print('cpu 6 threads 64x96',time.time()-start,'match',np.array_equal(z[:,:,[0,12]].mean(axis=1),np.load('rankings-exact.npy')[:,i-203]))
