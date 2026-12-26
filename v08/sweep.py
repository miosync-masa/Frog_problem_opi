import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from fem import solve
from multiprocessing import Pool
import numpy as np,pandas as pd,itertools,sys,traceback
def do(args):
    n,f,s,b,l,p,k=args
    try:
        main=(n==16 and (s,b,l,p,k)==(100,1,1,'uniform',18000))
        data,arc=solve(*args,save=main)
        if main:np.save(f'shapes/f{round(100*f):03d}.npy',np.array(arc))
        return data
    except Exception:
        print(args,traceback.format_exc(),flush=True)
        return []
def tasks(mode):
    if mode=='sweep':
        for f,l,s,b in itertools.product(range(60,141,5),[.8,.9,1,1.1,1.2],[50,100,200],[.5,1,2]):
            yield (10,f/100,s,b,l,'uniform',18000)
    if mode=='main':
        for n,fs in [(16,range(60,141)),(24,sorted(set(range(60,141,5))|set(range(91,112)))),(32,[60,90,95,100,105,110,140])]:
            for f in fs:yield (n,f/100,100,1,1,'uniform',18000)
    if mode=='check':
        for p,k in [('equalstrain',18000),('uniform',54000)]:
            for f in range(60,141,2):yield (12,f/100,100,1,1,p,k)
if __name__=='__main__':
    os.makedirs('shapes',exist_ok=True)
    for mode in sys.argv[1:] or ['main','sweep','check']:
        args=list(tasks(mode))
        with Pool(int(os.environ.get('WORKERS',6))) as pool:
            rows=[]
            for i,r in enumerate(pool.imap(do,args)):
                rows.extend(r)
                if i%20==0:print(mode,i,len(args),flush=True);pd.DataFrame(rows).to_csv(mode+'.partial',index=False)
            pd.DataFrame(rows).to_csv(mode+'.csv',index=False)
            print(mode,len(rows),len(args)*5,flush=True)
