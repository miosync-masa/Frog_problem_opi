import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[key]='1'
import model as mo,numpy as np
from multiprocessing import Pool
from pathlib import Path
def run(args):
 n,nu=args
 mo.patterns=['base','tip']
 mesh=mo.mesh; field=mo.field
 mo.mesh=lambda n:mesh(n,nu=nu)
 def save(md,E,loss,f):
    a,u,v=field(md,E,loss,f)
    if count[0]%3==1:
        key=mo.patterns[count[0]//3]
        ids=np.arange(len(u)).reshape(n+1,2*n+1)
        ix=np.r_[ids[:-1,0],ids[-1,:],ids[-2::-1,-1]]
        np.savez(f'{n}_{nu}_{key}.npz',p=md[0][ix],u=u[ix],f=f)
    count[0]+=1
    return a,u,v
 count=[0];mo.field=save
 try: mo.run(f'res{n}_{nu}',n,[.5])
 finally:mo.mesh=mesh;mo.field=field
 print(n,nu,flush=True)
if __name__=='__main__':
 with Pool(3) as P:P.map(run,[(n,v) for n in [32,64,96,128] for v in [.45,.49,.499]],chunksize=1)
