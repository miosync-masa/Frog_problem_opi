import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from model import *
from multiprocessing import Pool
import pandas as pd
def energy(d,u):
    w=d['mass'];p=d['q'];r=p-np.average(p,axis=0,weights=w)
    j=r[:,::-1]*[-1,1];v=w@u/w.sum();t=(w@(u*j).sum(1))/(w@(j*j).sum(1))
    residual=u-v-t*j
    e=np.array([w.sum()*(abs(v)**2).sum(),abs(t)**2*(w@(j*j).sum(1)),w@(abs(residual)**2).sum(1)])
    assert np.isclose(e.sum(),w@(abs(u)**2).sum(1))
    return e/e.sum(),residual
def measures(d,u):
    a=u[d['ids'],0];b=np.interp(30,np.linspace(0,180,len(a)),a);tip=a[len(a)//2]
    e,res=energy(d,u)
    return dict(ratio=abs(tip/b),lag=-np.angle(tip/b,deg=True),trans=e[0],rot=e[1],flex=e[2],tip_res=abs(res[d['ids'][len(a)//2],0]/tip),gain=abs(tip))
