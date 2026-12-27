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
def sim(pair):
    n,x=pair
    d=solve(n,1,length=1+x/100,gs=(0,.38,1));m=d['mass'];base=np.tile([1.,0.],len(m));free=d['free']
    H=d['H'];M=d['M'];V=d['vec'];eig=d['eig']
    T=d['tension'][:2*n];le=d['le'][:2*n];l=d['lengths'](d['q'])[:2*n]
    rec=dict(n=n,x=x,mass=m.sum(),rest=le.sum()*1000,slack=(T<1e-6).mean(),reserve=1000*np.maximum(le-l,0).sum(),tension=T.mean(),upper=d['tension'][2*n:].mean(),top0=d['rows'][-1]['top'],Jmin=d['det'].min(),err=d['err'],f1=np.sqrt(eig[0])/2/np.pi,f2=np.sqrt(eig[1])/2/np.pi,part=(V[:,0]@(M@base[free]))**2/m[free[::2]].sum())
    out=[]
    for f in [0,2,3,4,-1]:
        u=np.zeros(base.size,complex)
        if f==0:u[free]=V[:,0]
        else:
            om=2*np.pi*f if f>0 else .8*np.sqrt(eig[0])
            u[free]=spsolve((1+.1j)*H-om**2*M,om**2*(M@base[free]))
        out.append(dict(**rec,hz=f,**measures(d,u.reshape(-1,2)),**{'abs_'+k:v for k,v in measures(d,(u+(base if f else 0)).reshape(-1,2)).items()}))
    return out
if __name__=='__main__':
    jobs=[(16,i/2) for i in range(-40,81)]+[(n,i) for n in [12,24,32] for i in [-20,-10,-5,0,2,4,6,8,10,15,20,30,40]]
    with Pool(6) as p:
        data=[]
        for i,rr in enumerate(p.imap(sim,jobs)):
            data.extend(rr)
            if i%10==0:pd.DataFrame(data).to_csv('linear.csv',index=False)
    pd.DataFrame(data).to_csv('linear.csv',index=False)
