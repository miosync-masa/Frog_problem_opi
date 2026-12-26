"""Toy experiment. SI. Python 3.9+ / NumPy / SciPy. e^(i wt); unit base amplitude for gains."""
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from scipy.optimize import brentq
from math import pi

def mesh(n=16,R=.07,rho=1000.,th=.065,nu=.45):
    # Half-disk via square mapping. CST triangles, plane stress, E=1 Pa, lumped mass.
    s,t=np.mgrid[0:n+1,-n:n+1]/n
    p=R*np.column_stack(((s*np.sqrt(1-t*t/2)).ravel(),(t*np.sqrt(1-s*s/2)).ravel()))
    N=len(p)
    cells=[]
    for i in range(n):
        for j in range(2*n):
            a=i*(2*n+1)+j; b=a+2*n+1
            cells+= [(a,b,b+1),(a,b+1,a+1)] if (i+j)%2 else [(a,b,a+1),(b,b+1,a+1)]
    tri=np.array(cells)
    x,y=p[tri].transpose(2,0,1)
    b=y[:,[1,2,0]]-y[:,[2,0,1]]
    c=x[:,[2,0,1]]-x[:,[1,2,0]]
    area=(x*b).sum(axis=1)/2
    assert min(area)>0
    B=np.zeros((len(tri),3,6))
    B[:,0,::2]=B[:,2,1::2]=b
    B[:,1,1::2]=B[:,2,::2]=c
    B/=2*area[:,None,None]
    D=np.array([[1,nu,0],[nu,1,0],[0,0,(1-nu)/2]])/(1-nu*nu)
    ke=(th*area[:,None,None])*(B.transpose(0,2,1)@D@B)
    ix=(2*tri[:,:,None]+[0,1]).reshape(-1,6)
    r=np.broadcast_to(ix[:,:,None],ke.shape); q=r.transpose(0,2,1)
    K=coo_matrix((ke.ravel(),(r.ravel(),q.ravel())),shape=(2*N,2*N)).tocsc()
    m=np.bincount(tri.ravel(),np.repeat(rho*th*area/3,3))
    return p,tri,K,m,n,area,ke,r,q

def project(p,m,u):
    r=p-np.average(p,axis=0,weights=m)
    jr=r[:,::-1]*[-1,1]
    I=m@(r*r).sum(axis=1)
    cm=np.average(u,axis=0,weights=m)
    rot=m@(jr*(u-cm)).sum(axis=1)/I
    v=u-cm-rot*jr
    total=m@(abs(u)**2).sum(axis=1)
    co=np.array([m.sum()*np.sum(abs(cm)**2),I*abs(rot)**2,m@(abs(v)**2).sum(axis=1)])
    assert abs(sum(co)-total)<1.e-10*total
    assert max(abs(m@v))<1e-9*np.sqrt(total*m.sum())
    assert abs(m@(jr*v).sum(axis=1))<1e-9*np.sqrt(total*I)
    return v,co/total

def field(meshdata,E,loss=.1,f=3):
    p,tri,K,m,n=meshdata
    w=2*pi*f
    A=E*(1+1j*loss)*K-w*w*diags(m.repeat(2))
    u=np.zeros(p.shape,complex)
    u[:,1]=1
    cut=2*(2*n+1)
    # solve for displacement relative to base
    u.ravel()[cut:]+=spsolve(A[cut:,cut:],(w*w*m[:,None]*u).ravel()[cut:])
    v,frac=project(p,m,u)
    c=u[(n//2)*(2*n+1)+n,1]; t=u[-n-1,1]
    return np.array([E,np.angle(c/t,deg=True),abs(c),abs(t),* (100*frac)]),u,v

def check(md):
    p,tri,K,m,n=md
    u=np.ones_like(p,dtype=complex)*[.3+.2j,1-.8j]+(11-20j)*p[:,::-1]*[-1,1]
    assert project(p,m,u)[1][2]<1e-24
    assert np.linalg.norm(K@u.ravel())<1e-10
    assert abs(m.sum()/(.5*pi*.07**2*.065*1000)-1)<.002

from scipy.sparse.linalg import eigsh
import csv
R=.07
patterns=['base','tip','core','stripe','islands','mix']
def observe(p,n,u):
    ids=np.arange(len(p)).reshape(n+1,2*n+1)
    ix=np.r_[ids[:-1,0],ids[-1,:],ids[-2::-1,-1]]
    P=p[ix]; U=u[ix]
    t=np.arctan2(P[:,1],P[:,0])
    wt=np.diff(np.r_[t[0],(t[1:]+t[:-1])/2,t[-1]])
    v,_=project(P,wt,U)
    # fixed arc angles and linearized change of curvature
    ang=np.linspace(-pi/2,pi/2,13)
    H=np.array([np.interp(ang,t,col) for col in U.T]).T
    normal=np.sum(H*np.column_stack((np.cos(ang),np.sin(ang))),axis=1)
    c=np.cos(pi/12)
    curv=-(normal[:-2]-2*c*normal[1:-1]+normal[2:])*1e-4/(2*(1-c)*R*R)
    rms=lambda x:np.sqrt(np.average(np.sum(abs(x)**2,axis=1),weights=wt))
    B=rms(v);rel=rms(U-[0,1])
    under=H[2,1];top=H[6,1]
    return dict(top_gain=abs(top),under_gain=abs(under),lag_deg=np.angle(under/top,deg=True),
        residual_um=B*100,arc_motion_um=rel*100,shape_pct=100*B/rel,
        curvature_rms_inv_m=np.sqrt(np.mean(abs(curv)**2)),peak_inv_m=max(abs(curv)))
def run(name,n,phis,contrast=4,loss=.1,k=4):
    p,t,K,m,n,area,ke,i,j=mesh(n)
    check((p,t,K,m,n))
    # equal area subtriangle quadrature
    st=np.array([(s+d,l+d) for d in (1/3,2/3) for s in range(k) for l in range(k) if s+l+2*d<k])/k
    assert len(st)==k*k
    x,y=(np.c_[st,1-st.sum(axis=1)]@p[t]/R).reshape(-1,2).T
    ids=np.flatnonzero(x*x+y*y<.95**2)
    wt=np.repeat(area,k*k)[ids]
    cut=2*(2*n+1); M=diags(m.repeat(2)[cut:])
    with open(name+'.csv','w',newline='') as file:
      writer=None
      for kind,score in zip(patterns,[x,-x,(x-.48)**2+y**2,abs(y),-np.cos(3*pi*x)*np.cos(3*pi*y),x]):
        ix=np.argsort(score[ids]); mass=wt[ix].cumsum()
        for ph in phis:
            part=np.clip((ph*mass[-1]-(mass-wt[ix]))/wt[ix],0,1)
            if kind=='mix':part[:]=ph
            assert abs(wt[ix]@part/wt.sum()-ph)<1e-8
            E=np.full(len(x),4000.)
            E[ids[ix]]=1000*(1+(contrast-1)*part)
            E=E.reshape(-1,k*k).mean(axis=1)
            H=coo_matrix(((ke*E[:,None,None]).ravel(),(i.ravel(),j.ravel())),shape=K.shape).tocsc()
            vals,vec=eigsh(H[cut:,cut:],M=M,k=2,sigma=0,v0=np.ones(M.shape[0]))
            f1,f2=np.sqrt(vals)/(2*pi)
            eff=(vec[:,0]@M@np.tile([0.,1.],M.shape[0]//2))**2/m.sum()
            for label,rat in [('3Hz',0),('low',5/6),('high',1.3)]:
                f=rat*f1 if rat else 3.
                a,u,v=field((p,t,H,m,n),1,loss,f)
                W=2*pi*f
                res=((1+1j*loss)*(H@u.ravel())-W**2*m.repeat(2)*u.ravel())[cut:]
                assert np.linalg.norm(res)/np.linalg.norm(W**2*m[:,None]*u)<1e-8
                out=dict(n=n,pattern=kind,phi=ph,contrast=contrast,loss=loss,condition=label,
                    f=f,f1=f1,f2=f2,r=f/f1,participation=eff,eta_pct=a[-1],**observe(p,n,u))
                if name=='main' and ph in [0,.5,.9]:
                    np.savez('snap_%s_%02d_%s.npz'%(kind,round(ph*10),label),p=p,t=t,E=E,u=u,v=v)
                if writer is None:
                    writer=csv.DictWriter(file,fieldnames=list(out));writer.writeheader()
                writer.writerow(out);file.flush()
if __name__=='__main__':
    run('main',32,np.arange(11)/10)
    run('fine',64,[0,.5,.9,1])
