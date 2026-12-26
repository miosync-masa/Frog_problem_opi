"""FlexStudy 0.8. Unit out-of-plane thickness, m, N, kg, s. x positive down."""
import numpy as np
from scipy.spatial import Delaunay
from scipy.sparse import coo_matrix,eye
from scipy.sparse.linalg import spsolve
from functools import lru_cache
R=.070
@lru_cache(None)
def mesh(n):
    a=np.linspace(0,np.pi/2,2*n+1)
    x,y=np.mgrid[0:n,0:n]/n
    inside=np.hypot(x,y)<1-.65/n
    half=R*np.vstack((np.c_[np.cos(a),np.sin(a)],np.c_[x[inside],y[inside]]))
    m=4*n+1
    half[2*n,0]=0
    t=Delaunay(half).simplices
    mirror=half[:,0]>0
    p=np.vstack((half,half[mirror]*[-1,1]))
    mid=np.arange(len(half));mid[mirror]=len(half)+np.arange(mirror.sum())
    ids=np.r_[np.arange(2*n+1),mid[:2*n][::-1]]
    tri=np.vstack((t,mid[t[:,[0,2,1]]]))
    return p,tri,ids

def solve(n,fill,skin=100,support=1,length=1,profile='uniform',K=18000,gs=(0,1/6,.38,1,2),save=False):
    p0,tri,ids=mesh(n)
    p=p0*[1,fill]
    C=np.array([[-1.,-1],[1,0],[0,1]])
    D=p[tri].transpose(0,2,1)@C
    A=np.linalg.det(D)/2
    assert A.min()>0
    B=C@np.linalg.inv(D)
    X,Y=p0[tri].mean(1).T
    gland=np.hypot(X,Y-.052)<.011
    mu=np.where(gland,1600*support,400.)
    L=np.zeros((len(A),4,6));L[:,:2,::2]=L[:,2:,1::2]=B.transpose(0,2,1)
    m=len(ids);ed=np.c_[ids[:-1],ids[1:]]
    def lengths(r):return np.linalg.norm(np.diff(r[ids],axis=0),axis=1)
    le=lengths(p0)*length
    if profile=='equalstrain':le=lengths(p)*le.sum()/lengths(p).sum()
    J2=np.eye(4)[::-1]*np.array([1,-1,-1,1])
    def ix(t):return (2*t[:,:,None]+[0,1]).reshape(len(t),-1)
    ti,ei=ix(tri),ix(ed)
    I,J=[np.concatenate([np.broadcast_to(v[:,:,None] if i==0 else v[:,None,:],(len(v),v.shape[1],v.shape[1])).ravel() for v in (ti,ei)]) for i in range(2)]
    free=np.repeat(p[:,1]>1e-9,2)
    w=np.bincount(tri.ravel(),np.repeat(A/3,3),minlength=len(p))
    load0=(w[:,None]*np.array([9810.,0])).ravel()
    def evalE(q,deriv):
        F=(L@q[tri].reshape(len(A),6,1))[:,:,0]
        cof=F[:,::-1]*[1,-1,-1,1];det=(F*cof).sum(1)/2
        if det.min()<=0:
            if deriv:raise ArithmeticError("invalid projection")
            return np.inf
        u=q[ed[:,1]]-q[ed[:,0]];l=np.linalg.norm(u,axis=1)
        e=np.maximum(l/le-1,0)
        E=A@(.5*mu*((F*F).sum(1)-2-2*np.log(det))+.5*K*(det-1)**2)+le@(.5*skin*e**2)-load@(q-p).ravel()
        if not deriv:return E
        h=K*(det-1)-mu/det
        H=mu[:,None,None]*np.eye(4)+h[:,None,None]*J2+(K+mu/det**2)[:,None,None]*cof[:,:,None]*cof[:,None,:]
        Ht=L.transpose(0,2,1)@H@L*A[:,None,None]
        gt=((mu[:,None]*F+h[:,None]*cof)[:,None,:]@L)[:,0,:]*A[:,None]
        z=u/l[:,None]; force=skin*e
        Hs=(force/l)[:,None,None]*np.eye(2)+(skin*(l>=le*(1-1e-12))/l)[:,None,None]*z[:,:,None]*z[:,None,:]
        He=np.tile(Hs,(1,2,2))*np.outer([-1,-1,1,1],[-1,-1,1,1])
        ge=np.c_[-z,z]*force[:,None]
        grad=np.bincount(np.r_[ti.ravel(),ei.ravel()],np.r_[gt.ravel(),ge.ravel()],minlength=q.size)-load
        mat=coo_matrix((np.r_[Ht.ravel(),He.ravel()],(I,J)),shape=(q.size,q.size)).tocsr()
        return E,grad[free],mat[free][:,free],det
    def newton(q,active):
        q=q.copy()
        for it in range(70):
            E,G,H,det=evalE(q,True)
            if abs(G[~active]).max()<2e-7:
                return q,abs(G[~active]).max(),det,it,G
            G[active]=0.
            if active.any():
                from scipy.sparse import diags
                mask=diags((~active).astype(float))
                H=(mask@H@mask+diags(active.astype(float))).tocsr()
            v=np.zeros(q.size)
            for shift in [0,1,10,100,500,3000,20000]:
                v[free]=spsolve(H if not shift else H+shift*eye(len(G),format='csr'),-G)
                slope=G@v[free]
                if slope<0:break
            alpha=1
            while evalE(q+alpha*v.reshape(q.shape),False)>E+1e-14+1e-4*alpha*slope:
                alpha*=.5
                if alpha<1e-10:raise ArithmeticError('step')
            q+=alpha*v.reshape(q.shape)
        raise ArithmeticError('iterations')
    q=p.copy();rows=[];arcs=[]
    def advance(q,old,g,depth=0):
        nonlocal load
        initial=q
        load=g*load0
        try:
            movable=np.flatnonzero(free)
            active=(q.ravel()[free]==0)&np.isin(movable,2*ids+1)
            for _ in range(48):
                last=q
                q,err,det,it,G=newton(q,active)
                h=q.ravel()[free]
                add=(h<0)&np.isin(movable,2*ids+1)&~active
                remove=active & (G < -2e-7)
                if not (add.any() or remove.any()):return q,err,det,it
                if add.any():
                    h0=last.ravel()[free]
                    j=np.flatnonzero(add); ratio=h0[j]/(h0[j]-h[j])
                    q=last+max(0.,ratio.min())*(q-last)
                    active[j[ratio.argmin()]]=True
                else:active[remove]=False
                q.ravel()[movable[active]]=0.
            raise ArithmeticError("contact")
        except ArithmeticError:
            if depth>=6 or g==old:raise
            mid=(g+old)/2
            return advance(advance(initial,old,mid,depth+1)[0],mid,g,depth+1)
    load=load0*0
    old=0
    for g in gs:
        q,err,det,it=advance(q,old,g);old=g
        if g==0:ref=q.copy()
        arc=q[ids];v=(q-ref)*1000
        # positive areas plus a simple external polygon
        r=arc[:-1];u=arc[1:]-r
        dist=r[None,:,:]-r[:,None,:]
        side=u[:,None,0]*dist[:,:,1]-u[:,None,1]*dist[:,:,0]
        change=side*(side+u[:,None,0]*u[None,:,1]-u[:,None,1]*u[None,:,0])<0
        bad=np.any(np.triu(change & change.T,2))
        tension=skin*np.maximum(lengths(q)/le-1,0)
        rows.append(dict(n=n,tri=len(A),fill=fill,skin=skin,support=support,length=length,profile=profile,K=K,g=g,top=v[ids[m//2],0],cm=w@v[:,0]/w.sum(),overhang=1000*(arc[:,0].max()-R),depth=1000*arc[:,1].max(),tension=le@tension/le.sum(),slack=le@(tension<1e-6)/le.sum(),residual=err,Jmin=det.min(),Jmax=det.max(),area=A@det/A.sum(),wall_mm=1000*q[free[::2],1].min(),cross=int(bad),steps=it))
        if save:arcs.append(1000*arc)
    from scipy.sparse import diags
    from scipy.sparse.linalg import eigsh
    M=diags(np.repeat(w*1000,2)[free])
    v=np.tile([1.,0.],len(w))[free]
    L0=le.copy()
    l=lengths(q)
    assert min(l-le)>0 and rows[-1]['wall_mm']>0
    f0=skin*(l/le-1)
    print('n',n,'fill',fill,'top',rows[-1]['top'],'minT',min(f0))
    for sl,su in [(100,100),(50,50),(200,200),(50,150),(150,50)]:
        slope=np.repeat([float(sl),float(su)],2*n)
        le=L0
        E,grad,H,det=evalE(q,True)
        z=np.diff(q[ids],axis=0)/l[:,None]; Q=np.c_[-z,z]; B2=Q[:,:,None]*Q[:,None,:]*((slope-100)/le)[:,None,None]; H=H+coo_matrix((B2.ravel(),(I[-B2.size:],J[-B2.size:])),shape=(q.size,q.size)).tocsr()[free][:,free]
        assert max(abs(grad))<2e-7
        vals,modes=eigsh(H,M=M,k=6,sigma=0,which='LM')
        assert min(vals)>0
        mass=(modes.T@(M@v))**2/(v@(M@v))
        if sl==su==100:anchor=modes[:,0]
        mac=(anchor@(M@modes[:,0]))**2
        shape=np.zeros(q.size); shape[free]=modes[:,0]; ux=shape.reshape(-1,2)[ids,0];print("TOP/lower30",round(ux[2*n]/np.interp(30,np.linspace(0,180,m),ux),4),"res",abs(grad).max())
        print('lower',sl,'upper',su,'freq',np.round(np.sqrt(vals[:3])/2/np.pi,5), 'mass',mass[:3].round(3),'mac',round(mac,4),'restmm',round(1000*sum(le),4))
for n in [16,24,32]:
    solve(n,1,gs=(0,1/6,.38,1))
