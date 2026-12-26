"""Toy experiment. SI. Python 3.9+ / NumPy / SciPy. e^(i wt); unit base amplitude for gains."""
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from scipy.optimize import brentq
from math import pi

def two(c,f=3):
    w=2*pi*f
    b=150+1j*w*c; z=20+.4j*w; d=37.5+.5j*w
    return np.linalg.solve([[b+z-.4*w*w,-z],[-z,d+z-.1*w*w]],[b,d])

def two_test():
    m=np.array([.4,.1])
    stats=[]
    for a,b in [(0,2),(6,20)]:
        def lag(c):
            u,v=two(c)
            return np.angle(u/v,deg=True)
        c=brentq(lambda c:lag(c)-3,a,b)
        x=two(c)
        t=np.arange(1000)*2*pi/1000
        v=(1j*6*pi*.001*x[None,:]*np.exp(1j*t[:,None])).real
        vcm=(v@m)/sum(m)
        total=.5*np.mean(v**2@m)
        internal=.5*np.mean((v-vcm[:,None])**2@m)
        assert np.isclose(total,internal+.5*sum(m)*np.mean(vcm**2),rtol=1.e-12,atol=1.e-16)
        assert np.isclose(internal,.25*np.prod(m)/sum(m)*(6*pi*.001*abs(x[0]-x[1]))**2,rtol=1.e-12,atol=1.e-16)
        stats.append([c,lag(c),*abs(x),abs(x[0]-x[1]),internal/total*100,internal*1.e6,total*1.e6])
    return np.array(stats)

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
    return p,tri,K,m,n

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

def summarize(md,E,loss):
    p,tri,K,m,n=md
    a,u,v=field(md,E,loss)
    w=6*pi
    b=1e-4
    def en(x):
        return (.25*1e6*(w*b)**2)*(m@np.sum(abs(x)**2,axis=1))
    # mass weighted POD: harmonic snapshots are spanned by the 2 quadratures
    Z=(np.sqrt(m)[:,None]*v).ravel()
    s=np.linalg.svd(np.column_stack([Z.real,Z.imag]),compute_uv=False)
    pod=100*s**2/sum(s**2)
    assert np.isclose(en(v)/en(u)*100,a[-1])
    A=(1+1j*loss)*E*K-w*w*diags(m.repeat(2))
    res=np.linalg.norm((A@u.ravel())[2*(2*n+1):])/np.linalg.norm(w*w*m[:,None]*u)
    assert res<1e-8
    return np.r_[n,len(p),len(tri),loss,a,en(u),en(v),pod,res],u,v

def main():
    import csv
    out=two_test()
    print('v0.2, 1mm input, raw energy ratio',out[1,6]/out[0,6],'share ratio',out[1,5]/out[0,5])
    np.savetxt('two.csv',out,delimiter=',',comments='',header='c1_Ns_m,phase_deg,gain_core,gain_surface,relative_gain,internal_percent,internal_uJ,total_uJ')
    md=mesh(32)
    check(md)
    with open('mesh_check.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow('n,nodes,triangles,loss_factor,E_Pa,phase_deg,gain_core,gain_surface,translation_pct,rotation_pct,deformation_pct,total_uJ,deformation_uJ,pod1_pct,pod2_pct,rel_residual'.split(','))
        for name,E in [('A',1000.),('B',4000.)]:
            loss=brentq(lambda x:field(md,E,x)[0][1]-3,.001,.60,xtol=1e-13)
            for n in [8,16,32,64]:
                row,u,v=summarize(md if n==32 else mesh(n),E,loss)
                w.writerow(row)
                if n==32:
                    print(name,row)
                    np.savez(name+'.npz',p=md[0],tri=md[1],m=md[3],u=u,v=v,summary=row)
if __name__=='__main__': main()
