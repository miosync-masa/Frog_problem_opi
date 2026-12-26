import numpy as np, pandas as pd
from scipy.spatial import Delaunay
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
R=.07
def model(n,bag,T,muG=1600,theta=20,skin=100):
 d=R/n
 def ring(h,r,a):
  t=np.linspace(0,a,2*int(round(a*r/d/2))+1)
  if a>4:t=t[:-1]
  return np.array([r*np.cos(t),h+r*np.sin(t)]).T
 arc=ring(0,R,np.pi)
 b=ring(.025,.020,2*np.pi); g=ring(.052,.011,2*np.pi)
 x,y=np.mgrid[-n:n+1,1:n+1]*d
 keep=(np.hypot(x,y)<R-.66*d)&(abs(np.hypot(x,y-.025)-.020)>.62*d)&(abs(np.hypot(x,y-.052)-.011)>.62*d)
 p=np.vstack([arc,b,g,np.c_[x[keep],y[keep]],np.c_[np.arange(1-n,n)*d,np.zeros(2*n-1)]])
 tri=Delaunay(p).simplices
 C=np.array([[-1.,-1],[1,0],[0,1]])
 D=p[tri].transpose(0,2,1)@C
 A=np.linalg.det(D)/2
 B=C@np.linalg.inv(D)
 X,Y=p[tri].mean(1).T
 core=np.hypot(X,Y-.025)<.020
 gland=np.hypot(X,Y-.052)<.011
 fat=~(core|gland)
 mu=np.where(gland,muG,np.where(core&bool(bag),180.,400.))
 K=18000.
 # F (xx,xy,yx,yy)
 L=np.zeros((len(A),4,6));L[:,:2,::2]=L[:,2:,1::2]=B.transpose(0,2,1)
 m=len(arc); ed=np.c_[np.arange(m-1),np.arange(1,m)]
 if bag:
  j=m+np.arange(len(b)); ed=np.vstack([ed,np.c_[j,np.roll(j,-1)]])
 le=np.linalg.norm(p[ed[:,1]]-p[ed[:,0]],axis=1)
 S=np.where(np.arange(len(le))<m-1,skin,60.)
 tension=np.where(np.arange(len(le))<m-1,T,0.)
 J2=np.eye(4)[::-1]*np.array([1,-1,-1,1])
 ix=lambda t:(2*t[:,:,None]+[0,1]).reshape(len(t),-1)
 ti,ei=ix(tri),ix(ed)
 I,J=[np.concatenate([np.broadcast_to(v[:,:,None] if i==0 else v[:,None,:],(len(v),v.shape[1],v.shape[1])).ravel() for v in (ti,ei)]) for i in range(2)]
 free=np.repeat(p[:,1]>1e-9,2)
 def mass(mask):return np.bincount(tri.ravel(),np.repeat(A*mask/3,3),minlength=len(p))
 w=mass(1)
 def solve(acc):
  q=p.copy()
  load=(w[:,None]*1000*np.array(acc)).ravel()
  def evalE(q,deriv):
   F=(L@q[tri].reshape(len(A),6,1))[:,:,0]
   cof=F[:,::-1]*[1,-1,-1,1];det=(F*cof).sum(1)/2
   if det.min()<=0:return np.inf
   u=q[ed[:,1]]-q[ed[:,0]];l=np.linalg.norm(u,axis=1)
   e=np.maximum(l/le-1,-tension/S)
   # outer arc initial tension balanced by reference pressure on polygon
   P=T/(R*np.cos(np.pi/(2*(m-1))))
   E=A@(.5*mu*((F*F).sum(1)-2-2*np.log(det))+.5*K*(det-1)**2-P*(det-1))+le@(.5*S*e**2+tension*e)-load@(q-p).ravel()
   if not deriv:return E
   a=K*(det-1)-mu/det-P
   H=mu[:,None,None]*np.eye(4)+a[:,None,None]*J2+(K+mu/det**2)[:,None,None]*cof[:,:,None]*cof[:,None,:]
   Ht=L.transpose(0,2,1)@H@L*A[:,None,None]
   gt=((mu[:,None]*F+a[:,None]*cof)[:,None,:]@L)[:,0,:]*A[:,None]
   z=u/l[:,None]; force=S*e+tension
   Hs=(force/l)[:,None,None]*np.eye(2)+((S-tension)*(force>=1e-12)/l)[:,None,None]*z[:,:,None]*z[:,None,:]
   He=np.tile(Hs,(1,2,2))*np.outer([-1,-1,1,1],[-1,-1,1,1])
   ge=np.c_[-z,z]*force[:,None]
   grad=np.bincount(np.r_[ti.ravel(),ei.ravel()],np.r_[gt.ravel(),ge.ravel()],minlength=q.size)-load
   mat=coo_matrix((np.r_[Ht.ravel(),He.ravel()],(I,J)),shape=(q.size,q.size)).tocsr()
   return E,grad[free],mat[free][:,free],det
  for it in range(50):
   E,G,H,det=evalE(q,True)
   if abs(G).max()<1e-5:break
   v=np.zeros(q.size);v[free]=spsolve(H,-G)
   alpha=1
   while evalE(q+alpha*v.reshape(q.shape),False)>E+1e-13+1e-4*alpha*(G@v[free]):
    alpha*=.5
    assert alpha>1e-9
   q+=alpha*v.reshape(q.shape)
  else:raise ValueError((n,bag,T,it,max(abs(G))))
  return q,abs(G).max(),det.min(),det.max()
 t=np.deg2rad(theta)
 q,err,jmin,jmax=solve([9.81*np.sin(t),-9.81*np.cos(t)])
 cm=lambda mask:1000*np.average(q-p,axis=0,weights=mass(mask))[0]
 lo,hi=round((m-1)/4),round(3*(m-1)/4)
 wid=lambda a:a[lo,0]-a[hi,0]
 return dict(cmX=cm(1),allfatX=cm(~gland),nearGap=cm(fat&(abs(Y-.052)<.005))-cm(gland),meanT=np.average(np.maximum(T+skin*(np.linalg.norm(np.diff(q[:m],axis=0),axis=1)/le[:m-1]-1),0),weights=le[:m-1]),n=n,tri=len(A),bag=bag,T=T,muG=muG,angle=theta,skin=skin,topX=1000*q[(m-1)//2,0],height=1000*q[:m,1].max(),spread=1000*(wid(q)-wid(p)),fatX=cm(fat),glandX=cm(gland),coreX=cm(core),nearX=cm(fat&(abs(Y-.052)<.005)),relative=cm(fat)-cm(gland),residual=err,Jmin=jmin,Jmax=jmax),p[:m]*1000,q[:m]*1000
if __name__=='__main__':
 import scipy.optimize as so
 from functools import lru_cache
 @lru_cache(None)
 def val(t):return model(32,0,t)[0]
 rows=[]
 for t in [0,28,5,10,20,40,2.5,7.5,15,25,30,35,50,60,80]:
  r=val(t);pred=13.48/(1+t/28);rows.append(dict(**r,pred=pred,errpct=100*(pred/r['topX']-1))); print(t,*(round(r[k],4) for k in ['topX','cmX','spread','nearGap','meanT']),round(pred,4),round(rows[-1]['errpct'],3),flush=True)
 pd.DataFrame(rows).to_csv('replay.csv',index=False)
 for k in ['topX','cmX','spread']:
  a=val(0)[k];print(k,'half',so.brentq(lambda t:val(t)[k]-a/2,0,40,xtol=0.001),flush=True)
