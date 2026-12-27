from study import *
import ctypes as ct
fn=ct.CDLL('./time.so').run
fn.restype=ct.c_double
def case(args):
 n,x,amp,steps,phase,width,cycles=args
 d=state(n,x); q=d['q'];E=len(d['tri']);N=len(q);B=n*4
 arrays=[np.ascontiguousarray(d[k],dtype='int32' if k in ['ids','tri'] else float) for k in ['tri','ids','q','B','mu','A','le','mass']]
 z=np.zeros((200,N,2));t=np.zeros((steps*2,B))
 contacts=ct.c_int(0); j=fn(N,E,B,steps,cycles,ct.c_double(.001*amp),*[ct.c_void_p(a.ctypes.data) for a in arrays+[z,t]],ct.byref(contacts),ct.c_double(np.deg2rad(phase)),ct.c_double(width/1000))
 if j<=0:print('FAILED',args,j,flush=True);return {}
 u=z-q
 r=np.exp(-2j*np.pi*np.arange(100)/100)
 v=np.einsum('t,tij->ij',r,u[100:])*20/amp
 prev=np.einsum('t,tij->ij',r,u[:100])*20/amp
 vel=np.roll(u[100:],-1,axis=0)-np.roll(u[100:],1,axis=0)
 w=d['mass'];p=q-np.average(q,axis=0,weights=w);a=p[:,::-1]*[-1,1]
 total=(w*(vel**2).sum(2)).sum()
 tr=((np.einsum('i,tij->tj',w,vel)**2).sum()/w.sum())/total
 rot=((np.einsum('i,tij,ij->t',w,vel,a)**2).sum()/(w@(a*a).sum(1)))/total
 taut=(t[steps:,:B//2]>1e-6).mean(1)
 ix=d['ids'];path=u[100:,ix,0]*1000
 return dict(phase=phase,width=width,cycles=cycles,contacts=contacts.value,n=n,x=x,amp=amp,steps=steps,Jmin=j,cycle_change=np.linalg.norm(v-prev)/np.linalg.norm(v),min_taut=taut.min(),max_taut=taut.max(),full_trans=tr,full_rot=rot,full_flex=1-tr-rot,**measures(d,v),**{'abs_'+k:b for k,b in measures(d,v+[1.,0.]).items()},tip_mm=amp*abs(v[ix[B//2],0]),lower_mm=amp*abs(np.interp(30,np.linspace(0,180,B+1),v[ix,0])),p2p=np.ptp(path[:,B//2]))
@lru_cache(None)
def state(n,x):return solve(n,1,length=1+x/100,gs=(0,.38,1))
def execute(jobs,name):
 with Pool(6) as pool:
  rows=[]
  for rr in pool.imap(case,jobs):
   rows.append(rr);print(len(rows),rr.get('lag'),flush=True)
   pd.DataFrame(rows).to_csv(name+'.csv',index=False)
if __name__=='__main__':
 execute([(16,x,2,2000,p,35,26) for x in [0,20] for p in range(0,360,15)],'main')
