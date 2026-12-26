import numpy as np,glob
for file in sorted(glob.glob('snap*05_low*')):
 d=np.load(file);p=d['p'];u=d['u']
 ix=np.where(np.linalg.norm(p,axis=1)>.06999999)[0]
 P=p[ix]; t=np.arctan2(P[:,1],P[:,0]); j=t.argsort(); t=t[j]; ix=ix[j]; N=p[ix]/.07
 wt=np.diff(np.r_[t[0],(t[1:]+t[:-1])/2,t[-1]])
 V=u[ix]-[0,1]
 rad=(N*V).sum(axis=1)
 dv=rad-N@np.linalg.solve(N.T@(wt[:,None]*N),N.T@(wt*rad))
 print(file,100*np.sqrt(np.average(abs(dv)**2,weights=wt)),100*np.sqrt(np.average(abs(dv)**2,weights=wt)/np.average((abs(V)**2).sum(1),weights=wt)),np.round(100*np.abs(dv[::8]),1))
