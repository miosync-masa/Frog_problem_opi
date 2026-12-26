import numpy as np, pandas as pd, glob
rows=[]
for fn in glob.glob('*npz'):
 n,v,k=fn[:-4].split('_')
 z=np.load(fn); p=z['p'];u=z['u'];f=float(z['f'])
 t=np.arctan2(p[:,1],p[:,0])+np.pi/2
 def disp(a):return np.array([np.interp(np.deg2rad(a),t,col) for col in u.T]).T
 def norm(a):return (disp(a)*np.stack([np.sin(np.deg2rad(a)),-np.cos(np.deg2rad(a))],axis=-1)).sum(axis=-1)
 def K(a,h):
    c=np.cos(np.deg2rad(h))
    return abs(norm(a-h)-2*c*norm(a)+norm(a+h))*1e-4/(2*(1-c)*.07**2)
 lag=np.angle(disp(30)[1]/disp(90)[1],deg=True)
 for h in [15,10,7.5,5]:
    a=np.arange(h,90,h);q=K(a,h)
    rows.append(dict(n=int(n),nu=float(v),pattern=k,f=f,lag=lag,ms=lag/(.36*f),step=h,k15=K(15,h),k45=K(45,h),peak=a[q.argmax()],lowerRMS=np.sqrt(np.mean(K(np.arange(15,31),h)**2)),midRMS=np.sqrt(np.mean(K(np.arange(40,61),h)**2))))
d=pd.DataFrame(rows).sort_values(['n','nu','pattern','step'])
d.to_csv('results.csv',index=False)
a,b=[d[d.pattern==x].set_index(['n','nu','step']) for x in ['base','tip']]
j=a.join(b,lsuffix='_b',rsuffix='_t')
print(j.assign(ratio=b.k15/a.k15)[['k15_b','k15_t','ratio','peak_b','peak_t','ms_b','ms_t']].query('step==15 or (n==128 and nu==0.45)').round(5))
