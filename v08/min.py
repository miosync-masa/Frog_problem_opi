import pandas as pd,numpy as np
d=pd.concat([pd.read_csv(p+'.csv') for p in ('main','taut')]).drop_duplicates(['n','fill','g'])
rows=[]
for (n,g),a in d[d.g>0].groupby(['n','g']):
 for tol in [0,.05,.1]:
  b=a[a.slack<=tol+1e-12];r=b.loc[b.top.idxmin()]
  rows.append([n,g,tol,r['fill'],r.top,r.slack])
o=pd.DataFrame(rows,columns=['n','g','allow_slack','fill','top','slack'])
print(o.round(4).to_string(index=False));o.to_csv('constrained.csv',index=False)
