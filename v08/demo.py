import pandas as pd,numpy as np,json
from pathlib import Path
d=pd.read_csv('main.csv').query('n==16')
data=[]
for f in range(60,141):
 t=d[np.isclose(d['fill'],f/100)].sort_values('g')
 arc=np.load(f'shapes/f{f:03d}.npy')
 data.append([dict(a=np.round(a[:,::-1],4).tolist(),t=r.top,c=r.cm,s=r.slack*100,u=r.tension) for a,(_,r) in zip(arc,t.iterrows())])
Path('FlexStudy08.html').write_text(Path('demo.template').read_text().replace('DATAHERE',json.dumps(data,separators=(',',':'))))
