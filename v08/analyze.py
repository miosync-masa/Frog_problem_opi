import pandas as pd,numpy as np
def summary(d,keys):
    result=[]
    for key,t in d[d.g>0].groupby(keys):
        t=t.sort_values('fill')
        y=t.top.to_numpy()
        peaks=(np.where((y[1:-1]>y[:-2]) & (y[1:-1]>y[2:]))[0]+1).tolist()
        dips=(np.where((y[1:-1]<y[:-2]) & (y[1:-1]<y[2:]))[0]+1).tolist()
        i=y.argmin()
        r=dict(zip(keys,key))
        r.update(low=t['fill'].iloc[i],lowmm=y[i],interior=int(i>0 and i<len(y)-1),count=len(dips),monotone=int(np.all(np.diff(y)>=0)))
        if dips:
            j=dips[0]; k=y[:j].argmax()
            r.update(peak=t['fill'].iloc[k],peakmm=y[k],valley=t['fill'].iloc[j],valleymm=y[j],fall=y[k]-y[j])
        result.append(r)
    return pd.DataFrame(result)
if __name__=='__main__':
    for name,keys in [('main',['n','g']),('zoom',['n','g']),('sweep',['skin','length','support','g']),('check',['K','profile','g']),('more',['n','length','skin','g']),('control',['g'])]:
        d=pd.read_csv(name+'.csv')
        assert d.residual.max()<2e-7 and d.Jmin.min()>0 and d.wall_mm.min()>=0 and d.cross.max()==0 and not d.isnull().any().any()
        print(name,len(d),d.residual.max(),d.Jmin.min(),d.wall_mm.min(),d.area.min(),d.area.max())
        a=summary(d,keys)
        a.to_csv(name+'_summary.csv',index=False)
        if name!='sweep':print(a.round(4).to_string(index=False))
        else:
            print(a.groupby('g')[['interior','count','monotone']].sum())
            print(a.groupby(['g','low']).size())
            print(a.query('skin==100 and support==1').round(3).to_string(index=False))
    d=pd.read_csv('taut.csv')
    assert len(d)==210 and d.residual.max()<2e-7 and d.Jmin.min()>0 and d.wall_mm.min()>=0 and d.cross.max()==0
    print('taut',len(d),d.residual.max(),d.Jmin.min(),d.wall_mm.min())
