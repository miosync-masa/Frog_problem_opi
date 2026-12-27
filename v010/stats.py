from study import pd,np
d=pd.concat([pd.read_csv(x+'.csv') for x in ['edge','main','verify','refine']],ignore_index=True)
d['ms']=d.lag/1.08;d['abs_ms']=d.abs_lag/1.08
d['difference_mm']=np.abs(d.tip_mm*np.exp(-1j*np.deg2rad(d.lag))-d.lower_mm)
d['abs_tip_mm']=d.abs_gain*2;d['abs_lower_mm']=d.abs_tip_mm/d.abs_ratio
print(len(d),d.Jmin.min(),d.cycle_change.max(),d.contacts.max())
for key,t in d.query('n==16 and cycles==26 and steps==2000 and width in [0,35]').groupby(['width','x']):
 print(key)
 print(t.loc[t.phase.isin([0,90,120,150,165,180,210,270])|t.abs_lag.isin([t.abs_lag.max(),t.abs_lag.min()]),['phase','lag','abs_lag','abs_ms','abs_tip_mm','abs_lower_mm','difference_mm']].round(3).to_string(index=False))
assert len(d)==153 and not d.isna().any().any()
d.to_csv('all.csv',index=False)
