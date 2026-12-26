from run import *
rows=[]
for T in [0,40]:
 for b in [0,1]:
  r=model(48,b,T)[0]; rows.append(r);print(r,flush=True)
pd.DataFrame(rows).to_csv('fine.csv',index=False)
