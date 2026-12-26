from run import *
rows=[]
for n in (24,32):
 for T in (0,40):
  for b in (0,1):
   for mu,angle,S in [(400,20,100),(1600,0,100),(1600,-20,100),(1600,20,160)]:
    rows.append(model(n,b,T,mu,angle,S)[0])
pd.DataFrame(rows).to_csv('checks.csv',index=False)
