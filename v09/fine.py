from dynamic import *
if __name__=='__main__':
 with Pool(5) as pool:
  rows=list(pool.imap(case,[(32,x,2,4000) for x in [0,10,20,30,40]]))
 pd.DataFrame(rows).to_csv('fine.csv',index=False)
