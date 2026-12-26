from sweep import *
if __name__=='__main__':
    with Pool(int(os.environ.get('WORKERS',5))) as pool:
        tasks2=[(n,f/100,s,1,.8,'uniform',18000) for n,fs in [(16,range(40,81)),(24,[45,50,55,60,62,64,65,66,67,68,69,70,71,72,73,74,75,80])] for f in fs for s in (100,200)]
        tasks2.extend([(16,f/100,100,1,1,'uniform',18000) for f in (40,45,50,55)])
        rows=[r for rr in pool.imap(do,tasks2) for r in rr]
    pd.DataFrame(rows).to_csv('more.csv',index=False)
