from sweep import *
def soft(f):
    return solve(16,f/100,skin=0,gs=(0,1/6,.38,1))[0]
if __name__=='__main__':
    with Pool(int(os.environ.get('WORKERS',3))) as pool:
        df=pd.DataFrame([r for rr in pool.imap(soft,range(80,116)) for r in rr])
    df.to_csv('control.csv',index=False)
