from sweep import *
def case(a):
    n,f=a
    try:return solve(n,f/100)[0]
    except Exception:
        print(n,f,flush=True);traceback.print_exc();return []
if __name__=='__main__':
    jobs=[(n,f) for n in [24,32] for f in [80,81,82,83,84,85,86,87,88,96,97,98,99,100,101,102,103,104,105,106,107]]
    with Pool(int(os.environ.get('WORKERS',5))) as pool:
        df=pd.DataFrame([r for rr in pool.imap(case,jobs) for r in rr])
    df.to_csv('taut.csv',index=False)
