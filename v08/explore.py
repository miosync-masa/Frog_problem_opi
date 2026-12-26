from sweep import *
def track(args):
    n,f,gs=args
    return solve(n,f/100,gs=gs)[0]
if __name__=='__main__':
    zoom=[0,.1,1/6,.25,.3,.35,.38,.4,.425,.45,.475,.5,.525,.55,.575,.6,.65,.7,.8,.9,1.]
    runs=[(16,f,zoom) for f in range(78,116)]+[(32,f,(0,1/6,.38)) for f in [89,90,91,94,95,96,101,102,103,104,105,106]]
    with Pool(int(os.environ.get('WORKERS',4))) as pool: 
        rows=[r for rr in pool.imap(track,runs) for r in rr]
    pd.DataFrame(rows).to_csv('zoom.csv',index=False)
