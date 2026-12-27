from phase import *
if __name__=='__main__':
 jobs=[(n,0,2,s,p,35,26) for n,s in [(24,3200),(12,2000),(16,4000)] for p in [0,90,120,150,180,270]]
 jobs+=[(16,0,2,2000,p,w,26) for w in [20,50] for p in [90,120,150,180,270]]
 jobs+=[(16,0,2,2000,p,35,52) for p in [90,120,150,180,270]]
 execute(jobs,'verify')
