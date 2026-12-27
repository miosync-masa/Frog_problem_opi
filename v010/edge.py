from phase import *
if __name__=='__main__':
 execute([(16,x,2,2000,p,0,26) for x in [0,20] for p in range(0,360,15)]+[(n,0,2,s,p,0,26) for n,s in [(12,2000),(24,3200)] for p in [90,150,180,270]],'edge')
