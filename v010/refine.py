from phase import *
if __name__=='__main__':
 execute([(16,0,2,2000,p,w,26) for w in [0,35] for p in range(135,166,3) if p%15],'refine')
