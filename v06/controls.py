import model
model.patterns=['base','tip']
for e,l in [(2,.1),(6,.1),(4,.05),(4,.2)]:
    model.run('test%d_%02d'%(e,round(l*100)),32,[0,.5],contrast=e,loss=l)
