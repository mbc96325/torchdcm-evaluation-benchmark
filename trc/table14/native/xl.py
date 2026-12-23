from common import *
from xlogit import MultinomialLogit,MixedLogit,device
import cupy as cp
fam=sys.argv[1];mixed=fam!='mnl';gpu=mixed and sys.argv[4] =='gpu'
t,w,start=data(fam)
def arrays(d):
    a=np.zeros((len(d),4,5))
    a[:,:,0]=d[[m+'_time' for m in modes]].values*(-1 if mixed else 1)
    a[:,:,1]=d[[m+'_cost' for m in modes]].values
    a[:,1:,2:]=np.eye(3)
    alts=np.tile(np.arange(4),len(d))
    ids=np.repeat(np.arange(len(d)),4)
    return dict(X=a.reshape(-1,5),varnames=names[:5],ids=ids,alts=alts)
sc=[arrays(s) for s in scenarios(t)]
for i in range(int(sys.argv[2]),int(sys.argv[3])+1):
    d=resample(t,w,i)
    args=arrays(d)
    args['y']=(args['alts']==np.repeat(d.choice.values,4)).astype(int)
    if mixed:args.update(randvars={'btime':'ln'},mnl_init=False,n_draws=64)
    if fam=='panel':args['panels']=np.repeat(d.person_id.values,4)
    model=MixedLogit() if mixed else MultinomialLogit()
    if gpu:device.enable_gpu_acceleration(0);cp.cuda.Stream.null.synchronize()
    else:device.disable_gpu_acceleration()
    st=clock()
    model.fit(**args,init_coeff=start.copy(),verbose=0)
    if gpu:cp.cuda.Stream.null.synchronize()
    fit=clock()-st
    print('fit',i,fit,model.coeff_,model.convergence)
    st=clock()
    shares=[]
    for a in sc:
        _,prob=model.predict(**a,return_proba=True,**(dict(n_draws=128,verbose=0) if mixed else {}))
        shares.append(prob.mean(0))
    if gpu:cp.cuda.Stream.null.synchronize()
    pred=clock()-st
    write('xlogit',fam,i,fit,pred,model.coeff_,-model.loglikelihood/len(d),shares,model.convergence,n=len(d))
