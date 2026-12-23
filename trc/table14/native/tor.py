from common import *
import torch
from torchdcm import Beta,ChoiceDataset,MixedLogit,MultinomialLogit,RandomCoefficient,UtilitySpec
fam=sys.argv[1];dev=sys.argv[4]; mixed=fam!='mnl'
torch.set_num_threads(8 if dev=='cpu' else 1)
device=torch.device('cpu' if dev=='cpu' else 'cuda:0')
def sync():
    if dev!='cpu':torch.cuda.synchronize()
t,w,start=data(fam)
def dataset(key):
    return torch.load(Path(__file__).parent/'inputs'/(key+'.pt'),map_location='cpu',weights_only=False).to(device)
def build(k):
    spec=UtilitySpec()
    for i,m in enumerate(modes):
        a=0 if i==0 else Beta('asc_'+m,init=start[i+1])
        spec.utility(m,a+Beta('bt',init=start[0])*'time'+Beta('bc',init=start[1])*'cost')
    if not mixed:return MultinomialLogit(spec,dtype=torch.float64,device=device)
    z=torch.tensor(np.loadtxt(root/f'z{k}.csv'),dtype=torch.float64).reshape(-1,1)
    return MixedLogit(spec,[RandomCoefficient('bt',sigma_init=start[5],distribution='negative_lognormal')],panel=fam=='panel',draws=z,dtype=torch.float64,device=device)
preddata=[dataset('pred'+str(k)) for k in range(3)]
predmodel=build(128)
for i in range(int(sys.argv[2]),int(sys.argv[3])+1):
    d=resample(t,w,i)
    dat=dataset('fit'+str(i))
    model=build(64)
    sync(); st=clock()
    result=model.fit(dat)
    sync(); fit=clock()-st
    with torch.no_grad():
        sync(); st=clock()
        shares=[predmodel.predict_proba(dj,result.params).reshape(-1,4).mean(0).cpu().numpy() for dj in preddata]
        sync(); pred=clock()-st
    print(result.param_names,result.convergence_status)
    write(dev,fam,i,fit,pred,result.params.cpu().tolist(),-result.loglike/len(d),shares,result.convergence_status['success'],n=len(d))
