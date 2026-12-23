from paired import *
from scipy.special import log_softmax
def independent(case,b):
    k=case.k
    if case.family=="mixl":
        betas=np.tile(b[:k],(len(case.draws),1))
        betas[:,:case.random_count]+=case.draws*b[k:]
        v=0.
        for ix in range(0,case.n,1000):
            sl=slice(ix,ix+1000)
            u=(case.x[sl]@betas.T)
            u[~case.available[sl]]=-np.inf
            lp=log_softmax(u,axis=1)
            chosen=lp[np.arange(len(lp)),case.chosen[sl]]
            v+=(logsumexp(chosen,axis=1)-np.log(len(case.draws))).sum()
        return v
    u=case.x@b[:k]
    u[~case.available]=-np.inf
    if case.family=="nl":
        group=u.reshape(case.n,2,-1)/b[None,k:,None]
        inclusive=logsumexp(group,axis=2)*b[k:]
        lp=(log_softmax(group,axis=2)+log_softmax(inclusive,axis=1)[:,:,None]).reshape(case.n,case.j)
    else: lp=log_softmax(u,axis=1)
    return lp[np.arange(case.n),case.chosen].sum()
torch.set_num_threads(1)
torch.set_default_dtype(DTYPE)
import torchdcm
print('likelihood checks using',torchdcm.__file__)
for filename in ('paired_torch','paired_mixl'):
    rows=[json.loads(line) for line in Path('results/'+filename+'.jsonl').read_text().splitlines()]
    for key in dict.fromkeys(r['case'] for r in rows):
        fam,size=key.split('_')
        case=synthetic(fam,int(size)) if size!='London' else london(fam)
        rr=[r for r in rows if r['case']==key]
        assert len(rr)==20 and len(set((r['backend'],r['repeat']) for r in rr))==20
        model,d,c=torch_dcm_setup(case)
        errors=[]
        for r in rr:
            ll=model.loglike(tensor(r['params']),d,c).item()
            errors.append(abs(ll-r['loglike'])/case.n)
        for backend in set(r['backend'] for r in rr):
            r=next(r for r in rr if r['backend']==backend)
            errors.append(abs(independent(case,np.array(r['params']))-r['loglike'])/case.n)
        print(key,'max error/obs',max(errors))
        assert max(errors)<1e-11
