from bench.paired import *
import pytest
from dataclasses import replace

@pytest.mark.parametrize('family',['mnl','nl','mixl'])
def test_balanced(family):
    c=synthetic(family,257,draws=64)
    if family!='nl':
        c.available[np.arange(c.n),(c.chosen+1)%c.j]=False
    m,d,compiled=torch_dcm_setup(c)
    assert d.to('cuda') is d
    assert torch.equal(compiled.design,tensor(c.x).view(-1,c.k))
    assert compiled.design.stride(0)==1
    p=tensor(c.start).requires_grad_(True)
    p.data[:c.k]=torch.linspace(-.4,.6,c.k,device=DEVICE,dtype=DTYPE)
    ref=m.loglike(p,d,compiled)
    u=tensor(c.x)@p[:c.k]
    valid=d.availability.view_as(u)
    rows=torch.arange(c.n,device=DEVICE)
    idx=torch.as_tensor(c.chosen,device=DEVICE)
    if family=='mnl':
        ll=u.masked_fill(~valid,-torch.inf).log_softmax(1)[rows,idx].sum()
    elif family=='nl':
        nests=u.reshape(c.n,2,-1)/p[None,c.k:,None]
        scale=nests.logsumexp(2)*p[c.k:]
        ll=(nests.log_softmax(2)+scale.log_softmax(1)[:,:,None]).reshape_as(u)[rows,idx].sum()
    else:
        delta=tensor(c.x[:,:,:4])@(tensor(c.draws)*p[c.k:]).T
        util=(u[:,:,None]+delta).masked_fill(~valid[:,:,None],-torch.inf)
        ll=(util.log_softmax(1)[rows,idx].logsumexp(1)-np.log(len(c.draws))).sum()
    torch.testing.assert_close(ref,ll,atol=1e-10,rtol=1e-12)
    torch.testing.assert_close(torch.autograd.grad(ref,p),torch.autograd.grad(ll,p),atol=1e-10,rtol=1e-12)
    other=replace(d,x_alt={k:v*2 for k,v in d.x_alt.items()})
    assert torch.equal(m.compile(other).design,2*compiled.design)
    if family=='mnl':
        d.availability[:c.j]=False
        with pytest.raises(ValueError): m.loglike(p,d,compiled)
