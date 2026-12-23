# Author: Baichuan Mo
import json, numpy as np
from torchdcm.datasets import make_swissmetro_like
d=json.load(open('swissmetro_mnl/result.json'))
f=make_swissmetro_like(500,7)
assert tuple(f['choice'].value_counts()[['TRAIN','SM','CAR']])==(187,170,143)
b=np.array([p['Estimate'] for p in d['parameters']])
X=np.zeros((500,3,4));X[:,0,0]=1;X[:,2,3]=1
alts=['TRAIN','SM','CAR']
get=lambda k: f[[k+'_'+a.lower() for a in alts]].to_numpy()
X[:,:,1]=get('time');X[:,:,2]=get('cost')
y=f.choice.to_numpy()[:,None]==np.array(alts)
v=np.where(get('avail'),X@b,-np.inf)
ll=(v[y]-np.logaddexp.reduce(v,axis=1)).sum()
p=np.exp(v-np.logaddexp.reduce(v,axis=1)[:,None])
score=np.einsum('ij,ijk->k',y-p,X)
print(ll,score,max(abs(score)))
assert abs(ll-d['sections']['Model fit']['Final log likelihood'])<1e-10 and max(abs(score))<1e-7
assert len(d['warnings'])==0
assert d["sections"]["Estimation and convergence"]["Termination reason"] == "Converged (gradient tolerance)"
