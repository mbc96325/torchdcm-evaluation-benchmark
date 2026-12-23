from london_models import data_with_people,MODES
import numpy as np, torch,pandas as pd,json
torch.set_num_threads(1)
t,h,iv,ph,exc=data_with_people()
t['h']=h;t['iv']=iv
t['choice']=t.choice.map({v:k for k,v in enumerate(MODES)})
for m in MODES:t[m+'_avail']=t[m+'_avail'].astype(int)
t.sort_values('person_id',kind='stable',inplace=True)
t.to_csv('trips.csv',index=False)
rng=np.random.default_rng(4102026)
w=np.stack([np.bincount(rng.integers(h.max()+1,size=h.max()+1),minlength=h.max()+1) for _ in range(10)])
np.savetxt('weights.csv',w.T,fmt='%d',delimiter=',')
for k in [64,128]:
 z=torch.special.ndtri(torch.quasirandom.SobolEngine(1,scramble=True,seed=231).draw(k,dtype=torch.float64))
 np.savetxt(f'z{k}.csv',z.numpy())
for family in ('mnl','mixl','panel'):
 rows=[json.loads(r) for r in open('../results/'+family+'_cuda64.jsonl')][1:12]
 assert all(r['trips_in_fit']==w[i,h].sum() for i,r in enumerate(rows[1:]))
 np.savetxt(f'start_{family}.csv',rows[0]['parameters'])
print(len(t),len(ph),t.groupby('person_id').size().max(),t.filter(like='avail').sum())
