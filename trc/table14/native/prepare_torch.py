from common import *
import torch
from torchdcm import ChoiceDataset
torch.set_num_threads(1)
t,w,_=data("mnl")
def save(d,name):
    frame=d.copy()
    frame['choice']=frame.choice.map(dict(enumerate(modes)))
    ds=ChoiceDataset.from_wide(frame,alternatives=modes,choice='choice',obs_id='obs_id',individual_id='person_id',variables={a:{m:m+'_'+a for m in modes} for a in ['time','cost']},availability={m:m+'_avail' for m in modes},dtype=torch.float64)
    assert ds.n_obs==len(d)
    torch.save(ds,Path(__file__).parent/'inputs'/(name+'.pt'))
    print(name,ds.n_obs)
for k,d in enumerate(scenarios(t)):save(d,'pred'+str(k))
for i in range(1,11):save(resample(t,w,i),'fit'+str(i))
