from pathlib import Path
import pandas as pd,numpy as np, json,sys
from time import perf_counter as clock
root=Path(__file__).resolve().parent.parent
modes=['walk','cycle','pt','drive']
names=['btime','bcost','cycle','pt','drive','sigma']
def write(soft,fam,i,est,pred,theta,loss,shares,conv,**extra):
    row=dict(replicate=i,estimation_seconds=est,prediction_seconds=pred,parameters=np.asarray(theta).tolist(),loss=float(loss),shares=np.asarray(shares).tolist(),converged=bool(conv),**extra)
    print(soft,fam,i,est,pred,loss,theta,conv,flush=True)
    with open(f'{soft}_{fam}.jsonl','a') as out:print(json.dumps(row),file=out)
def data(fam):
    t=pd.read_csv(root/'trips.csv')
    w=np.loadtxt(root/'weights.csv',delimiter=',',dtype=int)
    start=np.loadtxt(root/f'start_{fam}.csv')
    return t,w,start
def resample(t,w,i):
    if i==0:return t.copy()
    idx=np.repeat(np.arange(len(t)),w[t.h.values,i-1])
    d=t.iloc[idx].copy()
    visit=d.groupby('obs_id',sort=False).cumcount()
    d['person_id']=d.person_id*100+visit
    d.sort_values('person_id',inplace=True,kind='stable')
    d.reset_index(drop=True,inplace=True)
    d['person_id']=pd.factorize(d.person_id)[0]
    d['obs_id']=np.arange(len(d))
    return d
def scenarios(t):
    fare=t.copy();fare['pt_cost']*=.9
    time=t.copy();time['pt_time']-=.1*time['iv']
    return [t.copy(),fare,time]
