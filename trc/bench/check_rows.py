import json,sys,numpy as np
from collections import defaultdict
store=defaultdict(lambda:defaultdict(list))
for f in sys.argv[1:]:
    for line in open(f):
        r=json.loads(line)
        store[r['case']][r['backend']].append(r)
for c,by in store.items():
    if len(by)<2: continue
    a,b=by.values()
    if len(a)!=len(b):continue
    ts=np.array([[1000*r['fit_seconds'] for r in v] for v in (a,b)])
    setup=np.array([[1000*(r.get('setup_s') or 0) for r in v] for v in (a,b)])
    m=np.median(ts,1)
    dif=np.ptp([r['loglike'] for r in a+b])/a[0]['n']
    print(c,'n',len(a),'total ms',m.round(4),'ratio',round(m[1]/m[0],4),'wins',sum(ts[0]<ts[1]),'prep',np.median(setup,1).round(3),'opt',np.median(ts-setup,1).round(3),'LL',f'{dif:.3g}','score',f'{max(r["replay_gradient"] for r in a+b):.3g}','params',f'{np.ptp([r["params"] for r in a+b],axis=0).max():.3g}')
