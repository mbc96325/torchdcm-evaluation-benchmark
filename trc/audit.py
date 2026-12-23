from summarize_extension import *
from collections import Counter
by=defaultdict(dict)
for name in ['paired_torch','paired_mixl']:
    for r in load(name+'.jsonl'):
        pair=by[r['case'],r['repeat']]
        assert r['backend'] not in pair
        pair[r['backend']]=r
assert len(by)==110
wins=Counter()
for (case,rep),pair in by.items():
    a=pair['TorchDCM']
    b=pair['xlogit' if case.startswith('mixl') else 'Torch-Choice']
    assert abs(a['loglike']-b['loglike'])/a['n']<2e-12
    assert max(a['replay_gradient'],b['replay_gradient']) < 1e-6
    if a['fit_seconds']<b['fit_seconds']: wins[case]+=1
print('Paired wins',sum(wins.values()),len(by),wins)
stats=[]
for m in ['mnl','mixl','panel']:
    rows=load(m+'_cuda64.jsonl')
    assert len(rows)==202
    assert rows[-1]['type']=='holdout'
    assert rows[-1]['train_trips']+rows[-1]['test_trips']==81086
    for row in rows[1:201]:
        s=np.array(row['shares'])
        assert np.allclose(s.sum(1),1) and np.isfinite(s).all()
        assert row['score_max']<1e-6
    stats.append(bootstrap_stats(rows))
a,b,c=stats
assert len(set(tuple(x['trips_in_fit'] for x in model[1]) for model in stats))==1
print('panel minus cross-sectional car response, pp',c[3][:,3]-b[3][:,3],np.quantile(c[4][:,:,3]-b[4][:,:,3],[.025,.975],axis=0))
