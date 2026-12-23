from common import *
import hashlib
for family in ['mnl','mixl','panel']:
    t,w,start=data(family)
    weighted_fits=[json.loads(r) for r in open(root.parent/'results'/(family+'_cuda64.jsonl')) if json.loads(r).get('type')=='fit'][1:11]
    assert len(weighted_fits)==10
    current=[json.loads(r) for r in open('gpu_'+family+'.jsonl')]
    assert len(current)==10
    max_gap=0
    for i,(old,row) in enumerate(zip(weighted_fits,current),1):
        frame=resample(t,w,i)
        expected=w[t.h.values,i-1]
        actual=frame.groupby('h').size().reindex(t.h.unique(),fill_value=0)
        truth=t.groupby('h').size()*w[:,i-1]
        assert np.array_equal(actual.sort_index().values,truth.values)
        assert frame.person_id.is_monotonic_increasing
        assert frame.person_id.nunique()==w[t.h[~t.person_id.duplicated()].values,i-1].sum()
        assert row['replicate']==old['replicate']==i
        assert row['n']==old['trips_in_fit']==expected.sum()==len(frame)
        assert abs(old['loss']-row['loss'])<1e-8
        def changes(r):
            s=np.array(r['shares'])
            return 100*(s[1:]-s[0])
        max_gap=max(max_gap,np.max(abs(changes(old)-changes(row))))
    print(family,'ten native fits compared with weighted application. Maximum absolute difference in changes, pp',max_gap)
    assert max_gap<1e-3
for f in sorted(root.glob('*.csv')):
    print(hashlib.sha256(f.read_bytes()).hexdigest(),f.name)
