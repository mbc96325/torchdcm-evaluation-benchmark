from common import *
def read(fam,key):
    f=Path(f'{key}_{fam}.jsonl')
    if not f.is_file():return []
    rows=[json.loads(s) for s in f.read_text().splitlines()]
    if '--fresh' in sys.argv: return rows
    assert [r['replicate'] for r in rows]==list(range(1,len(rows)+1))
    return rows
def stats(fam,k,full):
    cur=read(fam,k)
    if '--fresh' not in sys.argv and fam=='panel' and k=='biogeme':
        assert not cur and 'oom-kill' in Path('biogeme_panel_oom.log.txt').read_text()
        return ['Fail']+['---']*4
    if '--fresh' not in sys.argv and fam=='panel' and k=='xlogit':
        assert not cur
        for i in range(1,11):
            log=Path(f'x_panel_{i}.log.txt' if i!=1 else 'x_panel.log.txt')
            assert 'SVD did not converge' in log.read_text()
        return ['Fail']+['---']*4
    if full:assert len(cur)==10,(k,fam)
    if not cur:return None
    lookup={row['replicate']:row for row in read(fam,'gpu')}
    ref=[lookup[row['replicate']] for row in cur]
    t,w,start=data(fam)
    for r in cur:
        i=r['replicate']-1
        assert r['n']==lookup[i+1]['n']==w[t.h.values,i].sum()
        assert r['converged'] and r['parameters'][1]<0 and (r['parameters'][0]<0 if fam=='mnl' else r['parameters'][-1]>0),(k,fam,i,r)
        assert r['estimation_seconds']>0 and r['prediction_seconds']>0
    def a(rows,key):return np.array([row[key] for row in rows])
    def shifts(rows):
        s=a(rows,'shares')
        assert s.shape==(len(rows),3,4) and (s>=0).all() and (abs(s.sum(2)-1)<1e-8).all()
        return 100*(s[:,1:]-s[:,:1])
    gap=np.max(abs(shifts(cur)-shifts(ref)))
    err=np.max(abs(a(cur,'loss')-a(ref,'loss')))
    db=np.max(abs(a(cur,'parameters')-a(ref,'parameters')))
    def times(rows):
        fit=a(rows,'estimation_seconds');pr=a(rows,'prediction_seconds')
        return np.median([fit,pr,fit+pr],axis=1)
    est,pt,total=times(cur)
    ratio=total/times(ref)[-1]
    if not full:
        print(f'{fam} {k} {len(cur)} fit {est:.6f} pred {pt:.6f} total {total:.6f} ratio {ratio:.4f} change {gap:.5g} loss {err:.5g} coef {db:.5g}')
    g,e=f'{gap:.1e}'.split('e')
    gaptext=r'\('+g+r'\times10^{'+str(int(e))+r'}\)' if gap else '---'
    if gap>0.001:gaptext=f'{gap:.4f}'
    return [f'{est:.4f}',f'{pt:.4f}',f'{total:.4f}',f'{ratio:.2f}',gaptext]
full='--tex' in sys.argv
for fam,label in zip(['mnl','mixl','panel'],['MNL','Cross-sectional MixL','Panel MixL']):
    if full and fam!='mnl':print(r'\midrule')
    for k,s in zip(['gpu','cpu','biogeme','apollo','xlogit'],['TorchDCM','TorchDCM','Biogeme','Apollo',r'\texttt{xlogit}']):
        data_row=stats(fam,k,full)
        if not full and data_row is None:
            print(f'{fam} {k} no completed samples, inspect logs')
        if full:
            if k=='gpu':data_row[2]=r'\textbf{'+data_row[2]+'}'
            device='GPU' if k=='gpu' or (k=='xlogit' and fam!='mnl') else 'CPU'
            print(' & '.join([label,s,device]+data_row)+r' \\')
            label=''
