# Author: Baichuan Mo
import json
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
d=json.load(open('swissmetro_mnl/result.json'))
conf=json.load(open('run_settings.json'))
s=d['sections']
m,a,u,g,f,i=[s[x] for x in ['Model and run information','Data summary','Model specification','Estimation and convergence','Model fit','Inference']]
assert not d['warnings'] and g['Status']=='Converged' and g['Internal gradient infinity norm']<g['Gradient tolerance']==1.e-7
assert g['Function/step tolerance']==conf['tolerance_change']
for name,w in [('R','Regular'),('B','Bold')]:
    pm.registerFont(TTFont(name,'/usr/share/fonts/truetype/liberation/LiberationSans-'+w+'.ttf'))
W,H=564,745
c=Canvas('report_core_cropped.pdf',pagesize=(W,H))
c.setAuthor('Baichuan Mo')
c.setTitle('TorchDCM estimation report')
blue='#185890'; ink='#162533'; muted='#4A5D70'; green='#11694C'
def txt(x,y,t,size=8.25,b=False,color=ink,right=False,w=None):
    font='B' if b else 'R'
    t=str(t)
    if w and t: size=min(size,size*w/pm.stringWidth(t,font,size))
    assert size>=6.8,(t,size)
    c.setFillColor(HexColor(color)); c.setFont(font,size)
    (c.drawRightString if right else c.drawString)(x,H-y,t)
def rule(x,y,w,col='#B2C9DB',lw=.55):
    c.setStrokeColor(HexColor(col));c.setLineWidth(lw);c.line(x,H-y,x+w,H-y)
def heading(y,t,x=0,w=W):
    txt(x,y,t,9.75,True,blue);rule(x,y+4,w)
def rows(y,pairs,x=0,offset=140):
    for j,(l,v) in enumerate(pairs):
        Y=y+11*j
        txt(x+2,Y,l,8.1,True,w=offset-6)
        txt(x+offset,Y,v,8.3,l=='Status',green if l=='Status' else ink,w=271-offset)
def sci(n): return f'{n:.4g}'
txt(0,10,'TORCHDCM  ·  ESTIMATION OUTPUT',10.3,True,blue)
rule(0,16,W,blue,1)
txt(0,34,m['Model family']+' estimation report',16,True,blue)
txt(0,47,f"Swissmetro-like sample  ·  {d['covariance_type']} covariance  ·  {d['confidence_level']:.0%} confidence intervals",9,False,muted)
heading(66,'Model and run information',0,272)
heading(66,'Data summary',292,272)
rows(82,[(k,m[k]) for k in ('Model family','Estimation objective','TorchDCM version','PyTorch version','Python version','Device','Tensor dtype','Optimizer','Maximum iterations','Line search')]+[('L-BFGS learning rate',conf['learning_rate'])])
rows(82,[(k,format(a[k],',')) for k in ('Individuals','Choice observations','Alternative rows','Available alternative rows','Unavailable alternative rows','Alternatives')]+[('Choice-set size (min / mean / max)',' / '.join(format(a[k+' choice-set size'],'g') for k in ('Minimum','Mean','Maximum'))),('Choice-set structure',a['Choice-set structure']),('Panel / weighted',' / '.join('Yes' if a[k] else 'No' for k in ('Panel data','Weighted estimation'))),('Sum of observation weights',format(a['Sum of observation weights'],'g')),('Alternative-level variables',', '.join(a['Alternative-level variables']))],292,146)
heading(213,'Estimation and convergence')
rows(229,[('Status',g['Status']),('Termination reason',g['Termination reason']),('Iterations / closure evaluations',f"{g['Optimizer iterations']} / {g['Closure evaluations']}"),('Gradient infinity norm',sci(g['Internal gradient infinity norm'])),('Gradient tolerance',sci(g['Gradient tolerance'])),('Function / step tolerance',sci(g['Function/step tolerance'])),('Normalized gradient norm',sci(g['Normalized gradient infinity norm'])),('Warnings',len(d['warnings']))],offset=135)
rows(229,[('Information-matrix rank',f"{g['Information-matrix rank']} of {g['Information-matrix dimension']}"),('Positive definite','Yes' if g['Positive definite'] else 'No'),('Eigenvalue range',f"{g['Smallest eigenvalue']:.3f} – {g['Largest eigenvalue']:,.1f}"),('Condition number',format(g['Condition number'],',.2f'))]+[(k+' time (s)',format(g[k+' time (s)'],'.6f')) for k in ('Compilation','Optimization','Inference','Total')],292,130)
heading(327,'Model specification')
func=u['Utility functions']
rows(343,[(k,func[k].replace('*','·')) for k in ('TRAIN','CAR')],offset=51)
rows(343,[('SM',func['SM'].replace('*','·')),('Parameters',f"{u['Estimated utility parameters']} estimated, {u['Fixed utility parameters']} fixed")],292,68)
heading(375,'Model fit')
rows(391,[(k,format(f[k],'.6g')) for k in ('Starting log likelihood','Null log likelihood','Likelihood-ratio statistic (null)','McFadden rho-square','AIC')])
rows(391,[(k,format(f[k],'.6g')) for k in ('Final log likelihood','Log-likelihood improvement','LR p-value','Adjusted rho-square','BIC')],292)
heading(457,'Inference',0,272)
heading(457,'Alternative summary',292,272)
rows(473,[('Covariance estimator',i['Covariance estimator']),('Construction',i['Covariance construction']),('Available estimators',', '.join(i['Available covariance estimators'])),('Confidence level',i['Confidence level']),('Reference distribution',i['Reference distribution']),('Clusters',i['Clusters'])],offset=116)
def table(y,x,widths,header,data,dy=12,sz=8.1):
    for j,row in enumerate([header]+data):
        p=x
        for col,(w,t) in enumerate(zip(widths,row,strict=True)):
            txt(p+2 if col==0 else p+w-2,y+j*dy,t,sz,j==0 or col==0,muted if j==0 else ink,col>0,w-4)
            p+=w
        if not j or j==len(data): rule(x,y+j*dy+3,sum(widths))
table(473,292,[76,42,57,49,48],['Alternative','Rows','Available','Chosen','Share'],[[r[k] for k in ['Alternative','Rows','Available','Chosen']]+[format(r['Observed share'],'.3f')] for r in d['alternatives']],15)
heading(549,'Parameter estimates')
table(566,0,[74,42,71,63,52,65,126,71],['Parameter','Start','Estimate','Std. error','z-value','p-value','95% CI','Status'],[[p['Parameter'],format(p['Start'],'g'),format(p['Estimate'],'.6f'),format(p['Std. error'],'.6f'),format(p['z-value'],'.4f'),format(p['p-value'],'.5g'),f"[{p['CI lower']:.6f}, {p['CI upper']:.6f}]",p['Status']] for p in d['parameters']])
for x,key,title in [(0,'covariance','Variance–covariance matrix ('+d['covariance_type']+')'),(292,'correlation','Parameter correlation matrix')]:
    heading(636,title,x,272)
    labels=d[key]['parameter_names']
    table(653,x,[54,55,53,53,57],['']+labels,[[label]+[format(v,'.6f' if not x else '.3f') for v in values] for label,values in zip(labels,d[key]['values'])],13,7.95)
rule(0,722,W,blue)
txt(0,737,'Structured output   ·   HTML   /   JSON   /   CSV   /   LaTeX   /   text',8.5,False,muted)
txt(W,737,'TorchDCM   ·   '+m['TorchDCM version'],8.5,True,blue,True)
c.showPage();c.save()
