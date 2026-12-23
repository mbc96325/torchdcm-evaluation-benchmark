from common import *
from biogeme.database import Database
from biogeme.biogeme import BIOGEME
from biogeme.models import loglogit,logit
from biogeme.expressions import Variable,Beta,Draws,MonteCarlo,PanelLikelihoodTrajectory,log,exp
from biogeme.draws.native_draws import RandomNumberGeneratorTuple
fam=sys.argv[1]; mixed=fam!='mnl'
t,w,start=data(fam)
def gen(sample_size,number_of_draws):
    return np.tile(np.loadtxt(root/f'z{number_of_draws}.csv'),(sample_size,1))
def build(frame,predict=False):
    db=Database('london',frame.copy())
    if fam=='panel' and not predict:db.panel('person_id')
    b=[Beta(name,float(v),0 if name=='sigma' else None,0 if name=='bcost' or (name=='btime' and not mixed) else None,0) for name,v in zip(names,start)]
    bt=-exp(b[0]+b[5]*Draws('z','SOBOL_Z')) if mixed else b[0]
    v={i:bt*Variable(m+'_time')+b[1]*Variable(m+'_cost')+(0 if i==0 else b[i+1]) for i,m in enumerate(modes)}
    if predict:
        formulas={m:MonteCarlo(logit(v,None,k)) if mixed else logit(v,None,k) for k,m in enumerate(modes)}
    elif mixed:
        prob=logit(v,None,Variable('choice'))
        if fam=='panel':prob=PanelLikelihoodTrajectory(prob)
        formulas=log(MonteCarlo(prob))
    else:formulas=loglogit(v,None,Variable('choice'))
    kw=dict(generate_html=False,generate_yaml=False,save_iterations=False)
    if mixed:kw.update(number_of_draws=128 if predict else 64,random_number_generators={'SOBOL_Z':RandomNumberGeneratorTuple(gen,'Common scrambled Sobol draws')})
    model=BIOGEME(db,formulas,**kw)
    model.model_name='london_'+fam
    return model
preds=[build(s,True) for s in scenarios(t)]
for i in range(int(sys.argv[2]),int(sys.argv[3])+1):
    d=resample(t,w,i)
    model=build(d)
    st=clock()
    result=model.estimate()
    fit=clock()-st
    pars=result.get_beta_values()
    st=clock()
    shares=[model_s.simulate(pars)[modes].mean().values for model_s in preds]
    pred=clock()-st
    write('biogeme',fam,i,fit,pred,[pars[n] for n in names[:len(start)]],-result.final_loglikelihood/len(d),shares,result.algorithm_has_converged,n=len(d))
