# Author: Baichuan Mo
from torchdcm import ChoiceDataset, UtilitySpec, MultinomialLogit, Beta
from torchdcm.datasets import make_swissmetro_like
from torchdcm.models import mnl
from functools import partial
import torch
from pathlib import Path
import json
settings=json.loads(Path("run_settings.json").read_text())
torch.set_num_threads(1)
frame=make_swissmetro_like(n_obs=500,seed=settings["seed"])
alts=['TRAIN','SM','CAR']
def cols(key):
    return {alt:key+'_'+alt.lower() for alt in alts}
data = ChoiceDataset.from_wide(frame,alternatives=alts,choice='choice',
    variables={k:cols(k) for k in ['time','cost']}, availability=cols('avail'), individual_id='person_id')
spec=UtilitySpec()
for alt in alts:
    base=Beta('B_TIME',init=-0.01)*'time'+Beta('B_COST',init=-0.1)*'cost'
    spec.utility(alt,base if alt=='SM' else Beta('ASC_'+alt)+base)
# Use these settings only in this report process. The package files stay unchanged.
mnl.TrackedLBFGS=partial(mnl.TrackedLBFGS,tolerance_change=settings["tolerance_change"],lr=settings["learning_rate"])
model=MultinomialLogit(spec)
result=model.fit(data,cov_type="cluster",groups="person_id")
report=result.report(cov_type="cluster",confidence_level=0.95)
print(report.sections["Estimation and convergence"])
result.save_report("swissmetro_mnl",formats=["html","json","csv","latex","text"])
