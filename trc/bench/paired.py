"""Compare overlapping GPU DCM models with common generated and observed data."""
import argparse
import gc
import json
import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import logsumexp, softmax
import torch
from torch.func import functional_call
from torchdcm import Beta, ChoiceDataset, MixedLogit, MultinomialLogit, Nest, NestedLogit, RandomCoefficient, UtilitySpec
from torch_choice.data import ChoiceDataset as TCDataset
from torch_choice.model import ConditionalLogitModel, NestedLogitModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lpmc_policy import build_data, MODES

DEVICE = "cuda:0"
DTYPE = torch.float64
DESIGN = "itemsession_design"
LAMBDA_MIN = 1e-4


@dataclass
class Case:
    name: str
    family: str
    x: np.ndarray
    chosen: np.ndarray
    available: np.ndarray
    beta_start: np.ndarray
    draws: np.ndarray
    random_count: int

    @property
    def n(self):
        return len(self.chosen)

    @property
    def j(self):
        return self.x.shape[1]

    @property
    def k(self):
        return self.x.shape[2]

    @property
    def names(self):
        return [f"B{index}" for index in range(self.k)]

    @property
    def alt_names(self):
        return [str(index) for index in range(self.j)]

    @property
    def start(self):
        if self.family == "nl":
            return np.r_[self.beta_start, .8, .8]
        if self.family == "mixl":
            return np.r_[self.beta_start, np.full(self.random_count, .3)]
        return self.beta_start.copy()


def antithetic(count, dimensions):
    if dimensions == 0:
        return np.empty((0, 0))
    rng = np.random.default_rng(60226)
    signs = np.array(list(product((-1.,1.), repeat=dimensions)))
    assert count % len(signs) == 0
    base = rng.normal(size=(count//len(signs), dimensions))
    return (base[:,None,:] * signs[None,:,:]).reshape(count, dimensions)


def synthetic(family, n, j=8, k=8, draws=256):
    rng = np.random.default_rng(927 + n)
    X = rng.normal(size=(n, j, k))
    beta = np.linspace(-.6, .5, k)
    random_count = 4 if family == "mixl" else 0
    if family == "mixl":
        coefficients = np.broadcast_to(beta, (n, k)).copy()
        coefficients[:, :random_count] += rng.normal(size=(n, random_count)) * np.linspace(.55, .30, random_count)
        u = np.einsum("njk,nk->nj", X, coefficients)
    else:
        u = X @ beta
    if family == "nl":
        lam = np.array([.65, .8])
        groups = u.reshape(n, 2, j//2) / lam.reshape(1, 2, 1)
        inclusive = logsumexp(groups, axis=2)
        p = (softmax(groups, axis=2) * softmax(inclusive*lam, axis=1)[:, :, None]).reshape(n, j)
    else:
        p = softmax(u, axis=1)
    chosen = (rng.random(n)[:, None] > np.cumsum(p, axis=1)).sum(axis=1)
    assert chosen.max() < j
    return Case(f"{family}_{n}", family, X, chosen, np.ones((n, j), dtype=bool),
                np.zeros(k), antithetic(draws, random_count), random_count)


def london(family):
    table, *_ = build_data()
    n = len(table)
    X = np.zeros((n, 4, 5), dtype=np.float64)
    available = np.zeros((n, 4), dtype=bool)
    for index, mode in enumerate(MODES):
        X[:, index, 0] = table[f"{mode}_time"]
        X[:, index, 1] = table[f"{mode}_cost"]
        if index:
            X[:, index, index+1] = 1
        available[:, index] = table[f"{mode}_avail"]
    chosen = table.choice.map({mode: index for index, mode in enumerate(MODES)}).to_numpy()
    count = 2 if family == "mixl" else 0
    return Case(f"{family}_London", family, X, chosen, available, np.array([-4., -.5, 0., 0., 0.]),
                antithetic(128, count), count)


def tensor(value):
    return torch.as_tensor(value, dtype=DTYPE, device=DEVICE)


def sync():
    torch.cuda.synchronize()


def torch_dcm_setup(case):
    spec = UtilitySpec()
    for alt in case.alt_names:
        spec.utility(alt, sum(Beta(name) * name for name in case.names))
    dense = tensor(case.x).view(-1, case.k)
    ptr = torch.arange(0, case.n*case.j+1, case.j, dtype=torch.int64, device=DEVICE)
    data = ChoiceDataset(
        obs_ptr=ptr, alt_id=torch.arange(case.j,device=DEVICE).repeat(case.n),
        chosen_row=ptr[:-1]+torch.as_tensor(case.chosen,device=DEVICE).long(),
        x_alt=dict(zip(case.names, dense.unbind(1))),
        weights=torch.ones(case.n, dtype=DTYPE,device=DEVICE),
        availability=torch.as_tensor(case.available.reshape(-1),device=DEVICE), obs_ids=range(case.n),
        alt_names=case.alt_names,
    )
    if case.family == "mnl":
        model = MultinomialLogit(spec, device=DEVICE, dtype=DTYPE)
    elif case.family == "nl":
        model = NestedLogit(spec, {
            "A": Nest(case.alt_names[:case.j//2], init=.8),
            "B": Nest(case.alt_names[case.j//2:], init=.8),
        }, device=DEVICE, dtype=DTYPE, lambda_min=LAMBDA_MIN)
    else:
        model = MixedLogit(spec, [RandomCoefficient(name, sigma_init=.3) for name in case.names[:case.random_count]],
                          draws=torch.from_numpy(case.draws), panel=False, device=DEVICE, dtype=DTYPE)
    compiled = model.compile(data)
    assert compiled.free_names[:case.k] == case.names, compiled.free_names
    return model, data, compiled


def internal_start(case):
    start = tensor(case.start)
    if case.family == "nl":
        start[case.k:] = torch.logit((start[case.k:]-LAMBDA_MIN)/(1-LAMBDA_MIN))
    elif case.family == "mixl":
        start[case.k:] = torch.log(torch.expm1(start[case.k:]))
    return start


def natural(case, raw):
    if case.family == "nl":
        return torch.cat((raw[:case.k], LAMBDA_MIN+(1-LAMBDA_MIN)*raw[case.k:].sigmoid()))
    if case.family == "mixl":
        return torch.cat((raw[:case.k], torch.nn.functional.softplus(raw[case.k:])))
    return raw


def optimize(case, objective):
    global t_optim
    sync()
    t_optim = perf_counter()
    raw = internal_start(case).clone().detach().requires_grad_(True)
    optimizer = torch.optim.LBFGS([raw], max_iter=160, tolerance_grad=5e-8,
                                  tolerance_change=1e-12, line_search_fn="strong_wolfe")
    def closure():
        optimizer.zero_grad()
        loss = -objective(raw)/case.n
        loss.backward()
        return loss
    optimizer.step(closure)
    loss = float(closure().detach())
    grad = float(raw.grad.abs().max())
    return natural(case, raw).detach().cpu().numpy(), -loss*case.n, grad, optimizer.state[raw]["func_evals"]


def dcm_fit(case):
    model, data, compiled = torch_dcm_setup(case)
    return optimize(case, lambda raw: model.loglike(natural(case, raw), data, compiled))


def choice_dataset(case, nest=False):
    alternatives = 2 if nest else case.j
    choices = case.chosen // (case.j//2) if nest else case.chosen
    args = {} if nest else {"item_availability": torch.from_numpy(case.available)}
    dataset = TCDataset(item_index=torch.from_numpy(choices).long(), num_items=alternatives,
                        num_sessions=case.n, session_index=torch.arange(case.n), **args)
    if not nest:
        # Constructor downcasts observables to float32 in Torch-Choice 1.0.7.
        setattr(dataset, DESIGN, torch.from_numpy(case.x))
    return dataset.to(DEVICE)


def torch_choice_fit(case):
    item = choice_dataset(case)
    rows = torch.arange(case.n, device=DEVICE)
    chosen = item.item_index
    if case.family == "mnl":
        model = ConditionalLogitModel(coef_variation_dict={DESIGN:"constant"}, num_param_dict={DESIGN:case.k},
                                      num_items=case.j, weight_initialization="zero").double().to(DEVICE)
        def objective(raw):
            utility = model.forward(item, {f"{DESIGN}[constant]": raw})
            return torch.log_softmax(utility, 1)[rows, chosen].sum()
    else:
        nest_to_item = {0:list(range(case.j//2)), 1:list(range(case.j//2, case.j))}
        batch = {"nest": choice_dataset(case, nest=True), "item": item}
        model = NestedLogitModel(nest_to_item=nest_to_item, nest_coef_variation_dict={},
                                 nest_num_param_dict={}, item_coef_variation_dict={DESIGN:"constant"},
                                 item_num_param_dict={DESIGN:case.k}, shared_lambda=False,
                                 item_weight_initialization="zero").double().to(DEVICE)
        def objective(raw):
            params = natural(case, raw)
            lp = functional_call(model, {f"item_coef_dict.{DESIGN}.coef":params[:case.k],
                                         "lambda_weight":params[case.k:]}, (batch,), strict=False)
            return lp[rows, chosen].sum()
    return optimize(case, objective)


def xlogit_fit(case):
    from xlogit import MixedLogit as XLogitMixed
    from xlogit._device import device
    device.enable_gpu_acceleration(0)
    assert device.using_gpu
    class AlignedDraws(XLogitMixed):
        def _generate_draws(self, sample_size, n_draws, halton=True, halton_opts=None):
            assert n_draws == len(case.draws)
            return np.broadcast_to(case.draws.T[None, :, :], (sample_size, case.random_count, n_draws))
    model = AlignedDraws()
    y = np.eye(case.j, dtype=int)[case.chosen].reshape(-1)
    model.fit(case.x.reshape(-1, case.k), y, case.names, np.tile(np.arange(case.j), case.n),
              np.repeat(np.arange(case.n), case.j), dict.fromkeys(case.names[:case.random_count],"n"),
              avail=case.available.reshape(-1), init_coeff=case.start, mnl_init=False,
              n_draws=len(case.draws), batch_size=None, maxiter=160,
              optim_method="BFGS", skip_std_errs=True, verbose=0,
              tol_opts={"ftol":1e-10, "gtol":1e-6})
    assert model.convergence
    assert list(model.coeff_names)[:case.k] == case.names
    params = model.coeff_.copy()
    params[case.k:] = abs(params[case.k:])
    return params, float(model.loglikelihood), None, int(model.total_iter)


def replay(case, params):
    model, data, compiled = torch_dcm_setup(case)
    target = tensor(params).detach().requires_grad_(True)
    value = model.loglike(target, data, compiled) / case.n
    grad = torch.autograd.grad(value, target)[0].abs().max()
    return float(value.detach())*case.n, float(grad.detach())


FIT = {"TorchDCM":dcm_fit, "Torch-Choice":torch_choice_fit, "xlogit":xlogit_fit}


def run(case, backend, repeats, output, offset=0):
    for index in range(offset,offset+repeats):
        gc.collect()
        # Keep warmed allocators for both backends.
        if backend == "xlogit":
            import cupy
            cupy.cuda.Stream.null.synchronize()
        sync()
        start = perf_counter()
        coeff, ll, grad, evaluations = FIT[backend](case)
        sync()
        elapsed = perf_counter() - start
        setup_s = None if backend=="xlogit" else t_optim-start
        ref_ll, ref_grad = replay(case, coeff)
        assert np.isfinite(coeff).all() and np.isfinite(ref_ll)
        assert abs(ll-ref_ll)/case.n < 1e-7, (backend, ll, ref_ll)
        row = {"case":case.name,"model":case.family,"backend":backend,"repeat":index+1,
               "n":case.n,"j":case.j,"k":case.k,"random_count":case.random_count,
               "draws":len(case.draws),"fit_seconds":elapsed,"setup_s":setup_s,"loglike":ref_ll,
               "raw_gradient":grad,"replay_gradient":ref_grad,"evaluations":evaluations,
               "params":coeff.tolist()}
        print(json.dumps(row), file=output, flush=True)
        print(case.name, backend, index+1, round(elapsed,3), round(ref_ll,6), "score", ref_grad, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["smoke", "full"], required=True)
    parser.add_argument("--families", nargs="+", choices=["mnl","nl","mixl"], default=["mnl","nl","mixl"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(DTYPE)
    assert torch.cuda.is_available()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        for family in args.families:
            backends = ["TorchDCM", "xlogit" if family=="mixl" else "Torch-Choice"]
            warm = synthetic(family, 400, draws=64)
            for backend in backends:
                FIT[backend](warm)
                sync()
            if args.profile=="smoke":
                cases = [synthetic(family,1000,draws=64)]
            else:
                sizes = (5000,10000,25000) if family=="mixl" else (25000,100000,250000)
                cases = (synthetic(family,n) for n in sizes)
            for case in cases:
                for b in backends: FIT[b](case); sync()
                for r in range(args.repeats):
                    for backend in (backends if r%2==0 else backends[::-1]):
                        run(case, backend, 1, output, r)
            if args.profile=="full" and family in ("mnl","mixl"):
                case=london(family)
                for b in backends: FIT[b](case); sync()
                for r in range(args.repeats):
                    for backend in (backends if r%2==0 else backends[::-1]):
                        run(case, backend, 1, output, r)

if __name__ == "__main__":
    main()
