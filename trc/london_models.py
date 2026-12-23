"""Compare MNL, cross-sectional MixL and person-panel MixL on London trips."""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torchdcm import Beta, ChoiceDataset, MultinomialLogit, MixedLogit, RandomCoefficient, UtilitySpec

from lpmc_policy import build_data, MODES, SCENARIOS, PARAMETERS, SNAPSHOT


def data_with_people():
    table, households, in_vehicle, excluded = build_data()
    raw = pd.read_csv(SNAPSHOT / "data/raw/lpmc_london/data.csv", usecols=["trip_id", "household_id", "person_n"])
    person_table = raw.set_index("trip_id").loc[table.obs_id]
    people, _ = pd.factorize(pd.MultiIndex.from_frame(person_table[["household_id", "person_n"]]))
    table = table.assign(person_id=people)
    person_household = np.empty(people.max() + 1, dtype=np.int64)
    person_household[people] = households
    assert np.array_equal(person_household[people], households)
    return table, households, in_vehicle, person_household, excluded


class LondonModels:
    def __init__(self, table, in_vehicle, kind, device, draw_count, prediction_draw_count):
        device = torch.device("cuda:0" if device == "cuda" else device)
        self.kind, self.device = kind, device
        self.is_panel = kind == "panel"
        self.is_mnl = kind == "mnl"
        start = perf_counter()
        variables = {key: {mode: f"{mode}_{key}" for mode in MODES} for key in ("time", "cost")}
        availability = {mode: f"{mode}_avail" for mode in MODES}
        self.data = {}
        for scenario in SCENARIOS:
            frame = table.copy()
            if scenario == "fare":
                frame["pt_cost"] *= .9
            if scenario == "in_vehicle":
                frame["pt_time"] -= .1 * in_vehicle * frame["pt_avail"]
            data = ChoiceDataset.from_wide(
                frame, alternatives=list(MODES), choice="choice", obs_id="obs_id",
                variables=variables, availability=availability, individual_id="person_id",
                dtype=torch.float64,
            ).to(device)
            assert np.array_equal(data.obs_ids, table.obs_id)
            self.data[scenario] = data
        spec = UtilitySpec()
        for mode in MODES:
            asc = 0 if mode == "walk" else Beta(f"ASC_{mode.upper()}")
            spec.utility(mode, asc + Beta("B_TIME") * "time" + Beta("B_COST") * "cost")
        self.models = {}
        for phase, count in (("estimate", draw_count), ("predict", prediction_draw_count)):
            if self.is_mnl:
                model = MultinomialLogit(spec, dtype=torch.float64, device=device)
            else:
                uniform = torch.quasirandom.SobolEngine(1, scramble=True, seed=231).draw(count, dtype=torch.float64)
                nodes = torch.special.ndtri(uniform)
                model = MixedLogit(
                    spec, [RandomCoefficient("B_TIME", distribution="negative_lognormal")],
                    draws=nodes, panel=self.is_panel, dtype=torch.float64, device=device,
                )
            compiled = {s: model.compile(self.data[s]) for s in (SCENARIOS if phase == "predict" else ("baseline",))}
            self.models[phase] = model, compiled
        compiled = self.models["predict"][1]
        assert not torch.equal(compiled["baseline"].design, compiled["fare"].design)
        assert not torch.equal(compiled["baseline"].design, compiled["in_vehicle"].design)
        self.names = self.models["estimate"][1]["baseline"].free_names
        self.start = torch.tensor([PARAMETERS[name] for name in self.names], dtype=torch.float64, device=device)
        self.cost = self.names.index("B_COST")
        self.time = self.names.index("B_TIME")
        self.sigma = None if self.is_mnl else self.names.index("SIGMA_B_TIME")
        self.sync()
        self.setup = perf_counter() - start

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def natural(self, theta):
        result = theta.clone()
        result[self.cost] = -theta[self.cost].exp()
        if self.is_mnl:
            result[self.time] = -theta[self.time].exp()
        else:
            result[self.sigma] = torch.nn.functional.softplus(theta[self.sigma])
        return result

    def likelihood(self, theta):
        model, compiled = self.models["estimate"]
        params = self.natural(theta)
        if self.is_mnl:
            return model.loglike_per_obs(params, self.data["baseline"], compiled["baseline"])
        return model.loglike_per_unit(params, self.data["baseline"], compiled["baseline"])

    def estimated_weights(self, household_counts, households, person_households):
        if self.is_panel:
            ids = np.asarray(self.data["baseline"].individual_ids, dtype=int)
            return torch.as_tensor(household_counts[person_households[ids]], dtype=torch.float64, device=self.device)
        return torch.as_tensor(household_counts[households], dtype=torch.float64, device=self.device)

    def estimate(self, weights, n_trips, start):
        theta = start.clone().detach().requires_grad_(True)
        solver = torch.optim.LBFGS([theta], max_iter=140, tolerance_grad=5e-8,
                                    tolerance_change=1e-12, line_search_fn="strong_wolfe")

        def closure():
            solver.zero_grad()
            loss = -torch.dot(self.likelihood(theta), weights) / n_trips
            loss.backward()
            return loss

        self.sync()
        started = perf_counter()
        solver.step(closure)
        loss = float(closure().detach())
        grad = float(theta.grad.abs().max())
        self.sync()
        elapsed = perf_counter() - started
        if not np.isfinite(loss) or grad > 2e-5:
            raise RuntimeError(f"Optimizer diagnostic failed: objective={loss:.9g}, gradient={grad:.9g}")
        return theta.detach(), elapsed, loss, grad, int(solver.state[theta]["func_evals"]) + 1

    @torch.no_grad()
    def prediction(self, theta, scenario):
        model, compiled = self.models["predict"]
        return model.predict_proba(self.data[scenario], self.natural(theta), compiled[scenario]).reshape(-1, len(MODES))

    @torch.no_grad()
    def predict(self, theta):
        self.sync()
        start = perf_counter()
        shares = np.stack([self.prediction(theta, scenario).mean(0).cpu().numpy() for scenario in SCENARIOS])
        self.sync()
        assert np.allclose(shares.sum(axis=1), 1.0, atol=1e-12, rtol=0)
        assert (shares[1:, 2] > shares[0, 2]).all(), shares
        return shares, perf_counter() - start

    @torch.no_grad()
    def marginal_logloss(self, theta, selected):
        proba = self.prediction(theta, "baseline")
        data = self.data["baseline"]
        chosen = (data.chosen_row - data.obs_ptr[:-1]).reshape(-1, 1)
        logs = torch.log(proba.gather(1, chosen).flatten())
        return -float(logs[selected].mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["mnl", "mixl", "panel"], required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--draws", type=int, default=64)
    parser.add_argument("--prediction-draws", type=int, default=128)
    parser.add_argument("--replicates", type=int, required=True)
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    table, households, in_vehicle, person_households, excluded = data_with_people()
    n_households = int(households.max()) + 1
    analysis = LondonModels(table, in_vehicle, args.model, args.device, args.draws, args.prediction_draws)
    rng = np.random.default_rng(4102026)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        def record(row):
            print(json.dumps(row), file=output, flush=True)
        record({"type": "design", "model": args.model, "device": args.device, "threads": args.threads,
                "setup": analysis.setup, "n_trips": len(table), "households": n_households,
                "people": len(person_households), "excluded_trips": excluded, "parameters": analysis.names,
                "draws": 0 if analysis.is_mnl else args.draws,
                "prediction_draws": 0 if analysis.is_mnl else args.prediction_draws,
                "modes": MODES, "scenarios": SCENARIOS, "torch_version": torch.__version__,
                "observed_shares": table.choice.value_counts(normalize=True).reindex(MODES).tolist()})
        solution = analysis.start
        for replicate in range(args.replicates + 1):
            if replicate == 0:
                sample = np.ones(n_households)
            else:
                sample = np.bincount(rng.integers(n_households, size=n_households), minlength=n_households)
            n_trips = int(sample[households].sum())
            weights = analysis.estimated_weights(sample, households, person_households)
            fit, estimation, loss, grad, evaluations = analysis.estimate(weights, n_trips, solution)
            shares, prediction = analysis.predict(fit)
            if replicate == 0:
                solution = fit
            record({"type": "fit", "replicate": replicate, "trips_in_fit": n_trips,
                    "loss": loss, "score_max": grad, "evaluations": evaluations,
                    "estimation_seconds": estimation, "prediction_seconds": prediction,
                    "shares": shares.tolist(), "parameters": analysis.natural(fit).cpu().tolist()})
        if args.holdout:
            test_households = np.random.default_rng(20261223).permutation(n_households)[:n_households//5]
            test_counts = np.zeros(n_households, dtype=int)
            test_counts[test_households] = 1
            train_counts = 1-test_counts
            training_trips = int(train_counts[households].sum())
            n_test = int(test_counts[households].sum())
            train = analysis.estimated_weights(train_counts, households, person_households)
            test = analysis.estimated_weights(test_counts, households, person_households)
            fit, seconds, loss, grad, _ = analysis.estimate(train, training_trips, analysis.start)
            selected = torch.as_tensor(test_counts[households] == 1, device=args.device)
            score = -float(torch.dot(analysis.likelihood(fit), test).detach()) / n_test
            record({"type": "holdout", "train_trips": training_trips, "test_trips": n_test,
                    "test_negative_loglike_per_trip": score,
                    "test_marginal_logloss": analysis.marginal_logloss(fit, selected),
                    "train_negative_loglike": loss, "gradient": grad, "seconds": seconds})

if __name__ == "__main__":
    main()
