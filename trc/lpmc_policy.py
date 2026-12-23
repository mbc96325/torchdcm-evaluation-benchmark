"""London mode-choice policy scenarios and a household bootstrap."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torchdcm import Beta, ChoiceDataset, MixedLogit, RandomCoefficient, UtilitySpec

SNAPSHOT = Path(__file__).resolve().parents[1]
MODES = ("walk", "cycle", "pt", "drive")
SCENARIOS = ("baseline", "fare", "in_vehicle")
PARAMETERS = {"B_TIME": np.log(5.0), "B_COST": np.log(1.0),
              "ASC_CYCLE": -1.0, "ASC_PT": 0.3, "ASC_DRIVE": 0.5, "SIGMA_B_TIME": -1.0}


def build_data():
    raw = pd.read_csv(SNAPSHOT / "data/raw/lpmc_london/data.csv")
    t = pd.DataFrame({
        "obs_id": raw["trip_id"],
        "choice": raw["travel_mode"].map(dict(enumerate(MODES, 1))),
        "walk_time": raw["dur_walking"],
        "cycle_time": raw["dur_cycling"],
        "pt_time": raw[["dur_pt_access", "dur_pt_rail", "dur_pt_bus", "dur_pt_int"]].sum(axis=1, min_count=4),
        "drive_time": raw["dur_driving"],
        "walk_cost": 0.0,
        "cycle_cost": 0.0,
        "pt_cost": raw["cost_transit"],
        "drive_cost": raw["cost_driving_fuel"] + raw["cost_driving_ccharge"],
    })
    invalid = np.zeros(len(t), dtype=bool)
    for mode in MODES:
        time = t[f"{mode}_time"]
        cost = t[f"{mode}_cost"]
        avail = time.notna() & cost.notna() & (time > 0) & (cost >= 0)
        invalid |= (t["choice"].eq(mode) & ~avail).to_numpy()
        t[f"{mode}_avail"] = avail
        t[f"{mode}_time"] = time.where(avail, 0.0)
        t[f"{mode}_cost"] = cost.where(avail, 0.0)
    t = t.loc[~invalid].copy()
    household = raw.loc[~invalid, "household_id"].to_numpy()
    in_vehicle = raw.loc[~invalid, ["dur_pt_rail", "dur_pt_bus"]].sum(axis=1).to_numpy()
    _, household = np.unique(household, return_inverse=True)
    return t, household, in_vehicle, int(invalid.sum())
