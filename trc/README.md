# TRC experiments and report

The [manuscript table map](../README.md#experiment-to-output-mapping) covers
the full paper. This directory adds the matched GPU benchmark, the London
application and the estimation report in Appendix A.

| Paper output | Archived evidence | What to compare |
| --- | --- | --- |
| [Table 8](tables/table8.csv) | [MNL and NL](results/paired_torch.jsonl), [MixL](results/paired_mixl.jsonl) | 11 cases, ten paired runs each, median time in seconds |
| [Table 12](tables/table12.csv) | [MNL](results/mnl_cuda64.jsonl), [cross-sectional MixL](results/mixl_cuda64.jsonl), [panel MixL](results/panel_cuda64.jsonl) | Full-sample coefficients and two losses on held-out households |
| [Table 13](tables/table13.csv) | The same three files, replicates 1–199 | Baseline shares in percent, changes and 95% intervals in percentage points |
| [Table 14](tables/table14.csv) | [Standard package runs and failure logs](table14/native/official/) | Ten matched resamples, time in seconds, ratios and maximum differences in percentage points |
| [Figures A.1 and A.2](appendix_a/) | [Model report](appendix_a/swissmetro_mnl/result.json) and [settings](appendix_a/run_settings.json) | Export workflow and one-page vector report |

## Check the tables without a GPU

Run the following commands from the repository root. Only NumPy is needed to
rebuild the four table extracts in memory and compare them with the CSV files.

```bash
(cd trc && python tables.py --check)
```

With the [core Python environment](../README.md#quick-start) and the Linux
utilities below, run the detailed checks. These also reconstruct the London
samples from the [archived LPMC data](../data/raw/lpmc_london/), check the
three estimation results for each sample against the weighted bootstrap,
and independently evaluate the gradient in Figure A.2.

```bash
bash trc/run.sh check
```

## Environment and source

The reference machine used Linux, Python 3.12, an AMD Ryzen 9 9950X3D
and an RTX 5090 with 32 GB of memory. The runner uses Bash, GNU patch,
sha256sum and the active Python environment. Start with the root setup.
For the GPU experiments install a matching CUDA build of PyTorch and
CuPy. For the report renderer install ReportLab and Liberation Sans
(the tested Linux font path is in [render.py](appendix_a/render.py)).
The reference environment used CUDA 13 and these additional packages.

```bash
python -m pip install cupy-cuda13x==14.3.0
python -m pip install reportlab==5.0.0
```

Table 14 also requires R, Apollo, jsonlite, taskset and a user systemd
session with cgroup memory limits. The default CPU sets are 0–7 and 8–15.
Set `CORES_A` and `CORES_B` to match the available logical CPU IDs.
Set `CUDA_PATH` and the library search path if the CUDA installation
is outside the system search path.

Each command creates a separate `trc-work.*` directory and prints its path.
The runner copies the original [source snapshot](../TORCHDCM_SNAPSHOT.md),
applies [torchdcm.patch](torchdcm.patch) in that directory and checks all
four modified files against [their digests](patched.sha256). The root
snapshot and published results stay unchanged. The temporary directory
contains a link to the repository's data. Report the repository commit
when citing a run.

## Run individual experiments

Run each command separately. Keep the GPU idle during timing.

```bash
bash trc/run.sh smoke     # CUDA tests and small interface checks
bash trc/run.sh replay    # Re-evaluate the 220 archived GPU fits
bash trc/run.sh gpu       # Table 8
bash trc/run.sh london    # Tables 12 and 13, plus draw sensitivity
bash trc/run.sh cpu       # Additional weighted CPU checks on ten resamples
bash trc/run.sh table14   # Table 14, resource-intensive
bash trc/run.sh report    # Appendix A
```

### Table 8

[paired.py](bench/paired.py) alternates execution order after untimed
warm-ups. Both estimators receive aligned double-precision inputs. The
timer includes preparation from host arrays, transfer, compilation,
optimization and return of coefficients to the host. Covariance and
[likelihood checks](bench/validation.py) run outside the timer.
TorchDCM and Torch-Choice use the same L-BFGS routine for MNL and NL.
For MixL, xlogit uses BFGS with the options recorded in `xlogit_fit`.
Its draw generator supplies the common simulation draws. The London
MixL specification in this table has two normal random coefficients.

### Tables 12 and 13

[london_models.py](london_models.py) uses 81,086 trips from 17,616 households.
It compares MNL, cross-sectional MixL and panel MixL. The last two models
use a negative lognormal time coefficient and a fixed negative cost
coefficient. A separate fit on the training households supplies both
test losses. Each household bootstrap uses multiplicity weights on the
estimation sample. Predictions for the baseline, a 10% fare cut and a 10%
reduction in bus and rail in-vehicle time use the original trips.
The `*_cuda128.jsonl` files double the estimation and prediction draw
counts to 128 and 256. The `*_cpu8.jsonl` files are additional weighted
CPU checks. Table 14 uses the separate package runs described below.

### Table 14

[prepare.py](table14/prepare.py) rebuilds the first ten household samples
using the same seed as Table 13. Each copy of a traveler has a distinct
identifier. Estimation starts from the archived full-sample estimates.
The timed region covers the package's estimation call and three predictions
including internal setup and inference performed by those calls. Input
preparation precedes timing. The GPU timer synchronizes at its boundaries.
See the adapters for [TorchDCM](table14/native/tor.py),
[Biogeme](table14/native/bio.py), [Apollo](table14/native/ap.R)
and [xlogit](table14/native/xl.py). The first three use common Sobol draws.
xlogit uses its standard Halton generator.

The total is the median of the ten sums. Ratios use unrounded totals.
The CSV gives extra digits for auditing. The maximum gap compares changes
in mode shares against TorchDCM on the GPU, across modes, scenarios and
resamples. A blank gap identifies the reference or a failed fit.

The first Biogeme panel job [hit the 50 GiB memory limit](table14/native/official/biogeme_panel_oom.log.txt).
All ten xlogit panel calls reported [SVD nonconvergence](table14/native/official/x_panel.log.txt).
Only the archived checks expect these failures. Fresh runs record their own
outcomes. Check the system journal and `b_panel.log` if the limited job
does not finish. The runner never retries it without the limit. Hostnames
and private filesystem paths have been removed from the archived logs.

### Appendix A

The [example](appendix_a/fit_report.py) uses 500 Swissmetro-like observations
with seed 7 and 167 clusters. The example sets the L-BFGS learning rate to
0.98 and the function/step tolerance to 1e-16. The gradient tolerance
is 1e-7. The [independent calculation](appendix_a/check.py) checks the
final likelihood and score. The runner writes the report and vector PDF
under `trc/appendix_a/` in the new workspace. Run times can vary.
